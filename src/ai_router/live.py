"""Gemini Live models (bidiGenerateContent and Live Interactions API) as text or real-time streams.

A Live model always answers with speech: the text is the transcription of that speech and
arrives at speaking pace, so a long answer takes as long as reading it aloud. The free
tier counts only TPM for these models, without RPM/RPD (except gemini-live-1 / duplex-1).

Two usage shapes:
  * generate()/stream() — one short session per call: send one turn, collect the answer,
    close the socket. Implemented by perform().
  * StreamSession — a long-lived bidirectional WebSocket for real-time audio + video:
    push PCM audio with send_audio() and JPEG frames with send_video(), consume audio/text/
    tool_call events with events(). Supports both classic BidiGenerateContent (gemini-4-live,
    gemini-3.8-live, …) and Live Interactions API full-duplex models (gemini-live-duplex-1).
"""

import asyncio
import base64
from collections import deque
import logging
import queue
import re
import threading
import time

import gemini_budget as gb

from . import catalog, request as rq, voices
from .errors import EmptyResponseError, RequestError, StoppedError

log = logging.getLogger('ai_router')

SAMPLE_RATE = 24000
INPUT_SAMPLE_RATE = 16000
_POLL_S = 0.5
_DUPLEX_KEEPALIVE_S = 0.5
_DUPLEX_SILENCE_CHUNK = bytes(INPUT_SAMPLE_RATE * 2 * 200 // 1000)  # 200 ms PCM16 16 kHz
_DUPLEX_AUDIO_BATCH_MAX_BYTES = INPUT_SAMPLE_RATE * 2 * 100 // 1000  # 100 ms max per WS frame
_DUPLEX_VIDEO_MIN_INTERVAL_S = 1.0  # Live Interactions API drops frames faster than 1 FPS/stream_id
_RATE_RE = re.compile(r'rate\s*=\s*(\d+)', re.IGNORECASE)
_DROPPED = {
    'max_output_tokens': 'max_output_tokens (Live-сессия с ним зависает)',
    'stop': 'stop', 'presence_penalty': 'presence_penalty', 'frequency_penalty': 'frequency_penalty',
    'safety': 'safety', 'include_thoughts': 'include_thoughts',
    'search': 'search (на бесплатном ключе Live отвечает ошибкой квоты)',
}


def is_live_model(model):
    """True for models served only through the Live API (gemini-3.8-live, gemini-live-duplex-1, *-native-audio-*, …)."""
    name = catalog.canonical(model).lower()
    info = gb.model_info(name)
    return (info is not None and info['task'] == 'live') or bool(re.search(r'-live\b|native-audio', name))


def is_duplex_model(model):
    """True for full-duplex Live models served over the Live Interactions API (gemini-live-duplex-1, …)."""
    return 'duplex' in catalog.canonical(model).lower()


def _check(model, options):
    name = model.lower()
    if 'translate' in name or 'transcribe' in name:
        raise RequestError(f'{model} работает только со звуком (перевод или распознавание речи) — '
                           'текстовый запрос ей не отправить.', model=model, provider='gemini')
    if 'duplex' in name:
        raise RequestError(f'{model} — полнодуплексная аудио/видео модель (Live Interactions API): '
                           f'используйте LiveStreamSession, а для текстовых запросов возьмите {catalog.DEFAULT_LIVE_MODEL}.',
                           model=model, provider='gemini')
    if 'extended-thinking' in name:
        raise RequestError(f'{model} думает асинхронно и на текстовый запрос не отвечает — '
                           f'возьмите {catalog.DEFAULT_LIVE_MODEL}.', model=model, provider='gemini')
    if options.json_schema is not None or options.json_mode:
        raise RequestError(f'{model}: Live-модели не умеют JSON-режим (json_mode/json_schema).', model=model,
                           provider='gemini')


def connect_config(model, options, notes):
    """LiveConnectConfig of a text request; options Live rejects are dropped into notes."""
    from google.genai import types
    kw = {'response_modalities': ['AUDIO'], 'output_audio_transcription': types.AudioTranscriptionConfig()}
    if options.system:
        kw['system_instruction'] = options.system
    for name in ('temperature', 'top_p', 'top_k', 'seed'):
        if getattr(options, name) is not None:
            kw[name] = getattr(options, name)
    dropped = [label for name, label in _DROPPED.items() if getattr(options, name) not in (None, False)]
    if options.thinking not in (None, False, 'off', 'none', 0):
        dropped.append('thinking')
    if options.voice:
        if voices.is_prebuilt(options.voice):
            kw['speech_config'] = types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voices.canonical(options.voice))))
        else:
            notes.append(f'Live-модели знают только 30 базовых голосов — «{options.voice}» пропущен.')
    extra = options.gemini or {}
    unknown = [name for name in extra if name not in types.LiveConnectConfig.model_fields]
    kw.update({name: value for name, value in extra.items() if name not in unknown})
    dropped += unknown
    if dropped:
        notes.append(f'{model} (Live API) не принимает: {", ".join(dropped)} — пропущено.')
    return types.LiveConnectConfig(**kw)


def _messages(client, model, config, contents, idle_s, stop_event):
    """LiveServerMessages of one turn; the async session runs on a private loop in a thread,
    so this works from synchronous code and from inside someone else's event loop alike."""
    out = queue.Queue()
    done = object()
    loop = asyncio.new_event_loop()

    async def session():
        async with client.aio.live.connect(model=model, config=config) as live:
            await live.send_client_content(turns=contents, turn_complete=True)
            async for message in live.receive():
                out.put(message)

    task = loop.create_task(session())

    def worker():
        try:
            loop.run_until_complete(task)
            out.put(done)
        except asyncio.CancelledError:
            out.put(done)
        except BaseException as exc:
            out.put(exc)
        finally:
            loop.close()

    thread = threading.Thread(target=worker, name=f'ai_router-live-{model}', daemon=True)
    thread.start()
    try:
        waited = 0.0
        while True:
            if stop_event is not None and stop_event.is_set():
                raise StoppedError('Генерация остановлена.', model=model, provider='gemini')
            try:
                item = out.get(timeout=_POLL_S)
            except queue.Empty:
                waited += _POLL_S
                if waited >= idle_s:
                    raise TimeoutError(f'Live API молчит дольше {int(idle_s)} с.')
                continue
            waited = 0.0
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        if thread.is_alive():
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:  # the loop closed between is_alive() and here
                pass
            thread.join(timeout=5)


def _usage(usage):
    if usage is None:
        return {}
    return {'input_tokens': usage.prompt_token_count, 'output_tokens': usage.response_token_count,
            'thinking_tokens': usage.thoughts_token_count, 'total_tokens': usage.total_token_count}


def perform(client, ctx, messages, options, notes, run, streaming):
    """The attempt of one key, in the event shape of router perform(): text deltas (and PCM
    deltas with options.audio) when streaming, then '_final' with the audio in parsed['data']."""
    _check(ctx.model, options)
    attempt_notes = []
    config = connect_config(ctx.model, options, attempt_notes)
    text, audio, usage, finish = [], [], None, ''
    for message in _messages(client, ctx.model, config, rq.gemini_contents(messages), run.timeout_s,
                             run.stop_event):
        usage = message.usage_metadata or usage
        content = message.server_content
        if content is None:
            continue
        piece = content.output_transcription.text if content.output_transcription else None
        if piece:
            text.append(piece)
            if streaming:
                yield {'type': 'delta', 'text': piece}
        if options.audio and content.model_turn:
            for part in content.model_turn.parts or []:
                if part.inline_data and part.inline_data.data:
                    audio.append(part.inline_data.data)
                    if streaming:
                        yield {'type': 'delta', 'audio': part.inline_data.data, 'sample_rate': SAMPLE_RATE}
        if content.turn_complete:
            finish = rq._name(content.turn_complete_reason) or 'STOP'
    joined = ''.join(text).strip()
    if not joined:
        raise EmptyResponseError(f'Модель {ctx.model} не вернула текста.'
                                 + (f' Причина завершения: {finish}.' if finish else ''), model=ctx.model,
                                 provider='gemini')
    for note in attempt_notes:
        if note not in notes:
            notes.append(note)
    yield {'type': '_final', 'response': None, 'parsed': {
        'text': joined, 'data': b''.join(audio) if options.audio else None, 'finish_reason': finish,
        'truncated': False, 'usage': _usage(usage)}}


def _to_interactions_tools(tools):
    """Convert classic google.genai.types.Tool objects or dicts into Live Interactions tool dicts."""
    if not tools:
        return []
    out = []
    for tool in tools:
        if isinstance(tool, dict):
            out.append(dict(tool))
            continue
        # Classic types.Tool(function_declarations=[...], google_search=...)
        decls = getattr(tool, 'function_declarations', None)
        if decls:
            for decl in decls:
                fn = {'type': 'function', 'name': decl.name}
                if getattr(decl, 'description', None):
                    fn['description'] = decl.description
                params = getattr(decl, 'parameters_json_schema', None) or getattr(decl, 'parameters', None)
                if params is not None:
                    fn['parameters'] = params.model_dump(mode='json', exclude_none=True) if hasattr(params, 'model_dump') else params
                out.append(fn)
            continue
        if getattr(tool, 'google_search', None) is not None:
            out.append({'type': 'google_search'})
            continue
        if hasattr(tool, 'model_dump'):
            out.append(tool.model_dump(mode='json', exclude_none=True))
    return out


def _duplex_stream_config(model, *, system=None, voice=None, temperature=None, extra=None,
                          thinking_level=None, proactive_audio=None, proactive_video=None,
                          tools=None, language=None, audio_config=None):
    """Create-request payload for Live Interactions API models (gemini-live-duplex-1)."""
    extra = dict(extra or {})
    cfg = {
        'model': catalog.canonical(model),
        'store': False,
    }
    if system:
        cfg['system_instruction'] = system

    gen = dict(extra.get('generation_config') or {})
    ac = dict(gen.get('audio_config') or {})
    if isinstance(audio_config, dict):
        ac.update(audio_config)
    if isinstance(extra.get('audio_config'), dict):
        ac.update(extra['audio_config'])
    ac.setdefault('input_stream', f'audio/pcm;rate={INPUT_SAMPLE_RATE}')
    gen['audio_config'] = ac

    eff_voice = (voice or '').strip()
    eff_lang = language or extra.get('language')
    if eff_voice and 'speech_config' not in gen:
        speech_entry = {'voice': voices.canonical(eff_voice)}
        if eff_lang:
            speech_entry['language'] = eff_lang
        gen['speech_config'] = [speech_entry]

    eff_thinking = thinking_level if thinking_level is not None else extra.get('thinking_level')
    if eff_thinking:
        level = str(eff_thinking).strip().lower()
        # Duplex 1 supports 'low' and 'medium' and rejects 'minimal'.
        if level in ('low', 'medium'):
            gen['thinking_level'] = level
        elif level in ('high', 'xhigh'):
            gen['thinking_level'] = 'medium'

    if temperature is not None and 'temperature' not in gen:
        gen['temperature'] = float(temperature)

    pro = dict(gen.get('proactivity_config') or {})
    if isinstance(extra.get('proactivity_config'), dict):
        pro.update(extra['proactivity_config'])
    if proactive_audio is not None:
        pro['proactive_audio'] = bool(proactive_audio)
    if proactive_video is not None:
        pro['proactive_video'] = bool(proactive_video)
    if pro:
        gen['proactivity_config'] = pro

    cfg['generation_config'] = gen

    raw_tools = tools if tools is not None else extra.get('tools')
    converted_tools = _to_interactions_tools(raw_tools)
    if converted_tools:
        cfg['tools'] = converted_tools

    for passthrough in ('input', 'input_mode', 'previous_interaction_id', 'labels'):
        if passthrough in extra and extra[passthrough] is not None:
            cfg[passthrough] = extra[passthrough]
    return cfg


def stream_config(model, *, system=None, voice=None, temperature=None, extra=None,
                  user_transcription=True, assistant_transcription=True,
                  thinking_level=None, proactive_audio=None, proactive_video=None,
                  tools=None, language=None, audio_config=None):
    """Build session config for StreamSession.

    Classic BidiGenerateContent models return google.genai.types.LiveConnectConfig.
    Full-duplex Live Interactions API models (gemini-live-duplex-1) return a dict for
    client.aio.interactions.create(...).
    """
    if is_duplex_model(model):
        return _duplex_stream_config(
            model, system=system, voice=voice, temperature=temperature, extra=extra,
            thinking_level=thinking_level, proactive_audio=proactive_audio,
            proactive_video=proactive_video, tools=tools, language=language,
            audio_config=audio_config,
        )
    from google.genai import types
    kw = {'response_modalities': ['AUDIO']}
    if assistant_transcription:
        kw['output_audio_transcription'] = types.AudioTranscriptionConfig()
    if user_transcription:
        kw['input_audio_transcription'] = types.AudioTranscriptionConfig()
    if system:
        kw['system_instruction'] = system
    if temperature is not None:
        kw['temperature'] = temperature
    if voice:
        if voices.is_prebuilt(voice):
            kw['speech_config'] = types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voices.canonical(voice))))
    if tools is not None:
        kw['tools'] = tools
    for name, value in (extra or {}).items():
        if name in types.LiveConnectConfig.model_fields:
            kw[name] = value
    return types.LiveConnectConfig(**kw)


def _ev_get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _parse_sample_rate(mime_type, default=SAMPLE_RATE):
    if not mime_type:
        return default
    match = _RATE_RE.search(str(mime_type))
    if match:
        try:
            rate = int(match.group(1))
            if rate > 0:
                return rate
        except ValueError:
            pass
    return default


class StreamSession:
    """Persistent bidirectional Gemini Live session for real-time audio and video.

    Supports both classic BidiGenerateContent (gemini-4-live, gemini-3.8-live, …) and
    Live Interactions API full-duplex models (gemini-live-duplex-1).

    Lifecycle: start() → send_audio() / send_video() / events() → close(). Thread-safe:
    push audio/video from one thread, drain events from another; the WebSocket runs on a
    private asyncio loop in a daemon thread.

    send_audio(pcm, sample_rate=16000) — 16-bit little-endian mono PCM.
    send_video(image_bytes, mime_type='image/jpeg', stream_id=None) — camera/screen JPEG frame.
    events() — a blocking generator yielding dicts:
      {'type': 'audio', 'data': bytes, 'sample_rate': 24000}
      {'type': 'text', 'role': 'assistant'|'user', 'text': str}
      {'type': 'turn_complete'}
      {'type': 'interrupted'}             — user barged in while model was speaking
      {'type': 'tool_call', 'calls': [{'id': str, 'name': str, 'args': dict}]}
                                          — functions declared in config.tools; answer with
                                            send_tool_response()
      {'type': 'error', 'error': Exception}
      {'type': 'closed'}                  — final event, iteration stops after
    """

    def __init__(self, client, model, config, *, idle_s=120, protocol='auto', keepalive_s=_DUPLEX_KEEPALIVE_S):
        self._client = client
        self._model = catalog.canonical(model)
        self._config = config
        self._idle_s = float(idle_s)
        self._keepalive_s = float(keepalive_s)
        if protocol == 'auto':
            self._protocol = 'interactions' if (
                is_duplex_model(self._model)
                or (isinstance(config, dict) and ('generation_config' in config or config.get('store') is False))
            ) else 'bidi'
        else:
            self._protocol = str(protocol)
        self._interaction_id = None
        self._out = queue.Queue()
        self._in = queue.Queue()
        self._stop = threading.Event()
        self._thread = None
        self._loop = None
        self._started_at = None
        self._closed = False
        self._done_sentinel = object()
        self._input_end_sentinel = object()

    @property
    def model(self):
        return self._model

    @property
    def protocol(self):
        return self._protocol

    @property
    def is_duplex(self):
        return is_duplex_model(self._model)

    @property
    def supports_text_input(self):
        """gemini-live-duplex-1 rejects mid-session text turns; Bidi and non-duplex Live accept them."""
        return not self.is_duplex

    @property
    def interaction_id(self):
        return self._interaction_id

    def start(self):
        """Open the WebSocket and begin receiving. Returns immediately; events() blocks."""
        if self._thread is not None:
            raise RuntimeError('StreamSession already started')
        self._started_at = time.time()
        self._thread = threading.Thread(target=self._thread_main, name=f'ai_router-live-stream-{self._model}', daemon=True)
        self._thread.start()

    def send_audio(self, pcm_bytes, sample_rate=16000):
        """Push a PCM chunk towards the model. Non-blocking."""
        if self._closed or self._stop.is_set() or not pcm_bytes:
            return
        self._in.put(('audio', bytes(pcm_bytes), int(sample_rate)))

    def send_video(self, image_bytes, mime_type='image/jpeg', stream_id=None):
        """Push a video/camera/screen JPEG frame towards the model. Non-blocking."""
        if self._closed or self._stop.is_set() or not image_bytes:
            return
        self._in.put(('video', bytes(image_bytes), str(mime_type or 'image/jpeg'), stream_id))

    def send_text(self, text, *, end_of_turn=True):
        """Inject a text turn mid-session (unsupported on gemini-live-duplex-1 — ignored safely)."""
        if self._closed or self._stop.is_set():
            return
        if not self.supports_text_input:
            log.debug('ai_router %s: send_text пропущен — full-duplex не поддерживает текстовые реплики в сессии.',
                      self._model)
            return
        self._in.put(('text', text, bool(end_of_turn)))

    def send_tool_response(self, call_id, name, response=None, *, is_error=False):
        """Answer a 'tool_call' event; response is a JSON-able dict."""
        if self._closed or self._stop.is_set():
            return
        self._in.put(('tool', call_id, name, dict(response or {}), bool(is_error)))

    def update_config(self, *, system=None, tools=None):
        """Send an interaction.update event on a Live Interactions session."""
        if self._closed or self._stop.is_set() or self._protocol != 'interactions':
            return
        payload = {'event_type': 'interaction.update'}
        if system is not None:
            payload['system_instruction'] = system
        if tools is not None:
            payload['tools'] = _to_interactions_tools(tools)
        if len(payload) > 1:
            self._in.put(('update', payload))

    def end_input(self):
        """Mark end of user audio stream; model finishes its reply and the socket closes."""
        if self._closed:
            return
        self._in.put(self._input_end_sentinel)

    def events(self):
        """Drain events until the session closes. Yields dicts; see class doc for shape."""
        waited = 0.0
        while True:
            if self._stop.is_set() and self._out.empty():
                yield {'type': 'closed'}
                return
            try:
                item = self._out.get(timeout=0.5)
            except queue.Empty:
                waited += 0.5
                if waited >= self._idle_s:
                    yield {'type': 'error', 'error': TimeoutError(f'Live stream idle for {int(self._idle_s)} s.')}
                    yield {'type': 'closed'}
                    return
                continue
            waited = 0.0
            if item is self._done_sentinel:
                yield {'type': 'closed'}
                return
            yield item

    def close(self):
        """Cancel the session; blocks briefly for a clean shutdown."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._in.put(self._input_end_sentinel)
        if self._loop is not None:
            try:
                self._loop.call_soon_threadsafe(lambda: None)
            except RuntimeError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)

    def _thread_main(self):
        self._loop = asyncio.new_event_loop()
        try:
            self._loop.run_until_complete(self._run())
        except BaseException as exc:
            self._out.put({'type': 'error', 'error': exc})
        finally:
            self._out.put(self._done_sentinel)
            try:
                self._loop.close()
            except Exception:
                pass

    async def _run(self):
        if self._protocol == 'interactions':
            await self._run_interactions()
        else:
            await self._run_bidi()

    # --- Classic BidiGenerateContent ------------------------------------------

    async def _run_bidi(self):
        async with self._client.aio.live.connect(model=self._model, config=self._config) as live:
            sender = asyncio.create_task(self._sender(live))
            receiver = asyncio.create_task(self._receiver(live))
            done, pending = await asyncio.wait([sender, receiver], return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in pending:
                try:
                    await task
                except BaseException:
                    pass
            for task in done:
                if task.exception():
                    raise task.exception()

    async def _sender(self, live):
        loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            try:
                item = await loop.run_in_executor(None, self._in.get, True, 0.3)
            except queue.Empty:
                continue
            if item is self._input_end_sentinel:
                try:
                    await live.send_realtime_input(audio_stream_end=True)
                except Exception:
                    pass
                return
            kind = item[0]
            if kind == 'audio':
                _, pcm, rate = item
                mime = f'audio/pcm;rate={rate}'
                await live.send_realtime_input(audio={'data': pcm, 'mime_type': mime})
            elif kind == 'video':
                _, img, mime, _stream_id = item
                await live.send_realtime_input(video={'data': img, 'mime_type': mime})
            elif kind == 'text':
                _, text, end_of_turn = item
                await live.send_client_content(turns=[{'role': 'user', 'parts': [{'text': text}]}],
                                               turn_complete=end_of_turn)
            elif kind == 'tool':
                _, call_id, name, response, _is_error = item
                await live.send_tool_response(function_responses=[{'id': call_id, 'name': name,
                                                                    'response': response}])

    async def _receiver(self, live):
        # google.genai receive() ends after every turn_complete; the socket stays open.
        while not self._stop.is_set():
            async for message in live.receive():
                if self._stop.is_set():
                    return
                self._put_message(message)

    def _put_message(self, message):
        if message.tool_call and message.tool_call.function_calls:
            self._out.put({'type': 'tool_call', 'calls': [
                {'id': call.id or '', 'name': call.name or '', 'args': dict(call.args or {})}
                for call in message.tool_call.function_calls]})
        content = message.server_content
        if content is None:
            return
        if content.model_turn:
            for part in content.model_turn.parts or []:
                if part.inline_data and part.inline_data.data:
                    self._out.put({'type': 'audio', 'data': part.inline_data.data, 'sample_rate': SAMPLE_RATE})
        if content.output_transcription and content.output_transcription.text:
            self._out.put({'type': 'text', 'role': 'assistant', 'text': content.output_transcription.text})
        if content.input_transcription and content.input_transcription.text:
            self._out.put({'type': 'text', 'role': 'user', 'text': content.input_transcription.text})
        if content.interrupted:
            self._out.put({'type': 'interrupted'})
        if content.turn_complete:
            self._out.put({'type': 'turn_complete'})

    # --- Live Interactions API (gemini-live-duplex-1, …) ----------------------

    def _interactions_create_kwargs(self):
        if isinstance(self._config, dict):
            kwargs = dict(self._config)
        else:
            kwargs = {}
        kwargs.setdefault('model', self._model)
        kwargs['store'] = False
        gen = dict(kwargs.get('generation_config') or {})
        ac = dict(gen.get('audio_config') or {})
        ac.setdefault('input_stream', f'audio/pcm;rate={INPUT_SAMPLE_RATE}')
        gen['audio_config'] = ac
        kwargs['generation_config'] = gen
        return kwargs

    async def _run_interactions(self):
        aio_inter = getattr(getattr(self._client, 'aio', None), 'interactions', None)
        if aio_inter is None or not hasattr(aio_inter, 'connect'):
            raise RequestError(
                'Для Live Interactions API (gemini-live-duplex-1) требуется google-genai>=3.11.0.',
                model=self._model, provider='gemini')

        create_kwargs = self._interactions_create_kwargs()
        interaction = await aio_inter.create(**create_kwargs, api_version='v1beta')
        interaction_id = _ev_get(interaction, 'id')
        if not interaction_id:
            raise RequestError('Live Interactions API не вернул interaction.id.',
                               model=self._model, provider='gemini')
        self._interaction_id = str(interaction_id)
        log.info('ai_router %s: Live Interactions сессия создана (id=%s).', self._model, self._interaction_id)

        pending_items = deque()
        audio_rates = {}
        transcript_sources = {}
        last_video_sent = {}

        while not self._stop.is_set():
            reconnect_flag = [False]
            end_requested = [False]
            async with aio_inter.connect(self._interaction_id, api_version='v1beta') as conn:
                sender = asyncio.create_task(self._interactions_sender(
                    conn, pending_items, last_video_sent, end_requested))
                receiver = asyncio.create_task(self._interactions_receiver(
                    conn, audio_rates, transcript_sources, reconnect_flag))
                done, pending = await asyncio.wait([sender, receiver], return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                for task in pending:
                    try:
                        await task
                    except BaseException:
                        pass
                if self._stop.is_set() and not reconnect_flag[0]:
                    try:
                        await conn.cancel()
                    except Exception:
                        pass
                for task in done:
                    exc = task.exception()
                    if exc is not None:
                        raise exc
            if reconnect_flag[0] and not self._stop.is_set() and not end_requested[0]:
                log.info('ai_router %s: interaction.requires_reconnection — переподключаюсь к %s.',
                         self._model, self._interaction_id)
                continue
            break

    async def _interactions_sender(self, conn, pending_items, last_video_sent, end_requested):
        loop = asyncio.get_running_loop()
        last_audio_at = time.monotonic()
        poll_timeout = min(0.2, self._keepalive_s / 2) if self._keepalive_s > 0 else 0.3

        while not self._stop.is_set():
            if pending_items:
                item = pending_items.popleft()
            else:
                try:
                    item = await loop.run_in_executor(None, self._in.get, True, poll_timeout)
                except queue.Empty:
                    if self.is_duplex and self._keepalive_s > 0 and time.monotonic() - last_audio_at >= self._keepalive_s:
                        await conn.send({
                            'event_type': 'input.audio.append',
                            'data': base64.b64encode(_DUPLEX_SILENCE_CHUNK).decode('ascii'),
                        })
                        last_audio_at = time.monotonic()
                    continue

            if item is self._input_end_sentinel:
                end_requested[0] = True
                if self._stop.is_set():
                    try:
                        await conn.cancel()
                    except Exception:
                        pass
                else:
                    try:
                        await conn.send({'event_type': 'input.audio.stop'})
                        await conn.complete()
                    except Exception:
                        pass
                return

            kind = item[0]
            if kind == 'audio':
                chunks = [item[1]]
                total = len(item[1])
                while total < _DUPLEX_AUDIO_BATCH_MAX_BYTES:
                    try:
                        nxt = self._in.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is not self._input_end_sentinel and nxt[0] == 'audio':
                        chunks.append(nxt[1])
                        total += len(nxt[1])
                    else:
                        pending_items.append(nxt)
                        break
                pcm = b''.join(chunks) if len(chunks) > 1 else chunks[0]
                await conn.send({
                    'event_type': 'input.audio.append',
                    'data': base64.b64encode(pcm).decode('ascii'),
                })
                last_audio_at = time.monotonic()
            elif kind == 'video':
                _, img, mime, stream_id = item
                # Drop stale frames queued behind a newer frame of the same stream.
                latest = (img, mime, stream_id)
                while True:
                    try:
                        nxt = self._in.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is not self._input_end_sentinel and nxt[0] == 'video' and nxt[3] == stream_id:
                        latest = (nxt[1], nxt[2], nxt[3])
                    else:
                        pending_items.append(nxt)
                        break
                key = latest[2] or ''
                now = time.monotonic()
                if self.is_duplex and now - last_video_sent.get(key, 0.0) < _DUPLEX_VIDEO_MIN_INTERVAL_S:
                    continue
                payload = {
                    'event_type': 'input.video.append',
                    'mime_type': latest[1],
                    'data': base64.b64encode(latest[0]).decode('ascii'),
                }
                if latest[2]:
                    payload['stream_id'] = latest[2]
                await conn.send(payload)
                last_video_sent[key] = now
            elif kind == 'text':
                _, text, end_of_turn = item
                await conn.send({
                    'event_type': 'input',
                    'content': [{'type': 'text', 'text': text}],
                    'mode': 'immediate' if end_of_turn else 'silent',
                })
            elif kind == 'tool':
                _, call_id, name, response, is_error = item
                payload = {
                    'event_type': 'function_result',
                    'call_id': call_id,
                    'name': name,
                    'result': response,
                }
                if is_error:
                    payload['is_error'] = True
                await conn.send(payload)
            elif kind == 'update':
                await conn.send(item[1])

    async def _interactions_receiver(self, conn, audio_rates, transcript_sources, reconnect_flag):
        step_emitted = False
        async for event in conn.receive():
            if self._stop.is_set():
                return
            ev_type = _ev_get(event, 'event_type') or ''
            if ev_type == 'output.audio.start':
                sid = _ev_get(event, 'stream_id') or ''
                audio_rates[sid] = _parse_sample_rate(_ev_get(event, 'mime_type'), SAMPLE_RATE)
            elif ev_type == 'output.audio.append':
                raw = _ev_get(event, 'data')
                if raw:
                    pcm = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
                    sid = _ev_get(event, 'stream_id') or ''
                    rate = audio_rates.get(sid, SAMPLE_RATE)
                    self._out.put({'type': 'audio', 'data': pcm, 'sample_rate': rate})
            elif ev_type == 'output.audio.stop':
                self._out.put({'type': 'turn_complete'})
            elif ev_type == 'output.interrupted':
                self._out.put({'type': 'interrupted'})
            elif ev_type == 'output.transcript.start':
                tid = _ev_get(event, 'transcript_id') or ''
                src = str(_ev_get(event, 'source') or '').lower()
                transcript_sources[tid] = 'user' if src == 'user' else 'assistant'
            elif ev_type == 'output.transcript.delta':
                text = _ev_get(event, 'text')
                t_type = str(_ev_get(event, 'transcription_type') or '').lower()
                if text and t_type != 'interim':
                    tid = _ev_get(event, 'transcript_id') or ''
                    role = transcript_sources.get(tid, 'assistant')
                    self._out.put({'type': 'text', 'role': role, 'text': text})
            elif ev_type == 'output.transcript.stop':
                tid = _ev_get(event, 'transcript_id') or ''
                transcript_sources.pop(tid, None)
            elif ev_type == 'function_call':
                call_id = _ev_get(event, 'call_id') or ''
                name = _ev_get(event, 'name') or ''
                args = _ev_get(event, 'arguments') or {}
                self._out.put({'type': 'tool_call', 'calls': [{'id': call_id, 'name': name, 'args': dict(args)}]})
            elif ev_type == 'step.delta':
                delta = _ev_get(event, 'delta')
                d_type = _ev_get(delta, 'type') if delta is not None else None
                if d_type == 'audio':
                    raw = _ev_get(delta, 'data')
                    if raw:
                        pcm = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
                        rate = _parse_sample_rate(_ev_get(delta, 'mime_type'), SAMPLE_RATE)
                        self._out.put({'type': 'audio', 'data': pcm, 'sample_rate': rate})
                        step_emitted = True
                elif d_type == 'text':
                    text = _ev_get(delta, 'text')
                    if text:
                        self._out.put({'type': 'text', 'role': 'assistant', 'text': text})
                        step_emitted = True
            elif ev_type == 'step.stop':
                if step_emitted:
                    self._out.put({'type': 'turn_complete'})
                    step_emitted = False
            elif ev_type == 'interaction.requires_reconnection':
                reconnect_flag[0] = True
            elif ev_type in ('interaction.completed', 'interaction.cancelled', 'interaction.canceled'):
                return
            elif ev_type == 'error':
                err = _ev_get(event, 'error')
                code = _ev_get(err, 'code') if err is not None else None
                msg = _ev_get(err, 'message') if err is not None else str(event)
                detail = f'Live Interactions error ({code}): {msg}' if code else f'Live Interactions error: {msg}'
                self._out.put({'type': 'error', 'error': RuntimeError(detail)})
