"""Live models (bidiGenerateContent) through generate()/stream(), on a fake websocket session."""

import asyncio
import base64
import contextlib
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from helpers import (HANG, Clients, FakeGemini, FakeLive, ai, gemini_response, live_error, live_messages,
                     reset_dirs, router)

import gemini_budget as gb
from google.genai import types
from ai_router import errors, keys, live

QUOTA = 'You exceeded your current quota, please check your plan and billing details.'


class LiveModelTests(unittest.TestCase):
    def setUp(self):
        reset_dirs()
        self.k1 = keys.add('gemini', 'AIza-k1', label='Первый')
        self.k2 = keys.add('gemini', 'AIza-k2', label='Второй')

    def generate(self, clients, **kwargs):
        with mock.patch.object(router, 'client_for', clients):
            return ai.generate(**kwargs)

    def stream(self, clients, **kwargs):
        with mock.patch.object(router, 'client_for', clients):
            return list(ai.stream(**kwargs))

    def test_is_live_model(self):
        for model in ('gemini-3.8-live', 'models/gemini-3.1-flash-live-preview',
                      'gemini-2.5-flash-native-audio-preview-12-2025', 'gemini-9-live'):
            self.assertTrue(ai.is_live_model(model), model)
        for model in ('gemini-3.8-flash', 'gpt-5.4-mini', 'lyria-realtime-exp', 'gemini-3.8-flash-tts'):
            self.assertFalse(ai.is_live_model(model), model)

    def test_generate_sends_conversation_and_collects_transcription(self):
        fake = FakeLive([live_messages('Вас зовут ', 'Арсений.')])
        image = base64.b64encode(b'png-bytes').decode()
        result = self.generate(
            Clients(**{'AIza-k1': fake, 'AIza-k2': fake}), model='gemini-3.8-live', system='Ты кот',
            temperature=0.3, top_k=20, max_output_tokens=50, search=True, thinking='high', safety='off',
            gemini={'enable_affective_dialog': True, 'candidate_count': 1},
            messages=[{'role': 'user', 'parts': [{'text': 'Я Арсений'}, {'image_base64': image, 'mime_type': 'image/png'}]},
                      {'role': 'model', 'parts': [{'text': 'Привет'}]}],
            prompt='Как меня зовут?')
        self.assertEqual(result.text, 'Вас зовут Арсений.')
        self.assertEqual(result.finish_reason, 'STOP')
        self.assertEqual(result.usage['input_tokens'], 570)
        self.assertNotIsInstance(result, ai.SpeechResult)
        call = fake.calls[0]
        self.assertEqual(call['model'], 'gemini-3.8-live')
        self.assertTrue(call['turn_complete'])
        self.assertTrue(call['closed'])
        self.assertEqual([turn.role for turn in call['turns']], ['user', 'model', 'user'])
        self.assertEqual(call['turns'][0].parts[1].inline_data.data, b'png-bytes')
        config = call['config']
        self.assertEqual([m.value for m in config.response_modalities], ['AUDIO'])
        self.assertIsNotNone(config.output_audio_transcription)
        self.assertEqual(config.system_instruction, 'Ты кот')
        self.assertEqual((config.temperature, config.top_k), (0.3, 20))
        self.assertTrue(config.enable_affective_dialog)
        self.assertIsNone(config.max_output_tokens)
        self.assertIsNone(config.tools)
        note = next(n for n in result.notes if 'Live API' in n)
        for dropped in ('max_output_tokens', 'search', 'thinking', 'safety', 'candidate_count'):
            self.assertIn(dropped, note)
        self.assertEqual(sum(row['requests_today'] for key in ('AIza-k1', 'AIza-k2')
                             for row in gb.status(key) if row['model'] == 'gemini-3.8-live'), 1)

    def test_stream_yields_text_and_audio(self):
        pcm = b'\x01\x00' * 2400
        fake = FakeLive([live_messages('Раз, ', 'два.', audio=pcm)])
        events = self.stream(Clients(**{'AIza-k1': fake, 'AIza-k2': fake}), prompt='Считай',
                             model='gemini-3.8-live', audio=True, voice='puck')
        deltas = [e for e in events if e['type'] == 'delta']
        self.assertEqual(''.join(e.get('text', '') for e in deltas), 'Раз, два.')
        self.assertEqual(b''.join(e.get('audio', b'') for e in deltas), pcm * 2)
        result = events[-1]['result']
        self.assertIsInstance(result, ai.SpeechResult)
        self.assertEqual(result.text, 'Раз, два.')
        self.assertEqual(result.audio[:4], b'RIFF')
        self.assertEqual(result.pcm, pcm * 2)
        self.assertEqual(result.sample_rate, 24000)
        self.assertEqual(result.duration_s, 0.2)
        self.assertEqual(result.voices, {'': 'Puck'})
        voice = fake.calls[0]['config'].speech_config.voice_config.prebuilt_voice_config.voice_name
        self.assertEqual(voice, 'Puck')

    def test_text_only_stream_has_no_audio(self):
        fake = FakeLive([live_messages('Да.', audio=b'\x00\x00')])
        events = self.stream(Clients(**{'AIza-k1': fake, 'AIza-k2': fake}), prompt='x', model='gemini-3.8-live')
        self.assertFalse(any('audio' in e for e in events if e['type'] == 'delta'))
        self.assertIsNone(events[-1]['result'].data)

    def test_unknown_voice_is_dropped(self):
        fake = FakeLive([live_messages('Да.')])
        result = self.generate(Clients(**{'AIza-k1': fake, 'AIza-k2': fake}), prompt='x', model='gemini-3.8-live',
                               audio=True, voice='voices/custom-123')
        self.assertIsNone(fake.calls[0]['config'].speech_config)
        self.assertTrue(any('базовых голосов' in n for n in result.notes))
        self.assertEqual(result.voices, {})

    def test_audio_on_ordinary_model_is_a_note(self):
        fake = FakeGemini([gemini_response('ok')])
        result = self.generate(Clients(**{'AIza-k1': fake, 'AIza-k2': fake}), prompt='x', model='gemini-3.6-flash',
                               audio=True)
        self.assertNotIsInstance(result, ai.SpeechResult)
        self.assertTrue(any('только у Live-моделей' in n for n in result.notes))

    def test_json_mode_and_unsuitable_models_move_the_chain_on(self):
        fake_live = FakeLive([live_messages('нет')])
        fake = FakeGemini([gemini_response('{"ok": true}')])
        fake.aio = fake_live.aio
        clients = Clients(**{'AIza-k1': fake, 'AIza-k2': fake})
        for model in ('gemini-3.5-live-translate-preview', 'gemini-3.8-live-extended-thinking'):
            with self.assertRaises(ai.RequestError):
                self.generate(clients, prompt='x', model=model)
        with self.assertRaises(ai.RequestError) as caught:
            self.generate(clients, prompt='x', model='gemini-3.8-live', json_mode=True)
        self.assertIn('JSON', caught.exception.message)
        result = self.generate(clients, prompt='x', chain=['gemini-3.8-live', 'gemini-3.6-flash'],
                               json_schema={'type': 'object'})
        self.assertEqual(result.model, 'gemini-3.6-flash')
        self.assertEqual(result.data, {'ok': True})
        self.assertEqual(fake_live.calls, [])

    def test_quota_close_rotates_key_and_pauses_model(self):
        busy = FakeLive([live_error(1011, QUOTA)])
        good = FakeLive([live_messages('ok')])
        result = self.generate(Clients(**{'AIza-k1': busy, 'AIza-k2': good}), prompt='x', model='gemini-3.8-live')
        self.assertEqual(result.key_id, self.k2['id'])
        self.assertEqual(result.attempts[0].kind, 'quota')
        self.assertIn('минутная квота', result.attempts[0].message)
        self.assertTrue(gb.status('AIza-k1', 'gemini-3.8-live')['blocked'])

    def test_bad_key_close_rejects_key(self):
        invalid = FakeLive([live_error(1007, 'API key not valid. Please pass a valid API key.')])
        good = FakeLive([live_messages('ok')])
        self.generate(Clients(**{'AIza-k1': invalid, 'AIza-k2': good}), prompt='x', model='gemini-3.8-live')
        row = next(k for k in ai.status()['keys'] if k['id'] == self.k1['id'])
        self.assertTrue(row['rejected'])

    def test_abnormal_close_retries_same_key(self):
        flaky = FakeLive([live_error(1006, 'abnormal closure [internal]'), live_messages('ok')])
        clients = Clients(**{'AIza-k1': flaky, 'AIza-k2': flaky})
        result = self.generate(clients, prompt='x', model='gemini-3.8-live')
        self.assertEqual(result.text, 'ok')
        self.assertEqual(len(flaky.calls), 2)
        self.assertEqual(len(set(clients.used)), 1)

    def test_empty_answer(self):
        fake = FakeLive([live_messages()])
        with self.assertRaises(ai.EmptyResponseError):
            self.generate(Clients(**{'AIza-k1': fake, 'AIza-k2': fake}), prompt='x', model='gemini-3.8-live')

    def test_idle_timeout_moves_to_next_key(self):
        silent = FakeLive([[HANG]])
        good = FakeLive([live_messages('ok')])
        started = time.time()
        result = self.generate(Clients(**{'AIza-k1': silent, 'AIza-k2': good}), prompt='x', model='gemini-3.8-live',
                               timeout_s=1)
        self.assertLess(time.time() - started, 5)
        self.assertEqual(result.attempts[0].kind, 'timeout')
        self.assertEqual(result.text, 'ok')
        self.assertTrue(silent.calls[0]['closed'])

    def test_stop_event_ends_a_hanging_answer(self):
        messages = live_messages('Начало')
        fake = FakeLive([[messages[0], HANG]])
        stop = threading.Event()
        with mock.patch.object(router, 'client_for', Clients(**{'AIza-k1': fake, 'AIza-k2': fake})):
            with self.assertRaises(ai.StoppedError):
                for event in ai.stream('x', model='gemini-3.8-live', stop_event=stop):
                    if event['type'] == 'delta':
                        stop.set()
        self.assertTrue(fake.calls[0]['closed'])

    def test_works_inside_a_running_event_loop(self):
        fake = FakeLive([live_messages('ok')])

        async def caller():
            return self.generate(Clients(**{'AIza-k1': fake, 'AIza-k2': fake}), prompt='x', model='gemini-3.8-live')

        self.assertEqual(asyncio.run(caller()).text, 'ok')


class LiveClassificationTests(unittest.TestCase):
    def test_close_codes(self):
        cases = [
            (1007, 'API key not valid. Please pass a valid API key.', 'bad_key', '*'),
            (1008, 'models/gemini-9-live is not found for API version v1beta, or is not supported for '
                   'bidiGenerateContent.', 'model_unavailable', 'gemini-3.8-live'),
            (1011, QUOTA, 'quota', 'gemini-3.8-live'),
            (1011, 'Internal error encountered.', 'server', None),
            (1006, 'abnormal closure [internal]', 'server', None),
            (1007, 'Request contains an invalid argument.', 'bad_request', None),
        ]
        for code, reason, kind, scope in cases:
            with self.subTest(code=code, kind=kind):
                failure = errors.classify_gemini(live_error(code, reason), 'gemini-3.8-live', now=1000)
                self.assertEqual(failure.kind, kind)
                self.assertEqual(failure.scope, scope)
                self.assertIn(f'Live API {code}', failure.raw)
        quota = errors.classify_gemini(live_error(1011, QUOTA), 'gemini-3.8-live', now=1000)
        self.assertEqual(quota.until, 1060)


class _TurnByTurnLive:
    """Like google.genai AsyncSession: receive() stops after each turn_complete; once the
    script is exhausted it waits, as a live socket with nothing to say does."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.aio = SimpleNamespace(live=SimpleNamespace(connect=self._connect))

    @contextlib.asynccontextmanager
    async def _connect(self, model, config):
        async def receive():
            if not self.turns:
                await asyncio.Event().wait()
            for message in self.turns.pop(0):
                await asyncio.sleep(0)
                yield message

        async def send_realtime_input(**kwargs):
            self.realtime_inputs.append(kwargs)

        async def send_tool_response(function_responses):
            self.tool_responses.append(function_responses)

        yield SimpleNamespace(receive=receive, send_realtime_input=send_realtime_input,
                              send_tool_response=send_tool_response)

    tool_responses = None
    realtime_inputs = None


class _FakeInteractionsClient:
    """Fake client.aio.interactions supporting create() and multi-connection connect()."""

    def __init__(self, connections_events):
        # list of lists: one script per connect() call (allows testing requires_reconnection)
        self.connections_events = [list(ev) for ev in connections_events]
        self.created = []
        self.connected_ids = []
        self.sent = []
        self.cancelled = 0
        self.completed = 0
        self.aio = SimpleNamespace(interactions=SimpleNamespace(
            create=self._create,
            connect=self._connect,
        ))

    async def _create(self, **kwargs):
        self.created.append(kwargs)
        return SimpleNamespace(id='int_duplex_42')

    @contextlib.asynccontextmanager
    async def _connect(self, interaction_id, **kwargs):
        self.connected_ids.append(interaction_id)
        script = self.connections_events.pop(0) if self.connections_events else []

        async def send(payload):
            self.sent.append(payload)

        async def receive():
            for ev in script:
                if isinstance(ev, (int, float)):
                    await asyncio.sleep(ev)
                else:
                    await asyncio.sleep(0)
                    yield ev

        async def cancel():
            self.cancelled += 1

        async def complete():
            self.completed += 1

        yield SimpleNamespace(send=send, receive=receive, cancel=cancel, complete=complete)


class StreamSessionTests(unittest.TestCase):
    def test_tool_call_event_and_response(self):
        call = types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[
            types.FunctionCall(id='c1', name='hang_up', args={})]))
        fake = _TurnByTurnLive([[call] + live_messages('Пока.')])
        fake.tool_responses = []
        fake.realtime_inputs = []
        session = live.StreamSession(fake, 'gemini-3.8-live', None, idle_s=2)
        session.start()
        calls = []
        try:
            for event in session.events():
                if event['type'] == 'tool_call':
                    calls = event['calls']
                    session.send_tool_response('c1', 'hang_up', {'result': 'ok'})
                if event['type'] in ('closed', 'error', 'turn_complete'):
                    break
            deadline = time.time() + 2
            while not fake.tool_responses and time.time() < deadline:
                time.sleep(0.05)
        finally:
            session.close()
        self.assertEqual(calls, [{'id': 'c1', 'name': 'hang_up', 'args': {}}])
        self.assertEqual(fake.tool_responses, [[{'id': 'c1', 'name': 'hang_up', 'response': {'result': 'ok'}}]])

    def test_session_survives_turn_complete(self):
        fake = _TurnByTurnLive([live_messages('Алло?'), live_messages('Да, слышу.')])
        fake.realtime_inputs = []
        session = live.StreamSession(fake, 'gemini-3.8-live', None, idle_s=2)
        session.start()
        texts = []
        try:
            for event in session.events():
                if event['type'] == 'text':
                    texts.append(event['text'])
                if event['type'] in ('closed', 'error') or len(texts) == 2:
                    break
        finally:
            session.close()
        self.assertEqual(texts, ['Алло?', 'Да, слышу.'])

    def test_bidi_send_video(self):
        fake = _TurnByTurnLive([live_messages('Вижу кота!')])
        fake.realtime_inputs = []
        session = live.StreamSession(fake, 'gemini-4-live', None, idle_s=2)
        session.start()
        session.send_video(b'\xff\xd8fake-jpeg', mime_type='image/jpeg', stream_id='camera')
        try:
            deadline = time.time() + 2
            while not any('video' in x for x in fake.realtime_inputs) and time.time() < deadline:
                time.sleep(0.02)
        finally:
            session.close()
        videos = [x['video'] for x in fake.realtime_inputs if 'video' in x]
        self.assertEqual(videos, [{'data': b'\xff\xd8fake-jpeg', 'mime_type': 'image/jpeg'}])


class DuplexInteractionsTests(unittest.TestCase):
    def test_is_duplex_model_and_stream_config(self):
        self.assertTrue(ai.is_duplex_model('gemini-live-duplex-1'))
        self.assertTrue(ai.is_duplex_model('models/gemini-live-duplex-1'))
        self.assertTrue(ai.is_live_model('gemini-live-duplex-1'))
        self.assertFalse(ai.is_duplex_model('gemini-4-live'))
        self.assertFalse(ai.is_duplex_model('gemini-live-1'))

        tool = types.Tool(function_declarations=[types.FunctionDeclaration(
            name='hang_up', description='Положить трубку.')])
        cfg = ai.live_stream_config(
            'gemini-live-duplex-1',
            system='Ты друг.',
            voice='fola',
            temperature=0.6,
            thinking_level='low',
            proactive_audio=True,
            proactive_video=True,
            tools=[tool],
        )
        self.assertIsInstance(cfg, dict)
        self.assertEqual(cfg['model'], 'gemini-live-duplex-1')
        self.assertFalse(cfg['store'])
        self.assertEqual(cfg['system_instruction'], 'Ты друг.')
        gen = cfg['generation_config']
        self.assertEqual(gen['audio_config']['input_stream'], 'audio/pcm;rate=16000')
        self.assertEqual(gen['speech_config'], [{'voice': 'fola'}])
        self.assertEqual(gen['thinking_level'], 'low')
        self.assertEqual(gen['temperature'], 0.6)
        self.assertEqual(gen['proactivity_config'], {'proactive_audio': True, 'proactive_video': True})
        self.assertEqual(cfg['tools'], [{'type': 'function', 'name': 'hang_up', 'description': 'Положить трубку.'}])

        # minimal is rejected by Duplex 1 and must not be sent.
        cfg_min = ai.live_stream_config('gemini-live-duplex-1', thinking_level='minimal')
        self.assertNotIn('thinking_level', cfg_min['generation_config'])

    def test_duplex_audio_video_transcript_and_tool_call(self):
        pcm_out = b'\x10\x00' * 120
        script = [
            0.05,
            {'event_type': 'interaction.connected'},
            {'event_type': 'output.transcript.start', 'transcript_id': 'u1', 'source': 'user'},
            {'event_type': 'output.transcript.delta', 'transcript_id': 'u1', 'text': 'черновик', 'transcription_type': 'interim'},
            {'event_type': 'output.transcript.delta', 'transcript_id': 'u1', 'text': 'Привет!', 'transcription_type': 'final'},
            {'event_type': 'output.transcript.stop', 'transcript_id': 'u1'},
            {'event_type': 'output.audio.start', 'stream_id': 'a1', 'mime_type': 'audio/pcm;rate=24000'},
            {'event_type': 'output.audio.append', 'stream_id': 'a1', 'data': base64.b64encode(pcm_out).decode('ascii')},
            {'event_type': 'output.transcript.start', 'transcript_id': 'm1', 'source': 'model'},
            {'event_type': 'output.transcript.delta', 'transcript_id': 'm1', 'text': 'Вижу тебя!', 'transcription_type': 'final'},
            {'event_type': 'output.interrupted'},
            {'event_type': 'output.audio.stop', 'stream_id': 'a1'},
            {'event_type': 'function_call', 'call_id': 'fc_1', 'name': 'hang_up', 'arguments': {'reason': 'bye'}},
            0.05,
            {'event_type': 'interaction.completed'},
        ]
        fake = _FakeInteractionsClient([script])
        cfg = ai.live_stream_config('gemini-live-duplex-1', system='Ты кот', voice='Puck')
        session = live.StreamSession(fake, 'gemini-live-duplex-1', cfg, idle_s=3, keepalive_s=0)
        self.assertEqual(session.protocol, 'interactions')
        self.assertTrue(session.is_duplex)
        self.assertFalse(session.supports_text_input)
        session.start()
        session.send_text('не должно уйти')
        session.send_audio(b'\x01\x02' * 160, sample_rate=16000)
        session.send_video(b'\xff\xd8cam1', mime_type='image/jpeg', stream_id='camera')

        received = []
        try:
            for ev in session.events():
                received.append(ev)
                if ev['type'] == 'tool_call':
                    session.send_tool_response('fc_1', 'hang_up', {'ok': True})
                if ev['type'] == 'closed':
                    break
        finally:
            session.close()

        self.assertEqual(session.interaction_id, 'int_duplex_42')
        self.assertEqual(len(fake.created), 1)
        self.assertFalse(fake.created[0]['store'])
        self.assertEqual(fake.created[0]['api_version'], 'v1beta')
        sent_types = [p['event_type'] for p in fake.sent]
        self.assertIn('input.audio.append', sent_types)
        self.assertIn('input.video.append', sent_types)
        self.assertNotIn('input', sent_types)
        video_ev = next(p for p in fake.sent if p['event_type'] == 'input.video.append')
        self.assertEqual(video_ev['stream_id'], 'camera')
        self.assertEqual(video_ev['mime_type'], 'image/jpeg')
        self.assertEqual(base64.b64decode(video_ev['data']), b'\xff\xd8cam1')

        texts = [(e['role'], e['text']) for e in received if e['type'] == 'text']
        self.assertEqual(texts, [('user', 'Привет!'), ('assistant', 'Вижу тебя!')])
        audios = [e for e in received if e['type'] == 'audio']
        self.assertEqual(len(audios), 1)
        self.assertEqual(audios[0]['data'], pcm_out)
        self.assertEqual(audios[0]['sample_rate'], 24000)
        self.assertTrue(any(e['type'] == 'interrupted' for e in received))
        self.assertTrue(any(e['type'] == 'turn_complete' for e in received))
        tool_ev = next(e for e in received if e['type'] == 'tool_call')
        self.assertEqual(tool_ev['calls'], [{'id': 'fc_1', 'name': 'hang_up', 'args': {'reason': 'bye'}}])

    def test_duplex_reconnects_transparently_on_requires_reconnection(self):
        leg1 = [
            {'event_type': 'output.transcript.start', 'transcript_id': 'm1', 'source': 'model'},
            {'event_type': 'output.transcript.delta', 'transcript_id': 'm1', 'text': 'Часть 1. ', 'transcription_type': 'final'},
            {'event_type': 'interaction.requires_reconnection'},
        ]
        leg2 = [
            {'event_type': 'output.transcript.delta', 'transcript_id': 'm1', 'text': 'Часть 2.', 'transcription_type': 'final'},
            {'event_type': 'interaction.completed'},
        ]
        fake = _FakeInteractionsClient([leg1, leg2])
        cfg = ai.live_stream_config('gemini-live-duplex-1', system='Тест')
        session = live.StreamSession(fake, 'gemini-live-duplex-1', cfg, idle_s=3, keepalive_s=0)
        session.start()
        texts = []
        try:
            for ev in session.events():
                if ev['type'] == 'text':
                    texts.append(ev['text'])
                if ev['type'] == 'closed':
                    break
        finally:
            session.close()
        self.assertEqual(fake.connected_ids, ['int_duplex_42', 'int_duplex_42'])
        self.assertEqual(''.join(texts), 'Часть 1. Часть 2.')

    def test_websocket_error_classification(self):
        from google.genai._interactions_errors import APIWebSocketError
        quota_ws = APIWebSocketError('quota exceeded', close_code=1011)
        f1 = errors.classify_gemini(quota_ws, 'gemini-live-duplex-1', now=1000)
        self.assertEqual(f1.kind, 'quota')
        http_429 = APIWebSocketError('too many requests', http_status=429)
        f2 = errors.classify_gemini(http_429, 'gemini-live-duplex-1', now=1000)
        self.assertEqual(f2.kind, 'quota')


if __name__ == '__main__':
    unittest.main()
