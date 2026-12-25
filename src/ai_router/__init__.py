"""ai_router — shared keys and fault-tolerant requests to Gemini and OpenAI.

    import ai_router as ai

    ai.keys.add('gemini', 'AIza…')                   # once, for every project of this user
    result = ai.generate('Привет!', model='gemini-3.8-flash', temperature=0.7)
    print(result.text, result.model, result.key_label)

    result = ai.generate(messages=history, system=prompt, chain=['gemini-3.8-flash', 'gpt-5.4-mini'])

    speech = ai.speak('Привет!', voice='Kore', style='cheerful', chain=True)   # Gemini TTS
    speech.save('hello.wav')                          # guide: ai.tts_guide() / ai-router tts-guide

    result = ai.generate('Привет!', model='gemini-3.8-live')   # Live model: no RPD limit, speech-paced

    answer = ai.decide(text, {'needs_reply': 'Ждёт ли собеседник ответа?'})   # Decisions API: probabilities
    answer.data['needs_reply']['noul']                                         # P(yes), no text generation

Accounting goes to gemini_budget (per-key Gemini quotas) and openai_budget (the free
OpenAI pool); both are shared by every project on the machine.
"""

from . import keys, voices
from .decisions import decide
from .catalog import (DEFAULT_CHAIN, DEFAULT_LIGHT_CHAIN, DEFAULT_LIVE_MODEL, DEFAULT_TTS_CHAIN, default_chain,
                      default_model, default_tts_chain, is_retired, is_text_model, light_model, model_info, models,
                      provider_for, replacement, resolve, set_default_chain, set_default_tts_chain)
from .errors import (AllFailedError, Attempt, BudgetError, EmptyResponseError, KeysBusyError, NoKeysError,
                     RequestError, RouterError, SafetyError, StoppedError)
from .keys import LABELS, PROVIDERS
from .live import StreamSession as LiveStreamSession, is_duplex_model, is_live_model, stream_config as live_stream_config
from .request import normalize_messages
from .router import Context, Result, any_client, call, client_for, generate, stream, stream_call
from .status import live_models, reset_pauses, status, test_key
from .tts import SpeechResult, guide as tts_guide, speak, speak_stream

__version__ = '0.2.0'

__all__ = [
    'AllFailedError', 'Attempt', 'BudgetError', 'Context', 'DEFAULT_CHAIN', 'DEFAULT_LIGHT_CHAIN', 'DEFAULT_LIVE_MODEL',
    'DEFAULT_TTS_CHAIN', 'EmptyResponseError',
    'KeysBusyError', 'LABELS', 'LiveStreamSession', 'NoKeysError', 'PROVIDERS', 'RequestError', 'Result',
    'RouterError', 'SafetyError', 'SpeechResult', 'StoppedError', 'any_client', 'call', 'client_for',
    'decide', 'default_chain', 'default_model', 'default_tts_chain', 'generate', 'is_duplex_model', 'is_live_model', 'is_retired',
    'is_text_model', 'keys', 'light_model', 'live_models', 'live_stream_config', 'model_info', 'models',
    'normalize_messages', 'provider_for', 'replacement', 'reset_pauses', 'resolve', 'set_default_chain', 'set_default_tts_chain',
    'speak', 'speak_stream', 'status', 'stream', 'stream_call', 'test_key', 'tts_guide', 'voices',
]
