import unittest
from types import SimpleNamespace
from unittest import mock

from helpers import Clients, ai, daily_quota, reset_dirs, router

import gemini_budget as gb
import httpx
from google.genai._gaos.lib import compat_errors

from ai_router import keys
from ai_router.errors import classify
from ai_router.request import _level


def nextgen_error(status, body):
    request = httpx.Request('POST', 'https://generativelanguage.googleapis.com/v1beta/decisions')
    response = httpx.Response(status, request=request, json=body)
    cls = {429: compat_errors.RateLimitError, 400: compat_errors.BadRequestError,
           404: compat_errors.NotFoundError}[status]
    return cls(f'Error code: {status} - {body}', response=response, body=body)


def answer(**fields):
    return SimpleNamespace(model_dump=lambda exclude_none=True: dict(fields))


class FakeDecisions:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.decisions = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, BaseException):
            raise item
        return item


def decision_response():
    return SimpleNamespace(answers={'reply': answer(type='noul', noul=0.9, confidence=0.9)},
                           usage=SimpleNamespace(total_input_tokens=40, total_tokens=40))


class DecideTests(unittest.TestCase):
    def setUp(self):
        reset_dirs()
        keys.add('gemini', 'AIza-k1', label='Первый')
        keys.add('gemini', 'AIza-k2', label='Второй')

    def test_shorthand_question_and_quota_accounting(self):
        fake = FakeDecisions([decision_response()])
        with mock.patch.object(router, 'client_for', Clients(**{'AIza-k1': fake, 'AIza-k2': fake})):
            result = ai.decide('Ты тут?', {'reply': 'Ждёт ли собеседник ответа?'})
        self.assertEqual(result.data, {'reply': {'type': 'noul', 'noul': 0.9, 'confidence': 0.9}})
        self.assertEqual(result.model, 'gemini-decision-2')
        self.assertEqual(result.usage['input_tokens'], 40)
        call = fake.calls[0]
        self.assertEqual(call['questions'], {'reply': {'type': 'noul', 'instructions': 'Ждёт ли собеседник ответа?'}})
        self.assertEqual(call['api_version'], 'v1beta')
        used = sum(row['requests_today'] for key in ('AIza-k1', 'AIza-k2')
                   for row in gb.status(key) if row['model'] == 'gemini-decision-2')
        self.assertEqual(used, 1)

    def test_daily_quota_moves_to_next_key(self):
        quota = nextgen_error(429, {'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED', 'message': 'quota',
                                              'details': daily_quota()}})
        first, second = FakeDecisions([quota]), FakeDecisions([decision_response()])
        clients = Clients(**{'AIza-k1': first, 'AIza-k2': second})
        with mock.patch.object(router, 'client_for', clients):
            result = ai.decide('x', {'reply': 'y?'})
        self.assertEqual(result.key_label, 'Второй')
        self.assertEqual(result.attempts[0].kind, 'quota')

    def test_bad_request_is_not_retried(self):
        error = nextgen_error(400, {'error': {'message': 'criteria: must have between 2 and 255 options',
                                              'code': 'invalid_request'}})
        fake = FakeDecisions([error])
        with mock.patch.object(router, 'client_for', Clients(**{'AIza-k1': fake, 'AIza-k2': fake})):
            with self.assertRaises(ai.RequestError) as caught:
                ai.decide('x', {'q': {'type': 'choice', 'instructions': 'y?', 'criteria': {'a': 'b'}}})
        self.assertIn('between 2 and 255', caught.exception.message)
        self.assertEqual(len(fake.calls), 1)


class NextGenErrorTests(unittest.TestCase):
    def test_bad_key(self):
        error = nextgen_error(400, {'error': {'code': 400, 'message': 'API key not valid.', 'status': 'INVALID_ARGUMENT',
                                              'details': [{'reason': 'API_KEY_INVALID'}]}})
        self.assertEqual(classify(error, 'gemini', 'gemini-decision-1').kind, 'bad_key')

    def test_unknown_model(self):
        error = nextgen_error(404, {'error': {'message': 'Requested model not found.', 'code': 'not_found'}})
        self.assertEqual(classify(error, 'gemini', 'gemini-decision-9').kind, 'model_unavailable')


class ThinkingLevelTests(unittest.TestCase):
    def test_xhigh_only_where_supported(self):
        hydrogen, flash = gb.thinking_style('gemini-4-hydrogen'), gb.thinking_style('gemini-3.8-flash')
        self.assertEqual(_level('xhigh', hydrogen), 'XHIGH')
        self.assertEqual(_level('xhigh', flash), 'HIGH')
        self.assertEqual(_level(False, hydrogen), 'LOW')
        self.assertEqual(_level('minimal', hydrogen), 'LOW')


if __name__ == '__main__':
    unittest.main()
