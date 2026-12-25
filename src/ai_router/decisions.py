"""Gemini Decisions API: calibrated answers to closed questions, no text generation.

    result = ai.decide('Маша: ты вообще живой?', {
        'needs_reply': 'Ждёт ли собеседник ответа?',                       # shorthand for a yes/no question
        'mood': {'type': 'choice', 'instructions': 'Настроение?',
                 'criteria': {'happy': 'весёлое', 'hurt': 'обиженное'}},
        'urgency': {'type': 'score', 'instructions': 'Насколько срочно ответить?',
                    'criteria': ['не срочно', 'в течение дня', 'немедленно']},
    })
    result.data['needs_reply']   # {'type': 'noul', 'noul': 0.92, 'confidence': 0.92}
"""

import json

import gemini_budget as gb

from . import router

DEFAULT_MODEL = gb.DEFAULT_DECISION_MODEL


def _questions(questions):
    if not questions:
        raise ValueError('Нужен хотя бы один вопрос.')
    return {name: {'type': 'noul', 'instructions': question} if isinstance(question, str) else question
            for name, question in questions.items()}


def decide(input, questions, *, model=DEFAULT_MODEL, on_event=None, **routing):
    """Probabilities for each question about one shared input, in a single forward pass.

    input: text or a list of parts ({'type': 'text', 'text'}, {'type': 'image', 'data': base64 | 'uri',
    'mime_type'}, audio/video/pdf alike). questions: {name: {'type': 'noul' | 'choice' | 'score',
    'instructions', 'criteria'}}; a plain string is a yes/no question. Up to 1000 questions per call.
    Returns Result: result.data = {name: answer}, where an answer has 'confidence' and
    'noul' (P(yes)) | 'choice' + 'probabilities' | 'score' + 'probabilities' + 'legend'.
    Routing options are the same as in call().
    """
    questions = _questions(questions)
    run = router._routing(routing)
    if routing:
        raise TypeError(f'Неизвестные параметры decide(): {", ".join(routing)}')
    if run.input_tokens is None:
        run.input_tokens = len(json.dumps([input, questions], ensure_ascii=False)) // 3
    run.expected_output_tokens = 0

    def perform(client, ctx):
        if ctx.provider != 'gemini':
            raise ValueError(f'Decisions API есть только у Gemini, а не у {ctx.model}.')
        response = client.decisions.create(model=ctx.model, input=input, questions=questions,
                                           api_version='v1beta')
        usage = response.usage
        yield {'type': '_final', 'response': response, 'parsed': {
            'text': '',
            'data': {name: answer.model_dump(exclude_none=True) for name, answer in (response.answers or {}).items()},
            'usage': {'input_tokens': getattr(usage, 'total_input_tokens', None), 'output_tokens': 0,
                      'total_tokens': getattr(usage, 'total_tokens', None)}}}

    return router._drive(router._execute(router._models(model, None), perform, run, []), on_event)
