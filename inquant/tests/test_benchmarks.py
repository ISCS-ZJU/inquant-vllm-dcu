import pytest

from inquant.benchmarks import generation_budget, ruler_score, validate_resume_row
from inquant.evaluation import fingerprint


def test_ruler_fractional_credit_and_aliases():
    assert ruler_score('ALPHA and beta', ['alpha', 'beta', 'gamma', 'delta'], 'niah_multivalue') == .5
    assert ruler_score('The city is PARIS.', ['Paris', 'City of Paris'], 'qa_1') == 1
    assert ruler_score('', ['a'], 'vt') == 0
    assert ruler_score('12345', ['234'], 'niah_single_1') == 1  # official substring semantics
    assert ruler_score('a\x01b', ['a\nb'], 'cwe') == 1
    with pytest.raises(ValueError):
        ruler_score('abc', [], 'vt')
    with pytest.raises(ValueError):
        ruler_score('abc', ['abc'], 'unrecognized')


def test_budget_and_resume_reject_changed_data_or_protocol():
    config = {'max_new_tokens': 128}
    row = {'dataset': 'ruler_v1', 'max_new_tokens': 30, 'input_ids': [1, 2]}
    previous = {'status': 'ok', 'dataset_fingerprint': 'original', 'max_new_tokens': 30,
                'grading': 'ruler-v1-substring-all-or-part-v1', 'prompt_sha256': fingerprint([1, 2])}
    validate_resume_row(previous, row, 'original', config)
    for field, value in [('dataset_fingerprint', 'modified'), ('max_new_tokens', 128),
                          ('grading', 'other'), ('prompt_sha256', 'other'), ('status', 'error')]:
        with pytest.raises(ValueError):
            validate_resume_row({**previous, field: value}, row, 'original', config)
    for budget in (0, -1, 129, 1.5, True):
        with pytest.raises(ValueError):
            generation_budget({'max_new_tokens': budget}, config)


def test_ruler_restores_assistant_answer_prefix():
    from inquant.benchmarks import ruler_prompt
    assert ruler_prompt({'input': 'question\nassistant:', 'answer_prefix': ' Answer:'}) == 'question\nassistant: Answer:'
    with pytest.raises(ValueError):
        ruler_prompt({'input': 'question'})
