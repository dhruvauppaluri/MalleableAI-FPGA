import json

import numpy as np
import pytest

from tools.quality_bench import choice, compare, number, prepare, together


def test_numbers():
    assert number('so 3 x 4 = 12.\nAnswer: $1,234.00') == 1234
    assert number('Answer: -7.5 apples') == -7.5
    assert number('Answer: 18.') == 18
    assert number('none') is None


def test_questions_of_both_sources():
    arc = dict(question='q', choices=dict(text=['a', 'b', 'c'], label=['1', '2', '3']), answerKey='3')
    mmlu = dict(question='q', option_a='a', option_b='b', option_c='c', option_d='d', answer='B')
    assert choice(arc)['right'] == 2 and choice(mmlu)['right'] == 1
    assert choice(mmlu)['options'] == list('abcd')


def test_prepare(tmp_path):
    source = tmp_path / 'x.jsonl'
    source.write_text(json.dumps(dict(question='q', answer='2 + 2\n#### 1,004')) + '\n')
    prepare(type('A', (), dict(kind='number', source=source, output=tmp_path / 'x.json')))
    assert json.loads((tmp_path / 'x.json').read_text())['items'] == [dict(question='q', right=1004)]


def test_choices_compare_only_given_options():
    task = dict(kind='choice', items=[dict(options=list('abc'), right=2), dict(options=list('abcd'), right=0)])
    integer = {0: dict(loss=[3, 2, 1, 0, 0]), 1: dict(loss=[1, 2, 3, 4, 0])}
    floating = {0: dict(loss=[1, 2, 3, 0, 0]), 1: dict(loss=[1, 2, 3, 4, 0])}
    result = compare(task, integer, floating)
    assert result['right'] == dict(integer=1, floating=0.5) and result['same_answer'] == 0.5
    assert (result['only_integer_right'], result['only_floating_right']) == (1, 0)
    with pytest.raises(ValueError):
        compare(task, integer, {0: floating[0]})


def test_text():
    rows = {i: dict(loss=[1.0, 2.0], top=[1, 2]) for i in range(3)}
    other = {i: dict(loss=[1.0, 1.0], top=[1, 3]) for i in range(3)}
    result = compare(dict(kind='text'), rows, other)
    assert np.allclose(result['loss_difference'], 0.5) and np.allclose(result['same_next_token'], 0.5)


def test_forms_of_a_question_are_drawn_together():
    task = dict(items=[dict(options=list('ab'), right=0)] * 4)
    good, bad = dict(loss=[0, 1]), dict(loss=[1, 0])
    a, b = {i: good for i in range(4)}, {0: good, 1: good, 2: bad, 3: bad}
    result = together([task, task], [a, a], [b, b])
    assert result['questions'] == 4 and result['difference'][0] == 0.5
    assert result['difference'][1:] == compare(dict(kind='choice', items=task['items']), a, b)['difference'][1:]


def test_variants(tmp_path, capsys):
    from types import SimpleNamespace
    from tools.quality_bench import variants
    task = tmp_path / 'task.json'
    task.write_text(json.dumps(dict(kind='number', items=[dict(right=1), dict(right=2)])))
    for name, texts in (('floating', ('1', '2')), ('card', ('1', '3')), ('wide', ('1', '2'))):
        (tmp_path / f'{name}.jsonl').write_text(''.join(json.dumps(dict(item=i, text=t)) + '\n' for i, t in enumerate(texts)))
    variants(SimpleNamespace(task=task, floating=tmp_path / 'floating.jsonl', output=tmp_path / 'out.json',
                             forms=[tmp_path / 'card.jsonl', tmp_path / 'wide.jsonl']))
    out = json.loads((tmp_path / 'out.json').read_text())
    assert out['card']['right'] == 0.5 and out['card']['against_floating'][0] == -0.5
    assert out['wide']['against_first_form'][0] == 0.5
