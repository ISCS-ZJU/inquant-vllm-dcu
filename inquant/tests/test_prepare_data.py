"""Retrieval inputs follow each model's chat format and exact token budget."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
import transformers

spec = importlib.util.spec_from_file_location('prepare_data', Path(__file__).parents[1] / 'scripts/prepare_data.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('family', ['qwen2', 'qwen3'])
def test_retrieval_uses_native_message_roles_and_local_tokenizer(tmp_path, monkeypatch, family):
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            expected = ['user'] if family == 'qwen3' else ['system', 'user']
            assert [m['role'] for m in messages] == expected
            assert kwargs.get('enable_thinking') is (False if family == 'qwen3' else None)
            return '<s>' + messages[-1]['content'] + '</s>'

        def encode(self, text, **kwargs):
            return list(text.encode())

    def tokenizer_from_pretrained(path, **kwargs):
        assert kwargs['local_files_only'] is True
        return Tokenizer()

    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', tokenizer_from_pretrained)
    monkeypatch.setattr(transformers.AutoConfig, 'from_pretrained', lambda *a, **k: SimpleNamespace(model_type=family))
    target = tmp_path / 'data.jsonl'
    monkeypatch.setattr(sys, 'argv', ['prepare_data', '--dataset', 'passkey', '--model', str(tmp_path),
        '--local-files-only', '--input-tokens', '1024', '--output', str(target)])
    module.main()
    rows = [json.loads(line) for line in target.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 3
    assert all(len(row['input_ids']) == 1024 for row in rows)
    assert all(row['dataset'] == 'passkey' for row in rows)
    assert len({row['dataset_fingerprint'] for row in rows}) == 1


def test_benchmark_jsonl_round_trips_utf8(tmp_path, monkeypatch):
    from inquant.evaluation import read_jsonl
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'scripts'))
    from prepare_benchmarks import write_dataset

    target = tmp_path / 'data.jsonl'
    answer = '检索结果 ∑ café 🧪'
    write_dataset([{'answer': answer}], target, {})
    assert answer.encode('utf-8') in target.read_bytes()
    assert read_jsonl(target)[0]['answer'] == answer
