"""SnapKV protocol checks on synthetic per-layer records. No model weights required."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import run_eval
import snapkv_32k as snap


def snapshot(layers, heads, devices, retained):
    size = retained * heads * 128 * 4
    rows = [
        dict(layer=i, key_dtype="torch.bfloat16", value_dtype="torch.bfloat16",
             device=devices[i * len(devices) // layers], shape=[1, heads, retained, 128],
             retained_tokens=retained, effective_kv_bytes=size)
        for i in range(layers)
    ]
    return dict(layers=rows, effective_kv_bytes=size * layers, allocated_kv_storage_bytes=size * layers)


def record(model, cards, key):
    layers, heads, _ = snap.KV_GEOMETRY[model]
    devices = [f"cuda:{i}" for i in range(cards)]
    prefill = snapshot(layers, heads, devices, 16320)
    final = snapshot(layers, heads, devices, 16447)
    return dict(
        status="ok", model="weights", model_config_sha256=snap.config_hash(model),
        config={**snap.PRESET, "model": "weights"}, method="snapkv", backend="transformers-reference",
        device_type="cuda", kv_devices=devices,
        model_architecture=dict(num_hidden_layers=layers, num_key_value_heads=heads, head_dim=128, vocab_size=152064),
        dtype="bfloat16", attention="sdpa", software=dict(transformers="4.53.3", kvpress="0.2.0"),
        dataset="passkey32k", id=key, answer=key, prompt_sha256=snap.prompt_hashes(model)[key],
        input_tokens=32640, max_new_tokens=128, generated_tokens=128, generated_token_ids=[1] * 128,
        fixed_output_length=True, finish_reason="fixed_length", warmup_runs=0, batch_size=1, repeat=0,
        press_skipped_short_prompt=False, press_skip_reason=None, prefill_cache_stats=prefill,
        final_cache_stats=final, prefill_kv_bytes=prefill["effective_kv_bytes"],
        final_kv_bytes=final["effective_kv_bytes"], kv_cache_bytes=final["effective_kv_bytes"],
    )


@pytest.mark.parametrize("model,non_thinking", [("Qwen2.5-7B-Instruct", False), ("Qwen3-8B", True)])
def test_prepare_checks_each_prompt_before_writing(tmp_path, monkeypatch, model, non_thinking):
    config = tmp_path / "config.json"
    config.write_bytes(b"{}")
    monkeypatch.setattr(snap, "config_hash", lambda _: snap.hashlib.sha256(config.read_bytes()).hexdigest())
    tokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: object())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=tokenizer))
    calls = []

    def prompt(tokenizer, length, key, **options):
        calls.append((key, length, options["non_thinking"]))
        return [key] * length

    monkeypatch.setattr(snap, "make_prompt", prompt)
    output = tmp_path / "test.jsonl"
    with pytest.raises(ValueError, match="Unexpected prompt"):
        snap.prepare(model, tmp_path, output)
    assert not output.exists()
    calls.clear()
    hashes = {str(key): run_eval.fingerprint([key] * 32640) for key in (87264, 31957)}
    monkeypatch.setattr(snap, "prompt_hashes", lambda _: hashes)
    snap.prepare(model, tmp_path, output)
    assert calls == [(87264, 32640, non_thinking), (31957, 32640, non_thinking)]
    for row, key in zip(run_eval.read_jsonl(output), hashes, strict=True):
        assert row == dict(id=key, dataset="passkey32k", answer=key, input_ids=[int(key)] * 32640,
                           max_new_tokens=128)


@pytest.mark.parametrize("model,cards", [
    ("Qwen2.5-7B-Instruct", 1), ("Qwen3-8B", 1), ("Qwen3-14B", 1),
    ("Qwen2.5-32B-Instruct", 2), ("Qwen3-32B", 2), ("Qwen2.5-72B-Instruct", 4),
])
def test_snapkv_pair(model, cards):
    results = snap.check(model, [record(model, cards, key) for key in ("87264", "31957")])
    for result in results:
        assert len(result["final_bytes_by_device"]) == cards
        assert sum(result["final_bytes_by_device"].values()) == result["snapkv_effective_bytes"]
        assert round(result["inquant_savings_pct"], 2) == (51.05 if "14B" in model else 54.15)


@pytest.mark.parametrize("damage", [
    lambda rows: rows.pop(),
    lambda rows: rows.reverse(),
    lambda rows: rows[1].update(prompt_sha256=rows[0]["prompt_sha256"]),
    lambda rows: rows[0].update(press_skipped_short_prompt=True),
    lambda rows: rows[1]["config"].update(warmup_runs=1),
    lambda rows: rows[1]["prefill_cache_stats"]["layers"][1].update(retained_tokens=16321),
    lambda rows: rows[1]["final_cache_stats"]["layers"].pop(),
    lambda rows: rows[0]["final_cache_stats"]["layers"][0].update(device="cuda:1"),
    lambda rows: rows[1]["final_cache_stats"]["layers"][1].update(shape=[1, 8, 16448, 128]),
    lambda rows: rows[0]["final_cache_stats"]["layers"][0].update(effective_kv_bytes=1),
])
def test_reject_unpaired_or_incomplete_measurement(damage):
    model = "Qwen3-32B"
    rows = [record(model, 2, key) for key in ("87264", "31957")]
    damage(rows)
    with pytest.raises(ValueError):
        snap.check(model, rows)


@pytest.mark.parametrize("damage", [
    None,
    lambda r: r.update(repeat=-1),
    lambda r: r.update(repeat=True),
    lambda r: r.update(repeat=1),
    lambda r: r.update(generated_tokens=1, generated_token_ids=[1]),
    lambda r: r["generated_token_ids"].pop(),
    lambda r: r.update(finish_reason="eos"),
    lambda r: r.update(input_tokens=32768),
    lambda r: r["final_cache_stats"].update(effective_kv_bytes=1),
    lambda r: r["prefill_cache_stats"]["layers"][0].update(layer=1),
    lambda r: r.update(final_kv_bytes=1),
])
def test_resume_validates_before_skipping(tmp_path, damage):
    args = SimpleNamespace(output=tmp_path / "resume.jsonl", resume=True, method="snapkv")
    row = dict(dataset="passkey32k", id="87264", answer="87264", input_ids=[1] * 32640)
    metadata = record("Qwen3-8B", 1, row["id"])
    key = run_eval.fingerprint([row])
    previous = dict(metadata, dataset_fingerprint=key, grading=run_eval.grading_protocol(row),
                    prompt_sha256=run_eval.fingerprint(row["input_ids"]))
    if damage:
        damage(previous)
    args.output.write_text(json.dumps(previous) + "\n", encoding="utf8")

    def resume():
        run_eval.write_results(args, metadata["config"], [row], metadata, key, False,
                               lambda _: pytest.fail("Unexpected generation"))

    if damage:
        with pytest.raises(ValueError):
            resume()
    else:
        resume()


def test_variable_length_short_prompt_keeps_the_whole_cache():
    row = record("Qwen3-8B", 1, "87264")
    row["config"]["fixed_output_length"] = False
    stats = snapshot(36, 8, row["kv_devices"], 96)
    size = stats["effective_kv_bytes"]
    row.update(input_tokens=96, generated_tokens=1, generated_token_ids=[0],
               fixed_output_length=False, finish_reason="eos", press_skipped_short_prompt=True,
               press_skip_reason=run_eval.snapkv_skip_reason(96, 64, 0.5),
               prefill_cache_stats=stats, final_cache_stats=stats,
               prefill_kv_bytes=size, final_kv_bytes=size, kv_cache_bytes=size)
    run_eval.validate_measurement(row, row["config"])


def test_dry_run_catches_context_overflow(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"max_position_embeddings": 32768}', encoding="utf8")
    data = tmp_path / "inputs.jsonl"
    data.write_text(json.dumps(dict(dataset="passkey32k", id="87264", input_ids=[1] * 32640)), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--model", str(tmp_path), "--data", str(data),
                                    "--output", str(tmp_path / "out.jsonl"), "--dry-run"])
    with pytest.raises(SystemExit, match="2"):
        run_eval.main()
