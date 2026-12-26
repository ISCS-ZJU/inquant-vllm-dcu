"""CPU checks for the FP32 reference used by check_operators.py."""
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from inquant.paged_kv.layout import PageLayout, pack_pages


@pytest.fixture
def ops(monkeypatch):
    # The CPU oracle needs no Triton runtime or GPU launch functions.
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = spec_from_file_location("check_operators", scripts / "check_operators.py")
    module = module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.syspath_prepend(str(scripts))
        patch.setitem(sys.modules, "triton", SimpleNamespace())
        patch.setitem(sys.modules, "triton.compiler.errors", SimpleNamespace(CompilationError=RuntimeError))
        patch.setitem(sys.modules, "inquant.paged_kv.kernels", SimpleNamespace(paged_decode=None))
        patch.setitem(sys.modules, "inquant.triton_attention", SimpleNamespace(SharedDecodeWorkspace=None))
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("reserved,sink,tail", [(4, 4, 8), (8, 4, 64), (8, 0, 8), (4, 2, 2)])
def test_unsealed_tail_counts_each_token_once(ops, reserved, sink, tail):
    layout = PageLayout(64, 1)
    pages = torch.empty(0, layout.page_bytes, dtype=torch.uint8)
    q = torch.zeros(1, 2, 128, dtype=torch.bfloat16)
    dense = q.new_full((2, 1, reserved + layout.block_size, 128), -9)
    dense[:, :, reserved:reserved + tail].zero_()
    dense[1, :, reserved:reserved + sink].fill_(1)
    dense[:, :, :sink].copy_(dense[:, :, reserved:reserved + sink])
    result = ops.decode_oracle(q, pages, dense, layout, tail, sink, 128 ** -0.5)
    torch.testing.assert_close(result, torch.full_like(q, sink / tail, dtype=torch.float32))


def test_sealed_history_replaces_sink_and_keeps_tail(ops):
    layout = PageLayout(64, 1)
    q = torch.zeros(1, 2, 128, dtype=torch.bfloat16)
    keys = q.new_zeros(1, 1, 64, 128)
    pages = pack_pages(keys, torch.ones_like(keys), layout, uniform=True)
    dense = q.new_zeros(2, 1, 68, 128)
    dense[1, :, :4].fill_(2)
    dense[1, :, 4:6].fill_(3)
    result = ops.decode_oracle(q, pages, dense, layout, 2, 4, 128 ** -0.5)
    expected = (4 * 2 + 60 + 2 * 3) / 66
    torch.testing.assert_close(result, torch.full_like(q, expected, dtype=torch.float32))


@pytest.mark.parametrize("tokens", [2, 17])
def test_cancellation_oracles_match_analytical_value(ops, tokens):
    if tokens == 2:
        exact = 32 * math.tanh(5 / 512 / math.sqrt(128))
    else:
        a, b = (math.exp((-8 + i / 1024) / math.sqrt(128)) for i in (206, 208))
        exact = 48 * (b - a) / (1 + 8 * (a + b))
    row = {}
    ops.cancellation_case(tokens, PageLayout(64, 4), row)
    assert row["fp32"] == pytest.approx(exact, abs=1e-5)
    assert row["oracle_fp32"] == pytest.approx(exact, abs=1e-5)
    assert row["oracle_max_abs_error"] <= 1e-5


def test_cancellation_rejects_faulty_oracle(ops, monkeypatch):
    monkeypatch.setattr(ops, "decode_oracle", lambda q, *args: torch.zeros_like(q, dtype=torch.float32))
    with pytest.raises(AssertionError):
        ops.cancellation_case(17, PageLayout(64, 4), {})
