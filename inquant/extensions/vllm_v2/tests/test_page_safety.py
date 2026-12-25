"""CPU checks for page history, layer validation and physical block reuse."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from inquant.paged_kv.layout import PageLayout
from inquant_vllm_v2.paged_attention import PageStep, PagedAttention


def test_audit_checks_history_before_decode_and_allows_a_new_request(monkeypatch):
    monkeypatch.setenv("INQUANT_V2_AUDIT_PAGES", "1")
    layout = PageLayout(64, 1)
    state = PagedAttention(layout, 128 ** -0.5)
    pool = torch.zeros(5, layout.page_bytes, dtype=torch.uint8)
    x = torch.zeros(128, 1, 128, dtype=torch.bfloat16)
    values = x.clone()
    values[64:] = 1
    # The scheduler can reuse the table storage between steps.
    table = torch.tensor([[1, 2, 3, 99]], dtype=torch.int32)
    prefill = PageStep(128, 0, 1, table[0])
    state.forward(x, x, values, pool, prefill, torch.empty_like(x))
    metadata = SimpleNamespace(num_reqs=1, causal=True, num_actual_tokens=1,
                               slot_mapping=torch.tensor([192]), query_start_loc_cpu=torch.tensor([0, 1]),
                               seq_lens=torch.tensor([129]), block_table_tensor=table)

    def decode(second_page):
        table[0, 1] = second_page
        step = PageStep.from_metadata(metadata, 64, 0)
        return state.forward(x[:1], x[:1], x[:1], pool, step, torch.empty_like(x[:1]))

    for page, problem in ((1, "reuses"), (4, "changed a sealed"), (5, "outside"), (0, "outside")):
        with pytest.raises(RuntimeError, match=problem):
            decode(page)
        assert state.tokens == 128 and state.decode_calls == 0
    assert decode(2)[0, 0, 0].item() == pytest.approx(64 / 129, abs=0.002)
    table[0, :2] = torch.tensor([2, 1])
    state.forward(x, x, values, pool, PageStep(128, 0, 2, table[0]), torch.empty_like(x))
    assert state.prefill_calls == 2


def test_audit_bounds_before_first_page_write(monkeypatch):
    monkeypatch.setenv("INQUANT_V2_AUDIT_PAGES", "1")
    layout = PageLayout(64, 1)
    pool = torch.zeros(3, layout.page_bytes, dtype=torch.uint8)
    x = torch.zeros(128, 1, 128, dtype=torch.bfloat16)
    state = PagedAttention(layout, 128 ** -0.5, seal_batch_pages=1)
    with pytest.raises(RuntimeError, match="outside"):
        state.forward(x, x, x, pool, PageStep(128, 0, 1, torch.tensor([1, 3])), torch.empty_like(x))
    assert pool.count_nonzero() == 0


def test_layer_range_check_precedes_first_write():
    layout = PageLayout(64, 1)
    state = PagedAttention(layout, 128 ** -0.5, borrow_pairs="adaptive", check_k_by_layer=True,
                           seal_batch_pages=1)
    x = torch.zeros(128, 1, 128, dtype=torch.bfloat16)
    key = x.clone()
    key[64:] = 1e20
    key[65::2].neg_()
    pool = torch.zeros(3, layout.page_bytes, dtype=torch.uint8)
    with pytest.raises(ValueError, match="channel statistics"):
        state.forward(x, key, x, pool, PageStep(128, 0, 1, torch.tensor([1, 2])), torch.empty_like(x))
    assert pool.count_nonzero() == 0


@pytest.mark.parametrize("optimize", [0, 1])
def test_allocator_rechecks_block_id_even_under_optimization(optimize):
    path = Path(__file__).resolve().parents[1] / "scripts/check_allocator.py"
    namespace = {"__name__": "check_allocator"}
    exec(compile(path.read_bytes(), str(path), "exec", optimize=optimize), namespace)
    check = namespace["check_block_reuse"]
    first = torch.zeros(3, 1, 1, 16, dtype=torch.uint8)
    second = torch.zeros_like(first)

    def pool(next_id):
        return SimpleNamespace(
            get_new_blocks=lambda n: [SimpleNamespace(block_id=i) for i in ([1, 2] if n == 2 else [next_id])],
            free_blocks=lambda blocks: None,
        )

    assert check(pool(1), 3, first, second) == 1
    with pytest.raises(RuntimeError, match="freed physical block"):
        check(pool(2), 3, first, second)
    with pytest.raises(RuntimeError, match="neighboring cache"):
        check(pool(1), 3, first, first)
