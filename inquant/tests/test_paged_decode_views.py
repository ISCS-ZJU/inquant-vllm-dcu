"""Exercise the Python launch contract on CPU and the same views on a real device."""
from importlib.util import find_spec, module_from_spec
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from inquant.paged_kv.layout import PageLayout, pack_pages


@pytest.fixture
def launch(monkeypatch):
    # Load a private copy of the dispatcher. CPU-only installations need no Triton.
    spec = find_spec("inquant.paged_kv.kernels")
    module = module_from_spec(spec)
    language = SimpleNamespace(constexpr=int)
    triton = SimpleNamespace(language=language, jit=lambda f: f, next_power_of_2=lambda n: 1 << (n - 1).bit_length())
    helpers = SimpleNamespace(_decode_tile=None, _decode_value_tile=None, _reduce_partials=MagicMock())
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "triton", triton)
        patch.setitem(sys.modules, "triton.language", language)
        patch.setitem(sys.modules, "inquant.triton_attention", helpers)
        spec.loader.exec_module(module)
    module._paged_partials = MagicMock()
    return module


def inputs(device="cpu"):
    layout = PageLayout(64, 1)
    cache = torch.zeros((4, 2, layout.page_bytes), dtype=torch.uint8, device=device)[:, 1]
    query = torch.zeros(1, 2, 128, dtype=torch.bfloat16, device=device)
    return dict(query=query, cache=cache, blocks=torch.tensor([1, 2, 3], dtype=torch.int32, device=device),
                dense=query.new_zeros(2, 1, 68, 128), num_pages=2, tail_tokens=1, sink_tokens=4,
                layout=layout, workspace=MagicMock(), scale=128 ** -0.5)


def strided_table(device="cpu"):
    # A raw pointer advancing by one would read [1, 1] instead of [1, 2].
    return torch.tensor([0, 1, 1, 2, 1, 3], device=device, dtype=torch.int32)[1::2]


@pytest.mark.parametrize("view", ["contiguous", "interleaved", "transposed"])
def test_launch_preserves_views_and_fast_path(launch, view):
    args = inputs()
    backing = torch.full((1, 2, 256), -7, dtype=torch.bfloat16)
    if view == "contiguous":
        out = torch.empty_like(args["query"])
    elif view == "interleaved":
        out = backing[..., 1::2]
        args["blocks"] = strided_table()
    else:
        out = torch.empty(1, 128, 2, dtype=torch.bfloat16).transpose(1, 2)

    def store(scratch, dest, *rest, **kwargs):
        assert dest.is_contiguous()
        if view == "contiguous":
            assert dest is out
        dest[0, 0].fill_(1)
        dest[0, 1].fill_(2)

    launch._reduce_partials.__getitem__.return_value.side_effect = store
    assert launch.paged_decode(**args, output=out) is out
    _, cache, ids, *_ = launch._paged_partials.__getitem__.return_value.call_args.args
    assert cache is args["cache"] and cache.stride(0) == 2 * args["layout"].page_bytes
    assert ids.is_contiguous() and ids[:2].tolist() == [1, 2]
    if view == "contiguous":
        assert ids is args["blocks"]
    assert (out[0, 0] == 1).all() and (out[0, 1] == 2).all()
    assert (backing[..., ::2] == -7).all()


@pytest.mark.parametrize("bad", ["blocks", "cache", "alignment", "output", "expanded", "overlap"])
def test_bad_views_fail_before_launch(launch, bad):
    args = inputs()
    if bad == "blocks":
        args["blocks"] = args["blocks"][:1]
    elif bad == "cache":
        args["cache"] = torch.empty(4, 2 * args["layout"].page_bytes, dtype=torch.uint8)[:, ::2]
    elif bad == "alignment":
        args["cache"] = torch.empty(4, args["layout"].page_bytes + 4, dtype=torch.uint8)[:, 1:-3]
    elif bad == "output":
        args["output"] = torch.empty_like(args["query"][:, :1])
    elif bad == "expanded":
        args["output"] = torch.empty_like(args["query"][:, :1]).expand_as(args["query"])
    else:
        args["output"] = torch.empty(129, dtype=torch.bfloat16).unfold(0, 128, 1).unsqueeze(0)
    with pytest.raises(ValueError):
        launch.paged_decode(**args)
    args["workspace"].acquire.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton GPU required")
@pytest.mark.parametrize("append", [False, True])
def test_fused_decode_strided_table_and_output(append):
    from inquant.paged_kv.kernels import paged_decode
    from inquant.triton_attention import SharedDecodeWorkspace

    args = inputs("cuda")
    q = args["query"]
    k = q.new_zeros(2, 1, 64, 128)
    v = k.clone()
    v[1].fill_(1)
    args["cache"][1:3].copy_(pack_pages(k, v, args["layout"], uniform=True))
    args["workspace"] = SharedDecodeWorkspace()
    if append:
        args["dense"][:, :, 4].fill_(9)
        args["append"] = tuple(q.new_zeros(1, 1, 256)[..., ::2] for _ in range(2))
    expected = paged_decode(**args)
    torch.testing.assert_close(expected.float(), torch.full_like(expected.float(), 64 / 129),
                               atol=0.002, rtol=0)
    if append:
        args["dense"][:, :, 4].fill_(9)
    args["blocks"] = strided_table("cuda")
    backing = q.new_full((1, 2, 256), -7)
    out = backing[..., 1::2]
    assert paged_decode(**args, output=out) is out
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert (backing[..., ::2] == -7).all()
