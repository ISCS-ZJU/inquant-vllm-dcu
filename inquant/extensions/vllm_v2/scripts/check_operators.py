"""Verify K4/V2 donor selection, direct writes and fused decode on the installed GPU."""
import argparse
import json
from pathlib import Path

import torch
import triton
from triton.compiler.errors import CompilationError

from inquant.paged_kv.kernels import paged_decode
from inquant.paged_kv.layout import PageLayout, pack_pages, pack_pages_into, unpack_pages_reference
from inquant.triton_attention import SharedDecodeWorkspace
from dcu_check_result import checks_passed, record_check


ATOL = 0.018
RTOL = 0.025
ERROR_KINDS = (
    (CompilationError, "compile_failure"),
    (AssertionError, "comparison_failure"),
    (torch.cuda.OutOfMemoryError, "device_out_of_memory"),
    (ValueError, "invalid_input"),
    (RuntimeError, "runtime_failure"),
)


def record(checks, name, *, required=True, **details):
    return record_check(checks, ERROR_KINDS, check=name, required=required, **details)


def decode_oracle(query, pages, dense, layout, tail, sink, scale):
    dense = dense.cpu()
    tail_start = dense.shape[2] - layout.block_size
    dense_tail = dense[:, :, tail_start:tail_start + tail]
    if pages.shape[0]:
        logical = []
        for index, tensor in enumerate(unpack_pages_reference(pages.cpu(), layout)):
            history = tensor.transpose(0, 1).reshape(layout.heads, -1, layout.dim)
            sequence = torch.cat((dense[index, :, :sink], history[:, sink:], dense_tail[index]), dim=1)
            logical.append(sequence.float())
        keys, values = logical
    else:
        # Before the first page seals, the tail already contains the live sink tokens.
        keys, values = dense_tail.float().unbind()
    grouped_query = query.cpu().float().reshape(layout.heads, -1, layout.dim)
    scores = torch.bmm(grouped_query, keys.transpose(1, 2)) * scale
    return torch.bmm(scores.softmax(dim=-1), values).reshape(query.shape)


def compare_decode(actual, expected, row):
    actual = actual.float().cpu()
    if not torch.isfinite(actual).all():
        raise AssertionError("Fused decode returned NaN or infinity")
    delta = actual - expected
    row.update(max_abs_error=delta.abs().max().item(), rmse=delta.square().mean().sqrt().item())
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


def cancellation_case(tokens, layout, row):
    """Cross-check two independent CPU references before launching the device probe."""
    q = torch.ones((1, 7 * layout.heads, layout.dim), dtype=torch.bfloat16)
    k = torch.zeros((tokens, layout.heads, layout.dim), dtype=q.dtype)
    v = torch.zeros_like(k)
    if tokens == 17:
        k[1:, :, :8] = -1
        k[1::2, :, 8], k[2::2, :, 8] = 206 / 1024, 208 / 1024
        v[1::2, :, 0], v[2::2, :, 0] = -6, 6
    elif tokens == 2:
        k.fill_(1)
        k[1, :, 0] = 251 / 256
        v[0, :, 0], v[1, :, 0] = 32, -32
    else:
        raise ValueError("Expected a 2- or 17-token cancellation case")
    # The heads have identical inputs, so one scalar dot product suffices for each score.
    scale = 128 ** -0.5
    scores = k[:, 0].float().sum(-1) * scale
    expected = torch.zeros_like(q, dtype=torch.float32)
    expected[..., 0] = scores.softmax(0) @ v[:, 0, 0].float()
    dense = q.new_zeros((2, layout.heads, layout.block_size + 4, layout.dim))
    sink = min(4, tokens)
    for dst, source in zip(dense, (k, v)):
        dst[:, :sink].copy_(source[:sink].transpose(0, 1))
        dst[:, 4:4 + tokens].copy_(source.transpose(0, 1))
    pages = torch.empty((0, layout.page_bytes), dtype=torch.uint8)
    oracle = decode_oracle(q, pages, dense, layout, tokens, sink, scale)
    row.update(fp32=float(expected[0, 0, 0]), oracle_fp32=float(oracle[0, 0, 0]),
               oracle_max_abs_error=float((oracle - expected).abs().max()))
    torch.testing.assert_close(oracle, expected, atol=1e-5, rtol=0)
    return q, k, v, dense, sink, scale, expected


def probe_cancellation(tokens, tile, group_size, row):
    """Compare fused and native BF16 attention to FP32 before the first page seals."""
    layout = PageLayout(64, 4, value_group_size=group_size)
    q, k, v, dense, sink, scale, expected = cancellation_case(tokens, layout, row)
    q, k, v = q.cuda(), k.cuda(), v.cuda()
    native = torch.nn.functional.scaled_dot_product_attention(
        *(t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)), enable_gqa=True, scale=scale,
    )[0].transpose(0, 1).float().cpu()
    if not torch.isfinite(native).all():
        raise AssertionError("Native SDPA returned NaN or infinity")
    row.update(native=float(native[0, 0, 0]),
               native_max_abs_error=float((native - expected).abs().max()))
    pool = q.new_zeros((2, layout.page_bytes), dtype=torch.uint8)
    ids = torch.ones(1, dtype=torch.int32, device=q.device)
    actual = paged_decode(q, pool, ids, dense.cuda(), 0, tokens, sink, layout, SharedDecodeWorkspace(),
                          scale, tile=tile, input_precision="ieee")
    if torch.isfinite(actual).all():
        row.update(fused=float(actual[0, 0, 0]), vs_native_max_abs=float((actual.float().cpu() - native).abs().max()))
    compare_decode(actual, expected, row)


def probe(block, tiles, checks, *, value_group_size=64):
    layout = PageLayout(block, 4, value_group_size=value_group_size)
    rng = torch.Generator().manual_seed(83)
    keys = torch.randn(3, 4, block, 128, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    values = torch.randn(3, 4, block, 128, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    keys[0, ..., 53:69] *= 32
    keys[1].zero_()
    reference = pack_pages(keys, values, layout)

    with record(checks, "triton_donor_bytes", block=block):
        candidate = pack_pages(keys, values, layout, donor_backend="triton")
        torch.testing.assert_close(candidate, reference, atol=0, rtol=0)

    ids = torch.tensor([7, 2, 9], device="cuda", dtype=torch.int32)
    ids_long = ids.long()
    backing = torch.full((11, 2, layout.page_bytes), 0xAB, dtype=torch.uint8, device="cuda")
    pool = backing[:, 0]
    pool.index_copy_(0, ids_long, reference.flip(0))

    with record(checks, "direct_write_reuses_scattered_pages", block=block):
        # Keep the donor fixed so a compiler problem in donor selection and a
        # compiler problem in direct writes produce separate results.
        pack_pages_into(keys, values, layout, pool, ids, donor_backend="torch")
        torch.testing.assert_close(pool.index_select(0, ids_long), reference, atol=0, rtol=0)
        if not bool((backing[:, 1] == 0xAB).all() & (pool[4] == 0xAB).all()):
            raise AssertionError("Direct write changed a neighboring layer or an unassigned page")

    # Use freshly scattered reference bytes even if the direct write failed.
    pool.index_copy_(0, ids_long, reference)
    dense = torch.randn(2, 4, block + 4, 128, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    dense[0, :, :4], dense[1, :, :4] = keys[0, :, :4], values[0, :, :4]
    query = torch.randn(1, 28, 128, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    scale, sink, tail = 128 ** -0.5, 4, 13
    expected = decode_oracle(query, reference, dense, layout, tail, sink, scale)
    workspace = SharedDecodeWorkspace()
    for tile in tiles:
        with record(checks, "fused_decode", block=block, tile=tile, input_precision="ieee") as row:
            actual = paged_decode(
                query, pool, ids, dense, len(ids), tail, sink, layout, workspace, scale,
                tile=tile,
            )
            compare_decode(actual, expected, row)

    # The very first token is present in both buffers but participates only once.
    with record(checks, "fused_append_first_token", block=block) as row:
        first = torch.zeros_like(dense)
        key, value = (x[:, 0].unsqueeze(0) for x in dense)
        actual = paged_decode(query, pool, ids, first, 0, 1, 1, layout, workspace, scale,
                              append=(key, value))
        expected_first = value.repeat_interleave(query.shape[1] // layout.heads, dim=1)
        compare_decode(actual, expected_first.float().cpu(), row)
        for slot in (0, sink):
            torch.testing.assert_close(first[:, :, slot], dense[:, :, 0], atol=0, rtol=0)

    # Reserve more sink slots than are live to cover the dense tail offset.
    wider_sink = query.new_zeros((2, layout.heads, block + 8, layout.dim))
    wider_sink[:, :, :sink] = dense[:, :, :sink]
    wider_sink[:, :, 8:8 + tail] = dense[:, :, 4:4 + tail]
    with record(checks, "fused_decode_reserved_sink_slots", block=block, sink_slots=8) as row:
        actual = paged_decode(query, pool, ids, wider_sink, len(ids), tail, sink, layout, workspace, scale,
                              input_precision="ieee")
        compare_decode(actual, expected, row)

    # A 16-slot sink can mask either the first compressed tile (all live)
    # or the first dense tile (no live sink tokens). Later tiles are valid.
    wide = query.new_zeros((2, layout.heads, block + 16, layout.dim))
    wide[0, :, :16], wide[1, :, :16] = keys[0, :, :16], values[0, :, :16]
    wide[:, :, 16:16 + tail] = dense[:, :, sink:sink + tail]
    for live in (0, 16):
        with record(checks, "fused_decode_masked_tile", block=block, sink_tokens=live, tile=16) as row:
            expected = decode_oracle(query, reference, wide, layout, tail, live, scale)
            actual = paged_decode(query, pool, ids, wide, len(ids), tail, live, layout, workspace,
                                  scale, tile=16)
            compare_decode(actual, expected, row)


def probe_long_decode(tiles, checks, *, value_group_size=64):
    layout = PageLayout(64, 4, value_group_size=value_group_size)
    rng = torch.Generator().manual_seed(147)
    sealed_pages = 511
    shape = (sealed_pages, layout.heads, layout.block_size, layout.dim)
    keys = torch.randn(shape, generator=rng, dtype=torch.bfloat16)
    values = torch.randn(shape, generator=rng, dtype=torch.bfloat16)
    query = torch.randn(1, 28, layout.dim, generator=rng, dtype=torch.bfloat16)
    # Give one query per KV head strong matches throughout the history. This
    # makes missing or duplicated pages visible in the attention output.
    anchors = query.reshape(layout.heads, -1, layout.dim)[:, 0] * 0.9
    keys[[0, 127, 255, 383, 509, 510], :, 31] = anchors
    keys[0, :, 0] = anchors
    keys, values, query = keys.cuda(), values.cuda(), query.cuda()
    packed = pack_pages(keys, values, layout)
    ids = (torch.randperm(2 * sealed_pages, generator=rng)[:sealed_pages] + 1).to(
        device="cuda", dtype=torch.int32,
    )
    backing = torch.full((2 * sealed_pages + 1, 2, layout.page_bytes), 0xAB,
                         dtype=torch.uint8, device="cuda")
    pool = backing[:, 0]
    pool.index_copy_(0, ids.long(), packed)

    sink = 4
    dense = query.new_zeros((2, layout.heads, layout.block_size + sink, layout.dim))
    dense[0, :, :sink], dense[1, :, :sink] = keys[0, :, :sink], values[0, :, :sink]
    dense[0, :, sink:], dense[1, :, sink:] = keys[-1], values[-1]
    new_token = torch.randn(2, layout.heads, layout.dim, generator=rng, dtype=torch.bfloat16).cuda()
    scale = layout.dim ** -0.5
    workspace = SharedDecodeWorkspace()
    for num_pages, tail in ((sealed_pages - 1, layout.block_size), (sealed_pages, 1)):
        if tail == 1:
            dense[:, :, sink] = new_token
        expected = decode_oracle(query, packed[:num_pages], dense, layout, tail, sink, scale)
        for tile in tiles:
            with record(checks, "fused_decode_long", block=layout.block_size, tile=tile,
                        sealed_pages=num_pages, tail_tokens=tail, partitions=num_pages + 1,
                        context_tokens=num_pages * layout.block_size + tail, input_precision="ieee") as row:
                actual = paged_decode(
                    query, pool, ids, dense, num_pages, tail, sink, layout, workspace, scale,
                    input_precision="ieee", tile=tile,
                )
                compare_decode(actual, expected, row)

            # Exercise fused append immediately before and after a page boundary.
            with record(checks, "fused_append_long", block=layout.block_size, tile=tile,
                        sealed_pages=num_pages, tail_tokens=tail) as row:
                slot = sink + tail - 1
                candidate = dense.clone()
                candidate[:, :, slot].zero_()
                append = tuple(x[:, slot].unsqueeze(0) for x in dense)
                actual = paged_decode(query, pool, ids, candidate, num_pages, tail, sink,
                                      layout, workspace, scale, tile=tile, append=append)
                compare_decode(actual, expected, row)
                torch.testing.assert_close(candidate, dense, atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-sizes", type=int, choices=[64, 128, 256], nargs="+", default=[64, 128, 256])
    parser.add_argument("--tiles", type=int, choices=[16, 32, 64], nargs="+", default=[16, 32, 64])
    parser.add_argument("--value-group-size", type=int, choices=(32, 64), default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-cancellation", action="store_true",
                        help="Also gate two uncompressed cancellation cases against FP32 at block size 64")
    args = parser.parse_args()

    checks = []
    runtime = {"torch": torch.__version__, "cuda": torch.version.cuda,
               "hip": torch.version.hip, "triton": triton.__version__}
    with record(checks, "gpu_runtime"):
        props = torch.cuda.get_device_properties(0)
        runtime.update(device=props.name, total_memory_bytes=props.total_memory,
                       gcn_arch=getattr(props, "gcnArchName", None))
    if checks_passed(checks):
        for block in args.block_sizes:
            with record(checks, "torch_reference", block=block):
                probe(block, args.tiles, checks, value_group_size=args.value_group_size)
        if 64 in args.block_sizes:
            with record(checks, "torch_reference_long", block=64):
                probe_long_decode(args.tiles, checks, value_group_size=args.value_group_size)
        if args.check_cancellation:
            for tokens in (2, 17):
                for tile in args.tiles:
                    with record(checks, "bf16_cancellation", block=64, tokens=tokens, tile=tile) as row:
                        probe_cancellation(tokens, tile, args.value_group_size, row)
    passed = checks_passed(checks)
    result = {"runtime": runtime, "atol": ATOL, "rtol": RTOL, "value_group_size": args.value_group_size,
              "passed": passed, "checks": checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in checks:
        print(json.dumps(row))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
