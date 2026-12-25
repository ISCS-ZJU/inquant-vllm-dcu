"""Run on a device, or with TRITON_INTERPRET=1 on a CPU-only host."""

import os

import pytest
import torch


@pytest.mark.parametrize("parts", [1, 3, 511])
def test_empty_and_nonempty_partitions(parts):
    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("Requires a device or the Triton CPU interpreter")

    import triton
    from inquant.triton_attention import _reduce_partials

    # Head 0 is empty. Head 1 has one live partition. Head 2 has no missing
    # partitions. Empty slots can have NaN accumulators even with m = -inf.
    partial = torch.full((3, parts, 130), float("nan"), device=device)
    partial[:, :, 128] = -float("inf")
    partial[1, 0, :128] = torch.arange(128, device=device)
    partial[1, 0, 128:] = torch.tensor([-1000.0, 2.0], device=device)
    partial[2, :, :128] = torch.arange(parts, device=device)[:, None]
    partial[2, :, 128] = torch.linspace(998, 1000, parts, device=device)
    partial[2, :, 129] = 1.0

    result = torch.empty((3, 128), dtype=torch.float32, device=device)
    _reduce_partials[(3, 4)](partial, result, parts, 128, triton.next_power_of_2(parts), 32)

    torch.testing.assert_close(result[0], torch.zeros_like(result[0]))
    torch.testing.assert_close(result[1], partial[1, 0, :128] / 2)
    weights = partial[2, :, 128].softmax(dim=0)
    expected = (partial[2, :, :128] * weights[:, None]).sum(dim=0)
    torch.testing.assert_close(result[2], expected, rtol=1e-5, atol=1e-5)
