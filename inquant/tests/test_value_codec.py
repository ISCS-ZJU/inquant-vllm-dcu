import pytest
import torch

from inquant.value_codec import quantize_values


@pytest.mark.parametrize("bits", [2, 4])
def test_known_affine_codes_physical_packing_and_zero_range(bits):
    codes = torch.arange(1 << bits).repeat(128 // (1 << bits))
    x = (codes.float() * 2 - 3).view(1, 1, 1, 128).expand(2, 3, 7, 128).clone()
    q = quantize_values(x, bits, 64)
    wanted_byte = sum(i << (bits * i) for i in range(8 // bits))
    assert q.payload[0, 0, 0, 0].item() == wanted_byte
    assert q.payload.dtype == torch.uint8
    assert q.payload_nbytes == x.numel() * bits // 8
    assert q.metadata_nbytes == x.numel() // 64 * 4
    torch.testing.assert_close(q.dequantize(), x, rtol=0, atol=0)
    for constant in (0., 3., -7.):
        y = torch.full((1, 2, 17, 128), constant, dtype=torch.bfloat16)
        torch.testing.assert_close(quantize_values(y, bits).dequantize(), y, rtol=0, atol=0)


def test_value_codec_rejects_unrepresentable_parameters():
    for value in (float('nan'), float('inf'), 1e6):
        with pytest.raises(ValueError, match="finite"):
            quantize_values(torch.full((1, 1, 2, 128), value))
    with pytest.raises(ValueError):
        quantize_values(torch.zeros(1, 1, 2, 48))


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

@cuda
def test_workspace_reuses_allocation_and_rejects_other_stream():
    pytest.importorskip("triton")
    from inquant.triton_attention import SharedDecodeWorkspace

    pool = SharedDecodeWorkspace()
    device = torch.device("cuda")
    first = pool.acquire((28, 4, 130), device)
    smaller = pool.acquire((28, 2, 130), device)
    assert smaller.data_ptr() == first.data_ptr()
    assert pool.nbytes == first.numel() * first.element_size()
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(RuntimeError, match="one CUDA stream"):
            pool.acquire((28, 2, 130), device)
