import pytest
import torch

from inquant.codec import CodecConfig, quantize, quantize_borrow_candidates


def test_finite_bf16_overflow_cannot_make_a_source_its_own_donor():
    keys = torch.full((1, 1, 64, 128), 1e20, dtype=torch.bfloat16)
    keys[:, :, 1::2].neg_()
    assert torch.isfinite(keys).all()
    config = CodecConfig(donor_policy="min_error")
    with pytest.raises(ValueError, match="channel statistics"):
        quantize(keys, config)
    with pytest.raises(ValueError, match="channel statistics"):
        quantize_borrow_candidates(keys)

    # Equal errors must still yield 16 different, nonsalient donors.
    packed = quantize(keys.sign(), config)
    ids = torch.cat((packed.salient_channels, packed.donor_channels), dim=-1)
    assert ids.unique().numel() == 32
