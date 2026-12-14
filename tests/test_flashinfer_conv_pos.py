"""Check the tiled positional convolution against the model's causal Conv1d."""

import pytest
import torch

fdit = pytest.importorskip("faster_cosyvoice.token2wav.flashinfer_dit")


@pytest.mark.parametrize("tile_frames", [1, 7, 32, 64])
@torch.inference_mode()
def test_tiled_conv_pos_matches_causal_convolution(monkeypatch, tile_frames):
    model = fdit.FlashInferDiT(dim=64, depth=1, heads=1, dim_head=64, device="cpu").eval()
    model.finalize_weights()
    hidden = torch.randn(4, 32, 64)
    expected = model.input_embed.conv_pos_embed(hidden)
    limit = tile_frames * 4 * 64 * 31 * hidden.element_size()
    monkeypatch.setattr(fdit, "_IM2COL_TILE_BYTES", limit)
    original_bmm = torch.bmm
    sizes = []

    def record_bmm(windows, weight):
        sizes.append(windows.numel() * windows.element_size())
        return original_bmm(windows, weight)

    monkeypatch.setattr(torch, "bmm", record_bmm)
    actual = model._conv_pos_forward(hidden)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    assert max(sizes) <= limit
    assert len(sizes) == 2 * ((32 + tile_frames - 1) // tile_frames)
