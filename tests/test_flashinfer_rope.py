"""RoPE and packed indexing boundaries without running GPU attention."""

import pytest
import torch

fdit = pytest.importorskip("faster_cosyvoice.token2wav.flashinfer_dit")


@pytest.fixture(scope="module")
def dit():
    model = fdit.FlashInferDiT(dim=64, depth=1, heads=1, dim_head=64, device="cpu")
    with torch.no_grad():
        model.finalize_weights()
    return model


def test_rope_covers_prompt_and_generated_audio(dit):
    # A 30 s reference plus 2048 generated speech tokens at two frames per token.
    length = (750 + 2048) * 2
    freqs, _ = dit.rotary_embed.forward_from_seq_len(length)
    theta = freqs.reshape(length, 64)[:, ::2]
    torch.testing.assert_close(dit._rope_cos32[:length], theta.cos())
    torch.testing.assert_close(dit._rope_sin32[:length], theta.sin())
    assert dit._rope_cis.shape[0] == fdit._ROPE_MAX_LEN
    assert dit._rope_cos32.shape[0] == dit._rope_sin32.shape[0] == fdit._ROPE_MAX_LEN
    fdit._check_rope_length(fdit._ROPE_MAX_LEN)


def test_packed_positions_use_exact_lengths(dit):
    mask = torch.ones(2, 1, 4102, dtype=torch.float16)
    mask[0, :, 4098:] = 0
    layout = dit._get_packed_layout(mask, 4102, mask.device)
    assert layout.document_lengths == (4098, 4102)
    assert layout.positions[4097:4099].tolist() == [4097, 0]
    assert layout.positions[-1].item() == 4101
    assert layout.gather_indices[-1].item() == 2 * 4102 - 1
    with pytest.raises(ValueError, match="padded Flow input"):
        dit._get_packed_layout(mask, 4101, mask.device)


@pytest.mark.parametrize("streaming", [False, True])
def test_overlong_input_fails_before_dispatch(dit, streaming):
    x = torch.empty(2, 80, fdit._ROPE_MAX_LEN + 1, device="meta")
    with pytest.raises(ValueError, match="RoPE limit"):
        dit(x, x[:, :1], x, x[:, 0, 0], x[:, :, 0], x, streaming=streaming)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stream_graph_buckets": [512, fdit._ROPE_MAX_LEN + 1]},
        {"enable_cuda_graph": True, "cuda_graph_buckets": [8, 330]},
    ],
)
def test_rejects_oversized_graph_padding(kwargs):
    with pytest.raises(ValueError, match="RoPE limit"):
        fdit.FlashInferDiT(dim=64, depth=1, heads=1, device="cpu", **kwargs)
