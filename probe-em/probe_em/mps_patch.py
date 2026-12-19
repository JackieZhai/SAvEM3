"""Optional MPS compatibility patch for SAM 2.

The upstream SAM 2 rotary-position function uses ``Tensor.repeat`` on complex
tensors, which is not implemented for MPS. This module replaces the rotary
function with an equivalent real-arithmetic implementation when running on MPS.
"""

import torch


def _apply_rotary_enc_real(xq, xk, freqs_cis, repeat_freqs_k=False):
    """Real-valued equivalent of sam2.modeling.position_encoding.apply_rotary_enc."""
    tokens, pairs = freqs_cis.shape
    cos, sin = freqs_cis.real, freqs_cis.imag

    def rotate(x, repeat=False):
        if not x.shape[-2]:
            return x
        # Broadcast one frequency grid over all memory sections. Compute the
        # rotations in float32, then restore the projection dtype for attention.
        blocks = x.shape[-2] // tokens if repeat else 1
        parts = x.float().reshape(*x.shape[:-2], blocks, tokens, pairs, 2)
        real, imag = parts.unbind(-1)
        result = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
        return result.reshape(x.shape).to(x.dtype)

    return rotate(xq), rotate(xk, repeat_freqs_k)


def patch_sam2_for_mps():
    """Replace SAM 2's rotary function with the MPS-compatible implementation."""
    try:
        import sam2.modeling.sam.transformer as transformer
        transformer.apply_rotary_enc = _apply_rotary_enc_real
        return True
    except Exception:
        return False
