from typing import Tuple
import torch

def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """
    Helper function to reshape frequency tensor to have the same shape as the target tensor 'x'
    for the purpose of broadcasting the frequency tensor during element-wise operations.

    Args:
        freqs_cis (torch.Tensor): Frequency tensor to be reshaped.
        x (torch.Tensor): Target tensor for broadcasting compatibility.

    Returns:
        torch.Tensor: Reshaped frequency tensor.

    Raises:
        AssertionError: If the frequency tensor doesn't match the expected shape.
        AssertionError: If the target tensor 'x' doesn't have the expected number of dimensions.
    """
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(shape)

def apply_rotary_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to input tensors using the given frequency tensor.

    This function applies rotary embeddings to the given query and key tensors. The rotation to each token
    embedding is a function of that token's position in the sequence, head_dim, and theta.
    The input tensors are reshaped as complex numbers to simplify your implementation.

    Args:
        query (torch.Tensor): Query tensor to apply rotary embeddings.
                              Shape: (batch_size, seqlen, n_local_heads, head_dim)
        key (torch.Tensor): Key tensor to apply rotary embeddings.
                              Shape: (batch_size, seqlen, n_local_kv_heads, head_dim)
        head_dim (int): Dimension of each attention head.
        max_seq_len (int): Maximum sequence length supported by model.
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Tuple of modified query tensor and key tensor with rotary embeddings.
    """

    _, seqlen, _, _ = query.shape
    device = query.device
    dtype = query.dtype

    # head_dim must be even for pairing (even, odd)
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"

    # Compute inverse frequency for half the head dim (pairs)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))

    # positions: [0, 1, 2, ..., seqlen-1]
    positions = torch.arange(seqlen, device=device).float()

    # freqs: (seqlen, head_dim/2)
    freqs = torch.outer(positions, inv_freq)  # shape (seqlen, head_dim//2)

    # compute cos and sin: both shape (seqlen, head_dim/2)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)

    # Convert query/key into pairs (real, imag) representation:
    # reshape last dim head_dim -> (..., head_dim/2, 2) and unbind last dim
    query_real, query_imag = query.float().reshape(query.shape[:-1] + (-1, 2)).unbind(-1)
    key_real, key_imag = key.float().reshape(key.shape[:-1] + (-1, 2)).unbind(-1)

    # Broadcast cos/sin to match query_real/key_real shapes using helper
    cos_b_q = reshape_for_broadcast(cos, query_real)  # shape (1, seqlen, 1, head_dim//2)
    sin_b_q = reshape_for_broadcast(sin, query_real)
    cos_b_k = reshape_for_broadcast(cos, key_real)
    sin_b_k = reshape_for_broadcast(sin, key_real)

    # Apply rotation:
    # [x_even, x_odd] -> [x_even * cos - x_odd * sin, x_even * sin + x_odd * cos]
    q_out_real = query_real * cos_b_q - query_imag * sin_b_q
    q_out_imag = query_real * sin_b_q + query_imag * cos_b_q
    k_out_real = key_real * cos_b_k - key_imag * sin_b_k
    k_out_imag = key_real * sin_b_k + key_imag * cos_b_k

    # Recombine real and imag into original last-dimension layout
    # stack last dim and reshape back to original shape
    query_out = torch.stack((q_out_real, q_out_imag), dim=-1).reshape(query.shape).type_as(query)
    key_out = torch.stack((k_out_real, k_out_imag), dim=-1).reshape(key.shape).type_as(key)

    return query_out, key_out