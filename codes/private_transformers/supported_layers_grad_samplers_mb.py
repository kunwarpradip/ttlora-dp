# Copyright (c) Xuechen Li. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,  software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,  either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This module is a collection of grad samplers - methods to calculate per sample gradients
for a layer given two tensors: 1) inputs, and 2) grad_outputs.

Supports ghost clipping introduced in
Li, X., Tramèr, F., Liang, P., & Hashimoto, T. (2021).
Large Language Models Can Be Strong Differentially Private Learners. arXiv pre#print arXiv:2110.05679.

A large portion of this code is adapted from Opacus (https://github.com/pytorch/opacus).

There's some memory and compute inefficiency. For a layer that requires grad, a parameter of it which doesn't require
grad still gets grads computed, but not stored. This is an unfortunate trade-off made to let code more readable.
"""

from typing import Tuple
import sys
import os
import numpy as np
import torch
import transformers.pytorch_utils
from opt_einsum import contract
from torch import nn
from torch.functional import F
from transformers.models.opt.modeling_opt import OPTLearnedPositionalEmbedding
from transformers.models.t5.modeling_t5 import T5LayerNorm

from . import autograd_grad_sample_mb as autograd_grad_sample
from .settings import BackwardHookMode
# sys.path.append(os.path.abspath('/usr/projects/unsupgan/private-transformers/examples'))
from ..utils import TTLoRALinearWrapper_Contraction, tensorized_multiplication

def sum_over_all_but_batch_and_last_n(tensor: torch.Tensor, n_dims: int) -> torch.Tensor:
    if tensor.dim() == n_dims + 1:
        return tensor
    else:
        dims = list(range(1, tensor.dim() - n_dims))
        return tensor.sum(dim=dims)


def _light_linear_weight_norm_sample(A, B) -> torch.Tensor:
    #print("\n I am in _light_linear_weight_norm_sample")
    """Compute gradient sample norm for the weight matrix in a linear layer."""
    if A.dim() == 2 and B.dim() == 2:
        #print("\n If A.dim and B.dim = 2, I call _light_linear_weight_norm_sample_non_sequential")
        return _light_linear_weight_norm_sample_non_sequential(A, B)
    elif A.dim() == 3 and B.dim() == 3:
        #print("\n If A.dim and B.dim = 3, I call _light_linear_weight_norm_sample_sequential")
        return _light_linear_weight_norm_sample_sequential(A, B)
    else:
        raise ValueError(f"Unexpected input shape: {A.size()}, grad_output shape: {B.size()}")


def _light_linear_weight_norm_sample_sequential(A, B):
    """Lightweight norm computation in ghost clipping.

    Linear algebra identity trick -- Eq. 3 in the paper.
    """
    #print("\n I am in _light_linear_weight_norm_sample_sequential")
    # TODO: This saves compute based on online dimension estimates. Downside is that it makes JIT impossible.
    #  Think harder about better solutions.
    
    #print(f"\n A.size()={A.size()}, B.size()={B.size()}")
    (b, t, p), (_, _, d) = A.size(), B.size()
    #print("\n (b, t, p), (_, _, d) = A.size(), B.size() \n Test: if 2 * t ** 2 < p * d")
    if 2 * t ** 2 < p * d:
        test = torch.sqrt((torch.bmm(A, A.transpose(-1, -2)) * torch.bmm(B, B.transpose(-1, -2))).sum(dim=(1, 2)))
        #print(f"\n True: I return norm as dimension {test.shape}")
        return torch.sqrt((torch.bmm(A, A.transpose(-1, -2)) * torch.bmm(B, B.transpose(-1, -2))).sum(dim=(1, 2)))
    else:
        test = torch.bmm(B.permute(0, 2, 1), A).flatten(start_dim=1).norm(2, dim=-1)
        #print(f"\n False: I return norm as dimension {test.shape}")
        return torch.bmm(B.permute(0, 2, 1), A).flatten(start_dim=1).norm(2, dim=-1)


def _light_linear_weight_norm_sample_non_sequential(A, B):
    """The Goodfellow trick, i.e., Frobenius norm equal to product of 2-norms."""
    #print("\n I am in _light_linear_weight_norm_sample_non_sequential")
    #print(f"A.size()={A.size()}, B.size()={B.size()}")
    test = A.norm(2, dim=1) * B.norm(2, dim=1)
    #print(f"\n I return norm as {test.shape}")
    return A.norm(2, dim=1) * B.norm(2, dim=1)

def _light_linear_bias_norm_sample(B):
    if B.dim() == 2:
        return B.norm(2, dim=1)
    elif B.dim() == 3:
        return B.sum(dim=1).norm(2, dim=1)
    else:
        raise ValueError(f"Unexpected grad_output shape: {B.size()}")

def _create_or_extend_grad_sample(param: torch.Tensor, grad_sample: torch.Tensor) -> None:
    #print("\n I am in _create_or_extend_grad_sample function")
    """Creates a ``grad_sample`` attribute in the given parameter or accumulate the existing tensor."""
    if hasattr(param, "requires_grad") and not param.requires_grad:
        return

    assert grad_sample.shape[1:] == param.shape, (
        f"Internal error: grad_sample.size()={grad_sample.size()}, param.size()={param.size()}"
    )
    # Warning: When a parameter with `grad_sample` is reused, the per-sample gradients are accumulated.
    if hasattr(param, "grad_sample"):
        #print("\n I did param.grad_sample += grad_sample.detach()")
        param.grad_sample += grad_sample.detach()
    else:
        #print("\n I did param.grad_sample = grad_sample.detach()")
        param.grad_sample = grad_sample.detach()

def _create_or_extend_norm_sample(param: torch.Tensor, norm_sample: torch.Tensor) -> None:
    #print("\n I am in _create_or_extend_norm_sample function")
    """Creates a ``norm_sample`` attribute in the given parameter."""
    if not hasattr(param, "requires_grad") or not param.requires_grad:
        return
    #print("\n I asserd the hooks_mode = ghost_norm")
    assert autograd_grad_sample.get_hooks_mode() == BackwardHookMode.ghost_norm, (
        f"Internal error: Trying to extend `norm_sample` when "
        f"`_hooks_mode='{autograd_grad_sample.get_hooks_mode()}'`."
    )
    if hasattr(param, 'norm_sample'):
        raise ValueError(
            "Ghost clipping does not support parameter sharing. "
            "Parameter sharing may be due to default parameter sharing between lm_head and embedding."
            "Please use a model without parameter sharing for ghost clipping."
        )
    #print("\n I attach param.norm = norm_sample")
    param.norm_sample = norm_sample

def _compute_linear_grad_sample(layer: nn.Linear, A: Tuple[torch.Tensor], B: Tuple[torch.Tensor]) -> None:
    """Computes per sample gradients for `nn.Linear` layer.

    This function is written in an unusually bespoke way to avoid using `torch.einsum`.
    """
    #print("\n I am in _compute_linear_grad_sample function")
    (A,), (B,) = A, B  # Unpack singleton tuples.
    
    # #print(A.shape, B.shape)
    if autograd_grad_sample.get_hooks_mode() == BackwardHookMode.ghost_norm:
        #print("\n Hooks mode = ghost_norm, I call _light_linear_weight_norm_sample and get the norm")
        #print("\n Hooks mode = ghost_norm, I call _create_or_extend_norm_sample with layer.weight and norm")

        _create_or_extend_norm_sample(layer.weight, _light_linear_weight_norm_sample(A, B))
        # #print("\n\nFirst backward Pass\n\n")
        # #print(layer,layer.weight.norm_sample)

        if layer.bias is not None:
            #print("\n Hooks mode = ghost_norm, For Bias: I call _light_linear_bias_norm_sample and get the norm")
            #print("\n Hooks mode = ghost_norm, For Bias: Hooks mode = ghost norm, I call _create_or_extend_norm_sample")
            _create_or_extend_norm_sample(layer.bias, _light_linear_bias_norm_sample(B))
    else:
        #print("\n Hooks mode != ghost_norm, I calculate grad_weight manually")
        # Grad computation method for default i.e. Fast gradient method from Opacus
        if B.dim() == 3 and A.dim() == 3:
            grad_weight = torch.bmm(B.permute(0, 2, 1), A)
            grad_bias = B.sum(dim=1)
        elif B.dim() == 2 and A.dim() == 2:
            grad_weight = B[:, :, None] * A[:, None, :]
            grad_bias = B
        else:
            raise ValueError(
                f"Expected both grad_output and input to have dimension 2 or 3, "
                f"but found len(grad_output.dim())={len(B.dim())}, len(input.dim())={len(A.dim())}"
            )
        #print("\n Hooks mode not= ghost_norm, I call _create_or_extend_grad_sample with layer.weight and grad_weight")
        _create_or_extend_grad_sample(layer.weight, grad_weight)
        # #print("\n\nSecond backward Pass\n\n")
        # #print(layer, layer.weight.grad_sample)

        if layer.bias is not None:
            #print("\n Hooks mode not= ghost_norm, For Bias: Hooks mode = host norm, I call _create_or_extend_norm_sample")
            _create_or_extend_grad_sample(layer.bias, grad_bias)

def _compute_layer_norm_grad_sample(layer: nn.LayerNorm, A: Tuple[torch.Tensor], B: Tuple[torch.Tensor]) -> None:
    """Computes per sample gradients for `nn.LayerNorm` layer."""
    #print("\n I am in compute_layer_norm_grad_sample")
    (A,), (B,) = A, B  # Unpack singleton tuples.
    
    is_backward_ghost_norm = autograd_grad_sample.get_hooks_mode() == BackwardHookMode.ghost_norm
    #print("\n Is hooks mode = ghost_norm?", is_backward_ghost_norm)
    
    grad_sample = sum_over_all_but_batch_and_last_n(
        F.layer_norm(A, layer.normalized_shape, eps=layer.eps) * B,
        layer.weight.dim(),
    )
    if is_backward_ghost_norm:
        norm_sample = grad_sample.flatten(start_dim=1).norm(2, dim=1)
        _create_or_extend_norm_sample(layer.weight, norm_sample)
    else:
        _create_or_extend_grad_sample(layer.weight, grad_sample)

    grad_sample = sum_over_all_but_batch_and_last_n(B, layer.bias.dim())
    if is_backward_ghost_norm:
        norm_sample = grad_sample.flatten(start_dim=1).norm(2, dim=1)
        _create_or_extend_norm_sample(layer.bias, norm_sample)
    else:
        _create_or_extend_grad_sample(layer.bias, grad_sample)


def _compute_embedding_grad_sample(layer: nn.Embedding, A: Tuple[torch.Tensor], B: Tuple[torch.Tensor]) -> None:
    """Computes per sample gradients for `nn.Embedding` layer."""
    # `nn.Embedding` has single input and output. Unpack singleton tuples.
    (A,), (B,) = A, B

    if autograd_grad_sample.get_hooks_mode() == BackwardHookMode.ghost_norm:
        not_AAt: torch.Tensor = ~A[:, :, None].eq(A[:, None, :])
        # Clear the contribution to the norm of the gradient for the padding token.
        #   In vanilla backpropagation, this particular embedding doesn't contribute to the gradient anyway.
        #   For more see 1.10.0 doc: https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
        #       'the embedding vector at padding_idx is not updated during training, i.e. it remains as a fixed “pad”.'
        padding_idx = layer.padding_idx
        if padding_idx is not None:
            # The right way to think about the next line of code is that A_i[t, padding_idx] = 0 for all t in [T].
            #   So the entry gets cleared whenever one of A, A^t takes the padding idx.
            not_AAt.bitwise_or_((A[:, :, None] == padding_idx) | (A[:, None, :] == padding_idx))
        norm_sample = torch.sqrt((torch.bmm(B, B.transpose(-1, -2)).masked_fill(not_AAt, 0)).sum(dim=(1, 2)))
        _create_or_extend_norm_sample(layer.weight, norm_sample)
    else:
        A_dense = F.one_hot(A, num_classes=layer.weight.shape[0]).to(B)  # (batch_size, seq_len, vocab_dim,)
        grad_sample = torch.bmm(A_dense.permute(0, 2, 1), B)
        # `torch.nn.Embedding` layers don't accumulate gradient on the padding_idx position.
        #   We do the same for `grad_sample`.
        if layer.padding_idx is not None:
            # `grad_sample` has size (batch_size, num_vocab, embedding_dim).
            grad_sample[:, layer.padding_idx, :] = 0.
        _create_or_extend_grad_sample(layer.weight, grad_sample)


def _custom_compute_conv1d_grad_sample(layer: nn.Linear, A: Tuple[torch.Tensor], B: Tuple[torch.Tensor]):
    """Computes per sample gradients for `transformers.modeling_utils.Conv1D` layer."""
    # `transformers.modeling_utils.Conv1D` has single input and output. Unpack singleton tuples.
    # https://github.com/huggingface/transformers/blob/ccc089780415445768bcfd3ac4418cec20353484/src/transformers/pytorch_utils.py#L107
    (A,), (B,) = A, B

    if autograd_grad_sample.get_hooks_mode() == BackwardHookMode.ghost_norm:
        _create_or_extend_norm_sample(layer.weight, _light_linear_weight_norm_sample(A, B))

        if layer.bias is not None:
            _create_or_extend_norm_sample(layer.bias, B.sum(dim=1).norm(2, dim=1))
    else:
        _create_or_extend_grad_sample(layer.weight, torch.bmm(A.permute(0, 2, 1), B))

        if layer.bias is not None:
            _create_or_extend_grad_sample(layer.bias, B.sum(dim=1))


def _compute_t5_layer_norm_grad_sample(layer: T5LayerNorm, A: Tuple[torch.Tensor], B: Tuple[torch.Tensor]):
    # `transformers.models.t5.modeling_t5.T5LayerNorm` has single input and output. Unpack singleton tuples.
    # https://github.com/huggingface/transformers/blob/ccc089780415445768bcfd3ac4418cec20353484/src/transformers/models/t5/modeling_t5.py#L248
    (A,), (B,) = A, B

    assert A.dim() == 3 and B.dim() == 3, (
        "Internal error: T5LayerNorm receiving 2-D tensors, but expected 3-D tensors (sequential inputs)."
    )

    is_backward_ghost_norm = autograd_grad_sample.get_hooks_mode() == BackwardHookMode.ghost_norm

    grad_sample = (A * torch.rsqrt(A.pow(2).mean(-1, keepdim=True) + layer.variance_epsilon) * B).sum(dim=1)
    if is_backward_ghost_norm:
        norm_sample = grad_sample.norm(2, dim=1)
        _create_or_extend_norm_sample(layer.weight, norm_sample)
    else:
        _create_or_extend_grad_sample(layer.weight, grad_sample)


def _compute_opt_learned_positional_embedding_grad_sample(
    layer: OPTLearnedPositionalEmbedding, A: Tuple[torch.Tensor, int], B: Tuple[torch.Tensor]):
    # `transformers.models.opt.modeling_opt.OPTLearnedPositionalEmbedding` has two inputs and one output.
    # https://github.com/huggingface/transformers/blob/d0acc9537829e7d067edbb791473bbceb2ecf056/src/transformers/models/opt/modeling_opt.py#L99
    (A, past_key_values_length), (B,) = A, B  # Unpack tuples.

    attention_mask = A.long()

    # create positions depending on attention_mask
    positions = (torch.cumsum(attention_mask, dim=1).type_as(attention_mask) * attention_mask).long() - 1

    # cut positions if `past_key_values_length` is > 0
    positions = positions[:, past_key_values_length:] + layer.offset

    _compute_embedding_grad_sample(layer, (positions,), (B,))


def unfold2d(
    input,
    *,
    kernel_size: Tuple[int, int],
    padding: Tuple[int, int],
    stride: Tuple[int, int],
    dilation: Tuple[int, int],):
    """
    See :meth:`~torch.nn.functional.unfold`
    """
    *shape, H, W = input.shape
    H_effective = (H + 2 * padding[0] - (kernel_size[0] + (kernel_size[0] - 1) * (dilation[0] - 1))) // stride[0] + 1
    W_effective = (W + 2 * padding[1] - (kernel_size[1] + (kernel_size[1] - 1) * (dilation[1] - 1))) // stride[1] + 1
    # F.pad's first argument is the padding of the *last* dimension
    input = F.pad(input, (padding[1], padding[1], padding[0], padding[0]))
    *shape_pad, H_pad, W_pad = input.shape
    strides = list(input.stride())
    strides = strides[:-2] + [
        W_pad * dilation[0],
        dilation[1],
        W_pad * stride[0],
        stride[1],
    ]
    out = input.as_strided(
        shape + [kernel_size[0], kernel_size[1], H_effective, W_effective], strides
    )

    return out.reshape(input.size(0), -1, H_effective * W_effective)


def _compute_conv2d_grad_sample(layer: nn.Conv2d, activations: Tuple[torch.Tensor], backprops: Tuple[torch.Tensor]):
    # `nn.Conv2d` has one input and one output. Unpack tuples.
    (activations,), (backprops,) = activations, backprops

    n = activations.shape[0]
    activations = unfold2d(
        activations, kernel_size=layer.kernel_size, padding=layer.padding, stride=layer.stride, dilation=layer.dilation
    )  # shape (n, o, q)
    backprops = backprops.reshape(n, -1, activations.shape[-1])  # shape (n, p, q)

    if autograd_grad_sample.get_hooks_mode() == BackwardHookMode.ghost_norm:
        activations = activations.permute(0, 2, 1)
        backprops = backprops.permute(0, 2, 1)
        _create_or_extend_norm_sample(layer.weight, _light_linear_weight_norm_sample(activations, backprops))
        if layer.bias is not None:
            _create_or_extend_norm_sample(layer.bias, _light_linear_bias_norm_sample(backprops))
    else:
        # n=batch_sz; o=num_out_channels; p=(num_in_channels/groups)*kernel_sz
        grad_sample = contract("noq,npq->nop", backprops, activations)
        # rearrange the above tensor and extract diagonals.
        grad_sample = grad_sample.view(
            n,
            layer.groups,
            -1,
            layer.groups,
            int(layer.in_channels / layer.groups),
            np.prod(layer.kernel_size),
        )
        grad_sample = contract("ngrg...->ngr...", grad_sample).contiguous()
        grad_weight = grad_sample.view([n] + list(layer.weight.shape))
        _create_or_extend_grad_sample(layer.weight, grad_weight)

        if layer.bias is not None:
            grad_bias = torch.sum(backprops, dim=2)
            _create_or_extend_grad_sample(layer.bias, grad_bias)

def _prod(xs):
    return int(np.prod(xs)) if len(xs) > 0 else 1

# supported_layers_grad_samplers_mb.py (or equivalent)
import numpy as np

def _numel_except_first(t):
    return int(t.numel() // t.shape[0])

def _compute_ttcores_norm_grad_sample(layer: TTLoRALinearWrapper_Contraction, activations: tuple, backprops: tuple):
    
    #print("\n I am in _compute_ttcores_norm_grad_sample function")
    is_ghost = (autograd_grad_sample.get_hooks_mode() == BackwardHookMode.ghost_norm)

    # Unpack saved activations
    x_flat = activations[0]  # (B, S, in_features) flattened along features
    B = x_flat.size(0)
    S = x_flat.size(1) if x_flat.dim() == 3 else 1

    # Upstream gradient of the wrapper output (B, S, out_features)
    dY = backprops[0]

    # 1) Handle base Linear (if trainable)
    if any(p.requires_grad for p in layer.base_module.parameters()):
        #print("\n I call _compute_linear_grad_sample if an base modules parameter is trainable")
        _compute_linear_grad_sample(layer.base_module, (x_flat,), (dY,))

    cores = layer.tt_cores
    p = len(layer.m_factors)
    q = len(layer.n_factors)

    # 2) Initialize current gradient for TT path as final TT state gradient:
    # Final TT state (forward) had shape (B, 1, S, n1,...,nq) => reshape dY accordingly.
    cur = (dY * layer.alpha).reshape(B, S, *layer.n_factors).unsqueeze(1).contiguous()  # (B, 1, S, n1..nq)

    # ----- Backward through OUTPUT cores: l = q-1 .. 0 -----
    for l in range(q - 1, -1, -1):
        core = cores[p + l]   # (r_in, n_cur, r_out)
        r_in, n_cur, r_out = core.shape

        # Input state to this output core was saved here:
        state_in = activations[1 + p + l]   # (B, r_in, S, n1..n_l)
        # Derive Zpre = S * prod(n_1..n_l), Zpost = prod(n_{l+2}..n_q)
        Zpre = state_in.numel() // (B * r_in)
        Ztot = _numel_except_first(cur) // r_out    # per-sample total after removing r_out
        assert Ztot % (Zpre * n_cur) == 0, "Inconsistent shapes in OUTPUT core backward"
        Zpost = Ztot // (Zpre * n_cur)

        # Reshape to (B, r_out, Zpre, n_cur, Zpost) and (B, r_in, Zpre)
        cur5  = cur.reshape(B, r_out, Zpre, n_cur, Zpost)
        sflat = state_in.reshape(B, r_in, Zpre)

        # Per-sample grad for this core: sum over Zpre and Zpost
        # dL/dG[p+l][r_in, n_cur, r_out] per-sample => (B, r_in, n_cur, r_out)
        g_core = torch.einsum('b a z n p, b r z -> b r n a', cur5, sflat)
        
        if core.requires_grad:
            if is_ghost:
                # print("\n Ghost: I call _create_or_extend_norm_sample function")
                _create_or_extend_norm_sample(core, g_core.flatten(start_dim=1).norm(2, dim=1))
            else:
                #print("\n NonGhost: I call _create_or_extend_grad_sample function")
                _create_or_extend_grad_sample(core, g_core)

        # Propagate to input of this core: dL/d state_in = sum_{a,n} cur5 * G
        # (B, r_in, Zpre) then reshape back to saved state_in shape for next iteration
        cur_in = torch.einsum('b a z n p, r n a -> b r z', cur5, core)
        cur = cur_in.reshape(state_in.shape).contiguous()

    # Now cur == dL/d(state after INPUT core p-1), i.e., dy_{p-1} with shape (B, r_p, S)

    # ----- Backward through INPUT cores: i = p-1 .. 0 -----
    for i in range(p - 1, -1, -1):
        core = cores[i]  # (r_in, m_cur, r_out)
        r_in, m_cur, r_out = core.shape

        state_in = activations[1 + i]  # input to this core: (B, r_in, S, m_p..m_{i+1})
        # For core i we need dy_i with shape (B, r_out, Z), Z = S * prod(m_{i+1}..m_p)
        Z = state_in.numel() // (B * r_in * m_cur)

        # dy_i is the current `cur` tensor, but its layout may include extra dims;
        # reshape it to (B, r_out, Z) without forcing it to match any state_in shape.
        dy = cur.reshape(B, r_out, Z)

        # Per-sample grad for core i: sum over Z
        # dL/dG[i][r_in, m_cur, r_out] => (B, r_in, m_cur, r_out)
        sflat = state_in.reshape(B, r_in, Z, m_cur)
        g_core = torch.einsum('b a z, b r z m -> b r m a', dy, sflat)

        if core.requires_grad:
            if is_ghost:
                #print("\n Ghost: I call _create_or_extend_norm_sample function")
                _create_or_extend_norm_sample(core, g_core.flatten(start_dim=1).norm(2, dim=1))
            else:
                # print("\n NonGhost: I call _create_or_extend_grad_sample function")
                _create_or_extend_grad_sample(core, g_core)

        # Compute dx_i to pass as dy_{i-1}:
        # dx_i[b, r_in, z, m] = sum_a dy[b,a,z] * G[r_in, m, a]
        dx = torch.einsum('b a z, r m a -> b r z m', dy, core)

        # IMPORTANT: do NOT reshape to activations[offset + i - 1].shape (that caused your crash).
        # Just carry `dx` forward; next iteration will flatten it to (B, r_out_prev, Z') as needed.
        cur = dx.contiguous()


_supported_layers_grad_samplers = {
    nn.Embedding: _compute_embedding_grad_sample,
    nn.Linear: _compute_linear_grad_sample,
    nn.Conv2d: _compute_conv2d_grad_sample,
    nn.LayerNorm: _compute_layer_norm_grad_sample,
    transformers.pytorch_utils.Conv1D: _custom_compute_conv1d_grad_sample,
    transformers.models.t5.modeling_t5.T5LayerNorm: _compute_t5_layer_norm_grad_sample,
    OPTLearnedPositionalEmbedding: _compute_opt_learned_positional_embedding_grad_sample,
    TTLoRALinearWrapper_Contraction: _compute_ttcores_norm_grad_sample,
}

