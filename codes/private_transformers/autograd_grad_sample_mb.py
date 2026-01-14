# Copyright (c) Xuechen Li. All Rights Reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
A large portion of this code is adapted from Opacus (https://github.com/pytorch/opacus),
which is licensed under Apache License 2.0.

We have modified it considerably to support ghost clipping.
"""
import sys
from typing import Tuple

import torch
import torch.nn as nn

from .settings import BackwardHookMode
from .supported_layers_grad_samplers_mb import _supported_layers_grad_samplers
from ..utils import TTLoRALinearWrapper_Contraction

# TODO: hooks mode should be settable based on the module.
_hooks_disabled: bool = False
_hooks_mode = BackwardHookMode.default


def set_hooks_mode(mode):
    if mode not in BackwardHookMode.all():
        raise ValueError(f"Unknown mode for hooks: {mode}; expected one of {BackwardHookMode.all()}.")

    global _hooks_mode
    _hooks_mode = mode  # Set mode.

    if _hooks_mode == BackwardHookMode.ghost_grad:  # Second backward pass of ghost clipping doesn't need hooks.
        disable_hooks()
    elif _hooks_mode == BackwardHookMode.ghost_norm:  # First backward pass of ghost clipping needs to accumulate norms.
        enable_hooks()

def get_hooks_mode():
    global _hooks_mode
    return _hooks_mode

def requires_grad(module: nn.Module, recurse: bool = False) -> bool:
    """
    Checks if any parameters in a specified module require gradients.

    Args:
        module: PyTorch module whose parameters are examined
        recurse: Flag specifying if the gradient requirement check should
            be applied recursively to sub-modules of the specified module

    Returns:
        Flag indicate if any parameters require gradients
    """
    return any(p.requires_grad for p in module.parameters(recurse))

def add_hooks(model: nn.Module, loss_reduction: str = "mean"):
    r"""
    Adds hooks to model to save activations and backprop values.
    The hooks will

    1. save activations into ``param.activations`` during forward pass.
    2. compute per-sample gradients and save them in ``param.grad_sample`` during backward pass.

    Args:
        model: Model to which hooks are added.
        loss_reduction: Indicates if the loss reduction (for aggregating the gradients) is a sum or a mean operation.
            Can take values ``sum`` or ``mean``.
    """
    #print("\n I am in add_hooks function")
    if hasattr(model, "autograd_grad_sample_hooks"):
        raise ValueError("Trying to add hooks twice to the same model")

    enable_hooks()

    handles = []
    # #print("\n\nI am #printing layers\n\n")
    for name, layer in model.named_modules():
        # #print(name, type(layer))
        if type(layer) in _supported_layers_grad_samplers:
            
            if type(layer) == TTLoRALinearWrapper_Contraction:
                # #print(name, type(layer))
                # #print(f"I loop with inside ttlorawrapper check {type(layer)}\n")
                #print(f"\n Layer {name} of type{type(layer)} is in supported_layers")
                #print("\n I append handles with forward hook using _capture_TTLoRAWrapper_activations function")
                handles.append(layer.register_forward_hook(_capture_TTLoRAWrapper_activations))

                def this_ttlora_backward(this_layer, grad_input, grad_output):
                    #print("\n I am in backward hook function, this returns result from _capture_TTLoRA_backprops")
                    return  _capture_TTLoRA_backprops(this_layer, grad_input, grad_output, loss_reduction)

                # Starting with 1.8.0, use `register_full_backward_hook`.
                #handles.append(layer.register_backward_hook(this_backward))
                #print("\n I append handles with backward hook using this_backward function for TTLoRA")
                handles.append(layer.register_full_backward_hook(this_ttlora_backward))

            elif requires_grad(layer, recurse=False):
                #print(f"\n Layer {name} of type{type(layer)} is in supported_layers and requires grad")
                # #print(name, type(layer))
                # #print(f"I loop with requires grad only {type(layer)}\n")
                #print("\n I append handles with forward hook using _capture_activations function")
                handles.append(layer.register_forward_hook(_capture_activations))

                def this_backward(this_layer, grad_input, grad_output):
                    #print("\n I am in backward hook function, this returns _capture_backprops")
                    return _capture_backprops(this_layer, grad_input, grad_output, loss_reduction)

                # Starting with 1.8.0, use `register_full_backward_hook`.
                #handles.append(layer.register_backward_hook(this_backward))
                #print("\n I append handles with backward hook using this_backward function")
                handles.append(layer.register_full_backward_hook(this_backward))
    
    #print("\n I add forward and backward handles with the model.__dict__.autograd_grad_sample_hooks")
    model.__dict__.setdefault("autograd_grad_sample_hooks", []).extend(handles)
    #print("\n I get out of the add hooks function")

def remove_hooks(model: nn.Module):
    """Removes hooks added by `add_hooks()`."""
    #print("\n I remove hooks from model.autograd_grad_sample_hooks and delete it")
    if not hasattr(model, "autograd_grad_sample_hooks"):
        raise ValueError("Asked to remove hooks, but no hooks found")
    else:
        for handle in model.autograd_grad_sample_hooks:
            handle.remove()
        del model.autograd_grad_sample_hooks

def disable_hooks():
    """Globally disables all hooks installed by this library."""
    global _hooks_disabled
    _hooks_disabled = True
    #print("\n Hooks disabled")

def enable_hooks():
    """Globally enables all hooks installed by this library."""
    global _hooks_disabled
    _hooks_disabled = False
    #print("\n Hooks enabled")


    
from typing import Tuple, List

# autograd_grad_sample_mb.py (or equivalent)
from typing import Tuple, List
import torch
import torch.nn as nn

# autograd_grad_sample_mb.py  (your forward hook for TT-LoRA)


def _capture_TTLoRAWrapper_activations(layer: nn.Module, inputs: Tuple, outputs: Tuple):
    # Mirror forward(): rank at dim=1; input factors consumed from the LAST physical dim; m_factors reversed.
    # print("\n I am in TTLoRA capture activations function")
    if not requires_grad(layer.tt_cores) or not layer.training or _hooks_disabled:
        # print(f"\n require_grad {requires_grad(layer)} or Hooks disabled {_hooks_disabled} or layer.training {layer.training} so i return")
        return
    
    # #print(f"\n Initial Len of {layer} Activations", len(layer.activations))
    if not hasattr(layer, "activations"):
        layer.activations = []
    x = inputs[0]                # flat input (B, S, in_features) or (B, in_features) if S==1
    B = x.size(0)
    S = x.size(1) if x.dim() == 3 else 1

    # Rebuild TT state exactly like tensorized_multiplication()
    state = x.view(B, S, *layer.m_factors[::-1]).unsqueeze(1).contiguous()   # (B, 1, S, m_p,...,m_1)

    cores = layer.tt_cores
    p = len(layer.m_factors)
    q = len(layer.n_factors)

    stored = [x.detach().contiguous()]            # index 0: original flat input
    # Inputs to each INPUT core (before contracting that core)
    for i in range(p):
        stored.append(state.detach().contiguous())   # (B, r_i, S, m_p,...,m_{i+1})
        state = torch.einsum('b r ... m, r m a -> b a ...', state, cores[i])

    # Inputs to each OUTPUT core (before expanding that core)
    for l in range(q):
        stored.append(state.detach().contiguous())   # (B, r_{p+l}, S, n_1,...,n_l)
        state = torch.einsum('b r ... , r n a -> b a ... n', state, cores[p + l])

    layer.activations.append(tuple(stored))
    #print("\n I append activations of cores in layer.activations")
    #print(f"\n Final Len of {layer} Activations", len(layer.activations))

def _capture_activations(layer: nn.Module, inputs: Tuple, outputs: Tuple):
    """Forward hook handler captures and saves activations."""
    #print("\n I am in capture activations function")
    #print("requires_grad:",requires_grad(layer), "layer.training:",layer.training, "hooks_disabled:",_hooks_disabled)
    if not requires_grad(layer) or not layer.training or _hooks_disabled:
        #print(f"\n require_grad {requires_grad(layer)} or Hooks disabled {_hooks_disabled} or layer.training {layer.training} so i return")
        return

    if not hasattr(layer, "activations"):
        layer.activations = []
    #print(f"\n Initial Len of {layer} Activations", len(layer.activations))
    # This improves on original Opacus and supports additional arguments on top of the (first) activation tensor.
    # The detach from the tensor saves memory by only saving the values not the computational graph of the tensor.
    stored_inputs = tuple(input_i.detach() if torch.is_tensor(input_i) else input_i for input_i in inputs)
    layer.activations.append(stored_inputs)
    #print("\n I append activations in layer.activations")
    #print(f"\n Final Len of {layer} Activations", len(layer.activations))
    #print("\n I am out of _capture_activations")

def _capture_backprops(
    
    layer: nn.Module,
    inputs: Tuple[torch.Tensor],
    outputs: Tuple[torch.Tensor],
    loss_reduction: str):
    #print("\n I am in capture backpropagation function")
    """Backward hook handler captures grad_outputs."""
    # This improves on the original Opacus codebase and supports multiple outputs.
    backprops = tuple(output_i.detach() if torch.is_tensor(output_i) else output_i for output_i in outputs)
    #print("\n I get the backprops and call _compute_grad_sample function with layer, backprops, loss_reduction")
    _compute_grad_sample(layer, backprops, loss_reduction)
    #print("\n I am out of _capture_backprops")
    

def _compute_grad_sample(layer: nn.Module, backprops: Tuple, loss_reduction: str):
    #print("\nI am in _compute_grad_sample function")
    """Computes per-sample gradients with respect to the parameters."""
    if not requires_grad(layer) or not layer.training or _hooks_disabled:
        #print("\n Not require grad or Hooks disabled so I return")
        return

    if not hasattr(layer, "activations"):
        raise ValueError(f"No activations detected for {type(layer)}, run forward after add_hooks(model)")

    # Outside of the LSTM there is "batch_first" but not for the Linear inside the LSTM
    #print("\n I pop layer.activations as A")
    if isinstance(layer.activations, list):
        A = layer.activations.pop()
    else:
        A = layer.activations
    # #print(layer)
    # #print(A[0].shape)
    # #print(backprops[0].shape)
    # sys.exit(1)
    if not hasattr(layer, "max_batch_len"):
        assert torch.is_tensor(A[0]), f"Internal error: first input of the following layer isn't a Tensor. \n{layer}"
        # #print("\n\n layer doesn't have max_batch_len")
        # sys.exit(1)
        layer.max_batch_len = _get_batch_size(layer, A[0])

    n = layer.max_batch_len
    if loss_reduction == "mean":
        # only torch has gradient values else None
        B = tuple(B_i * n if torch.is_tensor(B_i) else B_i for B_i in backprops)
    elif loss_reduction == "sum":
        B = backprops
    else:
        raise ValueError(f"loss_reduction = {loss_reduction}. Only 'sum' and 'mean' losses are supported")
    #print("\n I get the backprops as B")
    # compute grad sample for individual layers
    compute_layer_grad_sample = _supported_layers_grad_samplers.get(type(layer))
    #print(f"\n I call {compute_layer_grad_sample} function passing A and B")
    compute_layer_grad_sample(layer, A, B)

    if (not isinstance(layer.activations, list) or len(layer.activations) == 0) and hasattr(layer, "max_batch_len"):
        del layer.max_batch_len

def _capture_TTLoRA_backprops(
    layer: nn.Module,
    inputs: Tuple[torch.Tensor],
    outputs: Tuple[torch.Tensor],
    loss_reduction: str):
    """Backward hook handler captures grad_outputs."""
    #print("\nI am in _compute_TTLoRA backprops function")
    # This improves on the original Opacus codebase and supports multiple outputs.
    backprops = tuple(output_i.detach() if torch.is_tensor(output_i) else output_i for output_i in outputs)
    #print("\n I get the backprops and call _compute_TTLoRA_grad_sample function with layer, backprops, loss_reduction")
    _compute_TTLoRA_grad_sample(layer, backprops, loss_reduction)

def _compute_TTLoRA_grad_sample(layer: nn.Module, backprops: Tuple, loss_reduction: str):
    #print("\nI am in _compute_TTLoRA_grad_sample function")
    if not requires_grad(layer.tt_cores) or not layer.training or _hooks_disabled:
        return
    
    if not hasattr(layer, "activations"):
        raise ValueError(f"No activations detected for {type(layer)}, run forward after add_hooks(model)")
    # #print("Backward Hook")
    #print("\n I pop layer.activations as A")
    if isinstance(layer.activations, list):
        A = layer.activations.pop()
    else:
        A = layer.activations
    if not hasattr(layer, "max_batch_len"):
        assert torch.is_tensor(A[0]), f"Internal error: first input of the following layer isn't a Tensor. \n{layer}"
        layer.max_batch_len = _get_batch_size(layer, A[0])
    n = layer.max_batch_len
    if loss_reduction == "mean":
        B = tuple(B_i * n if torch.is_tensor(B_i) else B_i for B_i in backprops)
    elif loss_reduction == "sum":
        B = backprops
    else:
        raise ValueError(f"loss_reduction = {loss_reduction}. Only 'sum' and 'mean' losses are supported")
    #print("\n I get the backprops as B")
    # compute grad sample for individual layers
    compute_layer_grad_sample = _supported_layers_grad_samplers.get(type(layer))
    #print(f"\n I call {compute_layer_grad_sample} function passing A and B")
    compute_layer_grad_sample(layer, A, B)
    if (not isinstance(layer.activations, list) or len(layer.activations) == 0) and hasattr(layer, "max_batch_len"):
        del layer.max_batch_len

def _get_batch_size(layer: nn.Module, grad_sample: torch.Tensor) -> int:
    r"""
    Computes and returns the maximum batch size which is the maximum of the dimension values
    along 'batch_dim' axis over layer.activations + [grad_sample], where layer.activations is
    a list. If layer.activations is a not a list, then return grad_sample.shape[batch_dim].
    """
    #print("\n I am in _get_batch_size")
    batch_dim = 0
    max_batch_len = 0
    if isinstance(layer.activations, list):
        for out in layer.activations:
            assert torch.is_tensor(out[0]), (
                f"Internal error: first input of the following layer isn't a Tensor. \n{layer}"
            )
            if out[0].shape[batch_dim] > max_batch_len:
                max_batch_len = out[0].shape[batch_dim]

    max_batch_len = max(max_batch_len, grad_sample.shape[batch_dim])
    # #print(max_batch_len)
    #print(f"\n Max Batch Len = {max_batch_len}")
    return max_batch_len
