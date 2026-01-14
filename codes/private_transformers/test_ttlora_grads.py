# -*- coding: utf-8 -*-
import math
import random
import contextlib
import torch
import pytest

# ========== <<< EDIT THIS >>> ==========
# Point these to your actual modules:
# - TTLoRALinearWrapper_Contraction: your TT-LoRA wrapper module (forward = base(x) + alpha * TT_contract(x; cores))
# - add_hooks, remove_hooks, set_hooks_mode, BackwardHookMode: your DP per-sample grad hook utilities
from ..utils import TTLoRALinearWrapper_Contraction   # <<< EDIT THIS >>>
from .autograd_grad_sample import add_hooks, remove_hooks, set_hooks_mode, BackwardHookMode  # <<< EDIT THIS >>>
# ======================================

torch.set_default_dtype(torch.float64)  # reduce numerical error in tests
torch.manual_seed(42)
random.seed(42)


def _make_ttlora_module_(
    d_in=12,
    d_out=8,
    m_factors=(3, 4),     # 3*4 = 12
    n_factors=(2, 4),     # 2*4 = 8
    tt_rank=2,
    alpha=1.0,
    with_base_linear=False,
):
    """
    Build a tiny TT-LoRA wrapper with small dimensions.
    Base linear is optionally present but frozen to isolate TT grads in tests.
    """
    # Base linear (frozen or absent)
    base = torch.nn.Linear(d_in, d_out, bias=False)
    if with_base_linear:
        # Keep base weights but freeze
        base.weight.requires_grad_(False)
        torch.nn.init.xavier_uniform_(base.weight)
    else:
        # Zero base to isolate TT path
        torch.nn.init.zeros_(base.weight)
        base.weight.requires_grad_(False)

    # Create the TT-LoRA wrapper
    # The constructor signature may differ in your code; adapt if needed.
    mod = TTLoRALinearWrapper_Contraction(
        base_module=base,
        m_factors=list(m_factors),
        n_factors=list(n_factors),
        tt_rank=tt_rank,
        alpha=alpha,
    )
    # Ensure TT cores require grad
    for p in mod.tt_cores.parameters():
        p.requires_grad_(True)
    return mod


import inspect
import torch.nn as nn

# add near the top of test_ttlora_grads.py
import inspect
import torch.nn as nn
import torch

def _normalize_wrapper_interface(mod, base, m_factors, n_factors, alpha):
    """Ensure the wrapper exposes attributes the DP hooks expect."""
    # base_module
    if not hasattr(mod, "base_module"):
        for cand in ("base", "linear", "wrapped", "module", "base_layer"):
            if hasattr(mod, cand) and isinstance(getattr(mod, cand), nn.Module):
                setattr(mod, "base_module", getattr(mod, cand))
                break
        else:
            setattr(mod, "base_module", base)

    # tt_cores
    cores_obj = None
    for cand in ("tt_cores", "cores", "core_list", "G", "ttcore_list", "tt_params"):
        if hasattr(mod, cand):
            cores_obj = getattr(mod, cand)
            break
    if cores_obj is None:
        raise RuntimeError("Could not locate TT cores (looked for tt_cores/cores/core_list/G/ttcore_list/tt_params).")

    if isinstance(cores_obj, nn.ParameterList):
        mod.tt_cores = cores_obj
    elif isinstance(cores_obj, (list, tuple)):
        mod.tt_cores = nn.ParameterList(list(cores_obj))
    else:
        # generic module holding parameters
        try:
            mod.tt_cores = nn.ParameterList(list(cores_obj.parameters()))
        except Exception as e:
            raise RuntimeError(f"Unsupported TT core container type: {type(cores_obj)}") from e

    # factors
    if not hasattr(mod, "m_factors"):
        setattr(mod, "m_factors", list(m_factors))
    if not hasattr(mod, "n_factors"):
        setattr(mod, "n_factors", list(n_factors))

    # alpha
    if not hasattr(mod, "alpha"):
        for cand in ("lora_alpha", "scale", "scaling"):
            if hasattr(mod, cand):
                setattr(mod, "alpha", float(getattr(mod, cand)))
                break
        else:
            setattr(mod, "alpha", float(alpha))

    # ensure grads
    for p in mod.tt_cores.parameters():
        p.requires_grad_(True)

    return mod


def _make_ttlora_module(
    d_in=12,
    d_out=8,
    m_factors=(3, 4),     # 3*4 = 12
    n_factors=(2, 4),     # 2*4 = 8
    tt_rank=2,
    alpha=1.0,
    with_base_linear=False,
):
    # sanity
    assert d_in == int(torch.tensor(m_factors).prod()), "d_in must equal prod(m_factors)"
    assert d_out == int(torch.tensor(n_factors).prod()), "d_out must equal prod(n_factors)"

    base = nn.Linear(d_in, d_out, bias=False)
    if with_base_linear:
        base.weight.requires_grad_(False)
        nn.init.xavier_uniform_(base.weight)
    else:
        nn.init.zeros_(base.weight)
        base.weight.requires_grad_(False)

    # introspect signature
    cls = TTLoRALinearWrapper_Contraction
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    names = list(params.keys())

    # Defaults for common required args
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    init_default = "xavier_uniform"  # adjust if your wrapper expects e.g. "normal", "kaiming", etc.

    # Build a dictionary of candidate kwargs using common aliases
    candidate = {}

    # base module
    if "base_module" in params:
        candidate["base_module"] = base
    elif "base" in params:
        candidate["base"] = base
    elif "module" in params:
        candidate["module"] = base
    else:
        # many positional-only constructors start with base
        pass  # we’ll fill via positional if needed

    # in/out features if asked
    if "in_features" in params:  candidate["in_features"]  = d_in
    if "out_features" in params: candidate["out_features"] = d_out

    # factorization shapes (various aliases)
    for key in ("m_factors", "in_factors", "m_shape", "input_shape"):
        if key in params:
            candidate[key] = list(m_factors)
            break
    for key in ("n_factors", "out_factors", "n_shape", "output_shape"):
        if key in params:
            candidate[key] = list(n_factors)
            break

    # ranks
    for key in ("tt_rank", "rank", "r"):
        if key in params:
            candidate[key] = int(tt_rank)
            break

    # alpha / scale
    for key in ("alpha", "lora_alpha", "scale", "scaling"):
        if key in params:
            candidate[key] = float(alpha)
            break

    # device
    if "device" in params:
        candidate["device"] = dev

    # init
    if "init_choice" in params:
        candidate["init_choice"] = init_default

    # bias off if supported
    if "bias" in params:
        candidate["bias"] = False

    # Build kwargs filtered to the signature
    kwargs = {k: v for k, v in candidate.items() if k in params}

    # Try kwargs first
    try:
        mod = cls(**kwargs)
    except TypeError:
        # Fall back to positional assembly in the declared order,
        # filling with kwargs when we have them; for the rest, try sensible defaults.
        args = []
        for name, p in params.items():
            if name == "self":
                continue
            if name in kwargs:
                args.append(kwargs[name])
            else:
                # Provide positional defaults for common names
                if name in ("base_module", "base", "module"):
                    args.append(base)
                elif name in ("in_features",):
                    args.append(d_in)
                elif name in ("out_features",):
                    args.append(d_out)
                elif name in ("m_factors", "in_factors", "m_shape", "input_shape"):
                    args.append(list(m_factors))
                elif name in ("n_factors", "out_factors", "n_shape", "output_shape"):
                    args.append(list(n_factors))
                elif name in ("tt_rank", "rank", "r"):
                    args.append(int(tt_rank))
                elif name in ("alpha", "lora_alpha", "scale", "scaling"):
                    args.append(float(alpha))
                elif name == "device":
                    args.append(dev)
                elif name == "init_choice":
                    args.append(init_default)
                elif name == "bias":
                    args.append(False)
                elif p.default is not inspect._empty:
                    args.append(p.default)
                else:
                    raise TypeError(
                        f"Don’t know how to fill required arg '{name}' for {cls.__name__}.__init__. "
                        f"Signature is: {sig}"
                    )
        mod = cls(*args)

    # Normalize for hooks/tests
    mod = _normalize_wrapper_interface(mod, base, m_factors, n_factors, alpha)
    return mod
def _per_sample_autograd_grads(model, params, x, y_target, reduction="sum"):
    """
    Compute ground-truth per-sample gradients for `params` by looping over samples.
    loss_b = 0.5 * ||y_b - t_b||^2  (sum over output dims)
    Returns dict: param -> tensor of shape [B, *param.shape]
    """
    assert reduction in ("sum", "mean")
    B = x.shape[0]
    per_sample = {p: torch.zeros((B,) + p.shape, dtype=torch.get_default_dtype(), device=x.device) for p in params}

    # We compute loss per sample and backward to get each sample's gradient.
    for b in range(B):
        model.zero_grad(set_to_none=True)
        y = model(x[b:b+1])  # [1, d_out]
        diff = y - y_target[b:b+1]
        loss_b = 0.5 * (diff * diff).sum()  # scalar
        if reduction == "mean":
            # If you use mean reduction in your hook code, multiply here to match your hook scaling
            # (Your hooks multiply grads by batch size under mean; we match that here.)
            loss_b = loss_b / 1.0  # (per-sample is already scalar; leave as-is)
        loss_b.backward()

        for p in params:
            if p.grad is None:
                continue
            per_sample[p][b].copy_(p.grad.detach())

    return per_sample


@contextlib.contextmanager
def _dp_hooks(model, loss_reduction="sum", mode="default"):
    """
    Context manager to add/remove your per-sample hooks with the given mode.
    mode in {"default", "ghost_norm"} (we won't run ghost_grad here).
    """
    if mode == "default":
        set_hooks_mode(BackwardHookMode.default)
    elif mode == "ghost_norm":
        set_hooks_mode(BackwardHookMode.ghost_norm)
    else:
        raise ValueError("Unsupported mode for tests")

    add_hooks(model, loss_reduction=loss_reduction)
    try:
        yield
    finally:
        remove_hooks(model)
        set_hooks_mode(BackwardHookMode.default)


def _rand_small_batch(d_in, d_out, B=3):
    x = torch.randn(B, d_in)
    t = torch.randn(B, d_out)
    return x, t


def _allclose(a, b, rtol=1e-6, atol=1e-8):
    return torch.allclose(a, b, rtol=rtol, atol=atol)


def _params_ttcores(module):
    # returns a list of parameters that are the TT cores only
    return [p for p in module.tt_cores.parameters() if p.requires_grad]


# ------------------------ TESTS ------------------------ #

def test_ttlora_per_sample_grads_match_autograd():
    """
    Compare your hook-produced per-sample grads (param.grad_sample) to
    ground-truth per-sample grads computed by autograd (looping samples).
    """
    d_in, d_out = 12, 8
    m_factors, n_factors = (3, 4), (2, 4)
    model = _make_ttlora_module(d_in, d_out, m_factors, n_factors, tt_rank=2, alpha=1.0, with_base_linear=False)

    # Tiny batch
    x, t = _rand_small_batch(d_in, d_out, B=3)

    # ---- Ground truth via autograd per sample
    params = _params_ttcores(model)
    per_sample_ref = _per_sample_autograd_grads(model, params, x, t, reduction="sum")

    # ---- Your per-sample hooks
    with _dp_hooks(model, loss_reduction="sum", mode="default"):
        model.zero_grad(set_to_none=True)
        y = model(x)
        loss = 0.5 * ((y - t) ** 2).sum()  # sum over batch & dims
        loss.backward()

    # Compare tensors
    for p in params:
        assert hasattr(p, "grad_sample"), "Missing grad_sample on a TT core parameter"
        got = p.grad_sample  # shape [B, *p.shape]
        want = per_sample_ref[p]
        assert got.shape == want.shape
        assert _allclose(got, want), f"grad_sample mismatch for param shape {p.shape}"


def test_ttlora_ghost_norm_matches_grad_norm():
    """
    Compare your ghost-norm per-sample Frobenius norms (param.norm_sample)
    to the L2 norms of per-sample grads from autograd.
    """
    d_in, d_out = 12, 8
    m_factors, n_factors = (3, 4), (2, 4)
    model = _make_ttlora_module(d_in, d_out, m_factors, n_factors, tt_rank=2, alpha=1.0, with_base_linear=False)

    x, t = _rand_small_batch(d_in, d_out, B=4)

    # Ground truth per-sample grads
    params = _params_ttcores(model)
    per_sample_ref = _per_sample_autograd_grads(model, params, x, t, reduction="sum")
    per_sample_norm = {p: per_sample_ref[p].flatten(start_dim=1).norm(2, dim=1) for p in params}  # [B]

    # Your ghost-norm pass
    with _dp_hooks(model, loss_reduction="sum", mode="ghost_norm"):
        model.zero_grad(set_to_none=True)
        y = model(x)
        loss = 0.5 * ((y - t) ** 2).sum()
        loss.backward()

    for p in params:
        assert hasattr(p, "norm_sample"), "Missing norm_sample on a TT core parameter (ghost_norm mode)"
        got = p.norm_sample  # [B]
        want = per_sample_norm[p]
        assert got.shape == want.shape
        assert _allclose(got, want, rtol=5e-6, atol=5e-8), "ghost norm mismatch (may indicate indexing/scaling bug)"


def test_ttlora_fd_spotcheck_single_sample():
    """
    Finite-difference check on a few random TT-core entries for a single sample.
    We compare derivative dL_b/dθ to your hook's per-sample grad_sample[b, ...] and autograd.
    """
    d_in, d_out = 12, 8
    m_factors, n_factors = (3, 4), (2, 4)
    model = _make_ttlora_module(d_in, d_out, m_factors, n_factors, tt_rank=2, alpha=1.0, with_base_linear=False)

    # Single sample to simplify FD
    B = 1
    x = torch.randn(B, d_in)
    t = torch.randn(B, d_out)

    # Run hooks (default)
    with _dp_hooks(model, loss_reduction="sum", mode="default"):
        model.zero_grad(set_to_none=True)
        y = model(x)
        loss = 0.5 * ((y - t) ** 2).sum()
        loss.backward()

    # Collect a few indices from the first and last TT cores
    cores = [p for p in model.tt_cores.parameters() if p.requires_grad]
    assert len(cores) >= 2
    idxs = []
    for core in (cores[0], cores[-1]):
        shape = core.shape
        # pick up to 3 random entries inside this core
        for _ in range(min(3, core.numel())):
            flat_i = random.randrange(core.numel())
            idxs.append((core, tuple(torch.unravel_index(torch.tensor(flat_i), shape).tolist())))

    # Finite difference per index / per parameter
    eps = 1e-5
    for p, index in idxs:
        # Your hook grad (per-sample)
        assert hasattr(p, "grad_sample")
        hook_grad = p.grad_sample[0][index].item()

        # Autograd per-sample grad (recompute for single sample)
        model.zero_grad(set_to_none=True)
        y = model(x)
        loss_b = 0.5 * ((y - t) ** 2).sum()
        loss_b.backward()
        auto_grad = p.grad[index].item()

        # Numeric central difference
        with torch.no_grad():
            old_val = p[index].item()
            p[index] = old_val + eps
        y_plus = model(x)
        loss_plus = 0.5 * ((y_plus - t) ** 2).sum()

        with torch.no_grad():
            p[index] = old_val - eps
        y_minus = model(x)
        loss_minus = 0.5 * ((y_minus - t) ** 2).sum()

        with torch.no_grad():
            p[index] = old_val  # restore

        fd = ((loss_plus - loss_minus) / (2 * eps)).item()

        # Compare three numbers
        assert math.isfinite(fd)
        assert math.isfinite(hook_grad)
        assert math.isfinite(auto_grad)

        # Tolerances are a bit looser for FD
        assert abs(hook_grad - auto_grad) < 5e-6, f"hook vs autograd differ @ {index}"
        assert abs(fd - auto_grad) < 5e-4, f"FD vs autograd differ @ {index}"


def test_ttlora_boundary_cases_p1_or_q1():
    """
    Boundary cases (p=1 or q=1) to ensure environments and shapes are handled correctly.
    """
    # Case p=1, q=2
    model = _make_ttlora_module(d_in=6, d_out=6, m_factors=(6,), n_factors=(2, 3), tt_rank=2, alpha=1.0)
    x, t = _rand_small_batch(6, 6, B=2)
    params = _params_ttcores(model)
    ref = _per_sample_autograd_grads(model, params, x, t)

    with _dp_hooks(model, loss_reduction="sum", mode="default"):
        model.zero_grad(set_to_none=True)
        y = model(x)
        loss = 0.5 * ((y - t) ** 2).sum()
        loss.backward()

    for p in params:
        assert _allclose(p.grad_sample, ref[p])

    # Case p=2, q=1
    model = _make_ttlora_module(d_in=6, d_out=6, m_factors=(2, 3), n_factors=(6,), tt_rank=2, alpha=1.0)
    x, t = _rand_small_batch(6, 6, B=2)
    params = _params_ttcores(model)
    ref = _per_sample_autograd_grads(model, params, x, t)

    with _dp_hooks(model, loss_reduction="sum", mode="default"):
        model.zero_grad(set_to_none=True)
        y = model(x)
        loss = 0.5 * ((y - t) ** 2).sum()
        loss.backward()

    for p in params:
        assert _allclose(p.grad_sample, ref[p])

if __name__ == "__main__":
    import unittest,sys
    #unittest.main(verbosity=2)
    sys.exit(pytest.main([__file__, "-vv", "-s"]))
