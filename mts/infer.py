"""Inference at original x transform granularity, and synchronised latency measurement."""
import time

import numpy as np
import torch

from .config import N_TRANSFORMS
from .train import NonFiniteError, mix_logits


class NonFiniteEvalError(NonFiniteError):
    """A non-finite forward tensor during evaluation. No prediction or metric is produced."""

    def __init__(self, message, tensor_name, view_range):
        super().__init__(message, tensor_name=tensor_name)
        self.view_range = view_range


def _first_bad(named):
    for name, t in named:
        if not bool(torch.isfinite(t).all()):
            return name
    return None


@torch.no_grad()
def evaluate_viewset(model, viewset, device, batch_size, tau=0.7, tau_secondary=1.0):
    """Run the model on every (original, transform) view.

    Every forward tensor (named features and outputs) is checked for finiteness BEFORE any
    argmax; a non-finite batch raises NonFiniteEvalError and nothing is scored.

    Returns numpy arrays indexed [original, transform, ...]:
      MoE arms:    gate_logits (N,4,4), expert_logits (N,4,4,10)
      single arms: class_logits (N,4,10) and, for Baux, rot_logits (N,4,4)
    and the PRIMARY FP32 device predictions:
      pred_soft07 (deterministic softmax(z/0.7) logit mixture), pred_soft10 (softmax(z)), pred_hard (top-1
      gate, dense execution). For single arms all three are the class-head argmax.
    """
    model.eval()
    views = viewset.views
    n = views.shape[0]
    flat = views.reshape(n * N_TRANSFORMS, 1, 28, 28)
    store = {}
    preds = {"pred_soft07": [], "pred_soft10": [], "pred_hard": []}
    for start in range(0, flat.shape[0], batch_size):
        xb = flat[start:start + batch_size].to(device)
        out = model(xb, collect=True)
        named = [("input", xb)] + out.pop("features") + [(k, v) for k, v in out.items()]
        derived = {}
        if "gate_logits" in out:
            # Finite raw logits can still overflow in scaling or reduction, so the routing probabilities and
            # both mixed logits are materialised and checked too, before any argmax.
            z, lg = out["gate_logits"], out["expert_logits"]
            derived["routing_q_tau_primary"] = torch.softmax(z / tau, dim=1)
            derived["routing_q_tau_secondary"] = torch.softmax(z / tau_secondary, dim=1)
            derived["mixed_logits_tau_primary"] = mix_logits(lg, derived["routing_q_tau_primary"])
            derived["mixed_logits_tau_secondary"] = mix_logits(lg, derived["routing_q_tau_secondary"])
            named += list(derived.items())
        ok = torch.stack([torch.isfinite(t).all() for _, t in named]).all()
        if not bool(ok.cpu()):
            stop = start + xb.shape[0]
            bad = _first_bad(named)
            raise NonFiniteEvalError(f"non-finite '{bad}' in evaluation of {viewset.name} views [{start}, {stop})",
                                     bad, (start, stop))
        # Predictions only after every tensor above was validated.
        for k, v in out.items():
            store.setdefault(k, []).append(v.detach().float().cpu())
        if "gate_logits" in out:
            preds["pred_soft07"].append(derived["mixed_logits_tau_primary"].argmax(dim=1).cpu())
            preds["pred_soft10"].append(derived["mixed_logits_tau_secondary"].argmax(dim=1).cpu())
            preds["pred_hard"].append(lg[torch.arange(z.shape[0], device=z.device), z.argmax(dim=1)].argmax(dim=1).cpu())
        else:
            p = out["class_logits"].argmax(dim=1).cpu()
            for k in preds:
                preds[k].append(p)
    res = {}
    for k, chunks in store.items():
        a = torch.cat(chunks).numpy()
        res[k] = a.reshape((n, N_TRANSFORMS) + a.shape[1:])
    for k, chunks in preds.items():
        res[k] = torch.cat(chunks).numpy().reshape(n, N_TRANSFORMS)
    return res


@torch.no_grad()
def measure_latency(model, x, device, warmup, repeats):
    """Synchronised forward latency on a fixed batch. MoE arms execute all experts densely."""
    model.eval()
    x = x.to(device)

    def sync():
        if device.type == "mps":
            torch.mps.synchronize()

    for _ in range(warmup):
        model(x)
    sync()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(x)
        sync()
        times.append(time.perf_counter() - t0)
    t = np.array(times)
    return {
        "batch": int(x.shape[0]), "warmup": int(warmup), "repeats": int(repeats),
        "median_ms": float(np.median(t) * 1e3), "mean_ms": float(t.mean() * 1e3),
        "p90_ms": float(np.percentile(t, 90) * 1e3), "device": str(device),
        "execution": "dense: all experts executed for hard and soft outputs" if getattr(model, "kind", "") == "moe"
        else "single network",
        "experts_executed_per_input": int(getattr(model, "experts_executed", 1)),
    }
