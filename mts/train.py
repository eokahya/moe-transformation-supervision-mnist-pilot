"""Fixed-recipe training loop with fail-fast finite checks and failure/interrupt checkpoints."""
import csv
import json
import math
import os
import resource
import time

import torch
import torch.nn.functional as F

from .config import N_TRANSFORMS
from .rng import order_schedule, gumbel_schedule, schedule_hashes, state_sha256


class NonFiniteError(FloatingPointError):
    def __init__(self, message, checkpoint_path=None, tensor_name=None):
        super().__init__(message)
        self.checkpoint_path = checkpoint_path
        self.tensor_name = tensor_name


class CampaignInterrupted(RuntimeError):
    pass


def tau_for_epoch(epoch, epochs, tau_start, tau_end):
    """epoch is 1-based. Linear per-epoch schedule; a single epoch uses tau_start."""
    if epochs <= 1:
        return float(tau_start)
    return float(tau_start + (tau_end - tau_start) * (epoch - 1) / (epochs - 1))


def mix_logits(expert_logits, weights):
    """Soft logit mixture: sum_e w_e * l_e. expert_logits (B,E,C), weights (B,E)."""
    return (weights.unsqueeze(-1) * expert_logits).sum(dim=1)


def compute_losses(arm, out, y, t, gumbel, tau, tcfg):
    """Returns (ordered dict of named loss components incl. 'total', ordered forward tensors, train logits)."""
    tensors = []
    if out.get("gate_logits") is not None:
        z = out["gate_logits"]
        lg = out["expert_logits"]
        w = torch.softmax((z + gumbel) / tau, dim=1)
        mixed = mix_logits(lg, w)
        q = torch.softmax(z, dim=1)
        task = F.cross_entropy(mixed, y)
        balance = F.mse_loss(q.mean(dim=0), torch.full_like(q[0], 1.0 / q.shape[1]))
        entropy = -(q * torch.log_softmax(z, dim=1)).sum(dim=1).mean()
        gate_w = tcfg["gate_ce_w"][arm]
        if gate_w > 0:
            gate_ce = F.cross_entropy(z, t)
            total = task + gate_w * gate_ce + tcfg["balance_w"] * balance + tcfg["entropy_w"] * entropy
        else:
            with torch.no_grad():  # logged only; never part of U's objective or graph
                gate_ce = F.cross_entropy(z, t)
            total = task + tcfg["balance_w"] * balance + tcfg["entropy_w"] * entropy
        tensors += [("gate_logits", z), ("expert_logits", lg), ("routing_weights", w), ("mixed_logits", mixed)]
        comps = {"task_ce": task, "gate_ce": gate_ce, "balance": balance, "entropy": entropy, "total": total}
        return comps, tensors, mixed
    logits = out["class_logits"]
    task = F.cross_entropy(logits, y)
    tensors.append(("class_logits", logits))
    comps = {"task_ce": task}
    rot_w = tcfg["rot_ce_w"][arm]
    if out.get("rot_logits") is not None:
        rot_ce = F.cross_entropy(out["rot_logits"], t)
        tensors.append(("rot_logits", out["rot_logits"]))
        comps["rot_ce"] = rot_ce
        total = task + rot_w * rot_ce
    else:
        total = task
    comps["total"] = total
    return comps, tensors, logits


def _all_finite_flag(tensors):
    """One device-side boolean via a single concatenation (used for parameters, grads, Adam state)."""
    return torch.isfinite(torch.cat([x.detach().reshape(-1) for x in tensors])).all()


def _finite_flag(tensors):
    """One device-side boolean via per-tensor reductions (used for large activations, avoids a copy)."""
    return torch.stack([torch.isfinite(x.detach()).all() for x in tensors]).all()


def _first_bad(named):
    for name, x in named:
        if x is None:
            continue
        if not bool(torch.isfinite(x.detach()).all()):
            return name
    return None


def _optimizer_state_tensors(opt):
    out = []
    for group in opt.param_groups:
        for p in group["params"]:
            st = opt.state.get(p, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in st:
                    out.append(st[key])
    return out


def _cpu_state(sd):
    out = {}
    for k, v in sd.items():
        out[k] = v.detach().to("cpu").clone() if torch.is_tensor(v) else v
    return out


def _opt_state_cpu(opt):
    sd = opt.state_dict()
    return {
        "state": {k: {kk: (vv.detach().cpu().clone() if torch.is_tensor(vv) else vv) for kk, vv in v.items()}
                  for k, v in sd["state"].items()},
        "param_groups": sd["param_groups"],
    }


def write_failure_checkpoint(fail_dir, model, opt, info, batch=None):
    """Writes the FIRST non-finite checkpoint only (never overwrites)."""
    os.makedirs(fail_dir, exist_ok=True)
    path = os.path.join(fail_dir, "first_nonfinite.pt")
    if os.path.exists(path):
        return path
    payload = {
        "info": info,
        "model_state": _cpu_state(model.state_dict()),
        "optimizer_state": _opt_state_cpu(opt),
        "grads": {n: (p.grad.detach().cpu().clone() if p.grad is not None else None)
                  for n, p in model.named_parameters()},
        "torch_cpu_rng_state": torch.get_rng_state(),
        "batch": {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in (batch or {}).items()},
    }
    torch.save(payload, path)
    with open(os.path.join(fail_dir, "first_nonfinite.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)
    return path


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def mps_memory(device):
    if device.type != "mps":
        return {}
    return {
        "mps_current_allocated_bytes": int(torch.mps.current_allocated_memory()),
        "mps_driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
    }


def max_rss_bytes():
    # macOS reports ru_maxrss in bytes
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


EPOCH_FIELDS = [
    "epoch", "tau", "steps", "n_views", "task_ce", "gate_ce", "balance", "entropy", "rot_ce", "total",
    "train_stochastic_acc", "grad_norm_mean", "grad_norm_max", "epoch_seconds",
    "val_soft07_acc", "val_hard_acc", "val_gate_or_rot_acc", "mps_current_allocated_bytes",
    "mps_driver_allocated_bytes",
]


def train_run(model, arm, seed, train_set, cfg, device, out_dir, *, epochs=None, val_set=None,
              deadline=None, step_hook=None, inject_nonfinite=None):
    """Train one arm/seed with the frozen recipe.

    train_set: ViewSet already on `device`.
    deadline:  absolute time.perf_counter() value; exceeding it saves an INTERRUPTED checkpoint and raises.
    step_hook: optional callable(step, model) for technical diagnostics (overfit curve).
    inject_nonfinite: technical-test hook, dict(step=int, where='input'|'param'|'grad')
                      (intermediate-feature injection is tested with a forward hook).
    Returns a run summary dict. Raises NonFiniteError / CampaignInterrupted.
    """
    from .infer import evaluate_viewset  # local import avoids a cycle
    from .metrics import diag_accuracies

    tcfg = cfg["train"]
    epochs = int(epochs if epochs is not None else tcfg["epochs"])
    bs = int(tcfg["batch_size"])
    os.makedirs(out_dir, exist_ok=True)
    n_orig = len(train_set)
    n_views = n_orig * N_TRANSFORMS

    order = order_schedule(seed, n_views, epochs)
    noise = gumbel_schedule(seed, n_views, epochs, tcfg["gumbel_clamp"])
    sched_hash = schedule_hashes(order, noise)
    order_dev = order.to(device)
    noise_dev = noise.to(device)
    labels_dev = torch.as_tensor(train_set.labels, device=device)
    ids_cpu = torch.as_tensor(train_set.ids)

    model.to(device)
    model.train()
    params = [p for p in model.parameters()]
    names = [n for n, _ in model.named_parameters()]
    opt = torch.optim.Adam(params, lr=tcfg["lr"], betas=tuple(tcfg["adam_betas"]), eps=tcfg["adam_eps"],
                           weight_decay=tcfg["weight_decay"])
    init_hash = state_sha256({k: v for k, v in model.state_dict().items()})

    csv_path = os.path.join(out_dir, "epochs.csv")
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_f, fieldnames=EPOCH_FIELDS)
    writer.writeheader()
    csv_f.flush()

    global_step = 0
    peak_mem = {"mps_current_allocated_bytes": 0, "mps_driver_allocated_bytes": 0}
    _sync(device)
    t_run = time.perf_counter()
    try:
        for epoch in range(1, epochs + 1):
            tau = tau_for_epoch(epoch, epochs, tcfg["tau_start"], tcfg["tau_end"])
            t_ep = time.perf_counter()
            sums = {}
            correct_sum = torch.zeros((), device=device)
            gnorms = []
            n_steps = math.ceil(n_views / bs)
            for b in range(n_steps):
                if deadline is not None and time.perf_counter() > deadline:
                    _save_interrupt(out_dir, model, opt, arm, seed, epoch, b, global_step)
                    raise CampaignInterrupted(f"wall-clock cap reached during {arm} seed {seed} epoch {epoch} step {b}")
                pos = slice(b * bs, min((b + 1) * bs, n_views))
                vidx = order_dev[epoch - 1, pos]
                oidx = torch.div(vidx, N_TRANSFORMS, rounding_mode="floor")
                tidx = vidx - oidx * N_TRANSFORMS
                x = train_set.views[oidx, tidx]
                y = labels_dev[oidx]
                g = noise_dev[epoch - 1, pos]
                if inject_nonfinite and inject_nonfinite["step"] == global_step:
                    if inject_nonfinite["where"] == "input":
                        x = x.clone()
                        x[0, 0, 0, 0] = float("nan")
                    elif inject_nonfinite["where"] == "param":
                        with torch.no_grad():
                            params[0].view(-1)[0] = float("inf")

                # 1) forward + losses, validated BEFORE backward (named features in forward order)
                opt.zero_grad(set_to_none=True)  # a forward-stage failure checkpoint carries no stale grads
                out = model(x, collect=True)
                comps, fwd, train_logits = compute_losses(arm, out, y, tidx, g, tau, tcfg)
                named_fwd = [("input", x), ("gumbel_noise", g)] + out["features"] + fwd
                comp_vals = torch.stack([c.detach() for c in comps.values()])
                fwd_ok = torch.stack([_finite_flag([t for _, t in named_fwd]), torch.isfinite(comp_vals).all()]).all()
                host = torch.cat([fwd_ok.float().view(1), comp_vals.float()]).cpu()
                if not bool(host[0]):
                    bad = _first_bad(named_fwd + [(f"loss.{k}", v) for k, v in comps.items()])
                    _fail(out_dir, model, opt, arm, seed, epoch, b, global_step, tau, bad, comps, ids_cpu,
                          oidx, tidx, x, y, g, "forward/loss (before backward)")
                # training-mixture accuracy only after the forward tensors were validated
                correct = (train_logits.detach().argmax(dim=1) == y).sum()

                # 2) backward; gradients validated before clipping / optimizer
                comps["total"].backward()
                if inject_nonfinite and inject_nonfinite["step"] == global_step and inject_nonfinite["where"] == "grad":
                    params[-1].grad.view(-1)[0] = float("nan")
                grads = [p.grad for p in params if p.grad is not None]
                if not bool(_all_finite_flag(grads).cpu()):
                    bad = _first_bad([(f"grad.{n}", p.grad) for n, p in zip(names, params)])
                    _fail(out_dir, model, opt, arm, seed, epoch, b, global_step, tau, bad, comps, ids_cpu,
                          oidx, tidx, x, y, g, "gradients (before optimizer)")

                try:
                    gn = torch.nn.utils.clip_grad_norm_(params, tcfg["clip_norm"], error_if_nonfinite=True)
                except RuntimeError:  # finite grads whose total norm overflows
                    _fail(out_dir, model, opt, arm, seed, epoch, b, global_step, tau, "grad_total_norm", comps,
                          ids_cpu, oidx, tidx, x, y, g, "gradient clipping")
                opt.step()
                post = _all_finite_flag(params + _optimizer_state_tensors(opt))
                if not bool(post.cpu()):
                    named = [(f"param.{n}", p) for n, p in zip(names, params)]
                    named += [(f"adam.{i}", s) for i, s in enumerate(_optimizer_state_tensors(opt))]
                    bad = _first_bad(named)
                    _fail(out_dir, model, opt, arm, seed, epoch, b, global_step, tau, bad, comps, ids_cpu,
                          oidx, tidx, x, y, g, "post-update (params/optimizer state)")

                n_b = x.shape[0]
                for k, v in zip(comps.keys(), host[1:1 + len(comps)].tolist()):
                    sums[k] = sums.get(k, 0.0) + v * n_b  # sample-weighted epoch means
                correct_sum += correct
                gnorms.append(gn.detach())
                global_step += 1
                if step_hook is not None:
                    step_hook(global_step, model)
                    model.train()

            _sync(device)
            gn_all = torch.stack(gnorms).cpu()
            row = {
                "epoch": epoch, "tau": tau, "steps": n_steps, "n_views": n_views,
                "train_stochastic_acc": float(correct_sum.cpu()) / n_views,
                "grad_norm_mean": float(gn_all.mean()), "grad_norm_max": float(gn_all.max()),
                "epoch_seconds": time.perf_counter() - t_ep,
            }
            for k in ("task_ce", "gate_ce", "balance", "entropy", "rot_ce", "total"):
                row[k] = sums[k] / n_views if k in sums else ""
            if val_set is not None:
                try:
                    res = evaluate_viewset(model, val_set, device, cfg["eval"]["batch_size"],
                                           cfg["eval"]["primary_tau"], cfg["eval"]["secondary_tau"])
                except NonFiniteError as e:
                    info = {"status": "FAILED_NONFINITE", "arm": arm, "seed": seed, "epoch": epoch,
                            "global_step": global_step, "stage": "validation diagnostic evaluation",
                            "first_nonfinite_tensor": e.tensor_name, "view_range": getattr(e, "view_range", None)}
                    path = write_failure_checkpoint(os.path.join(out_dir, "failure"), model, opt, info)
                    raise NonFiniteError(str(e), checkpoint_path=path, tensor_name=e.tensor_name) from e
                d = diag_accuracies(arm, res, val_set.labels)
                row.update({"val_soft07_acc": d["soft"], "val_hard_acc": d["hard"], "val_gate_or_rot_acc": d["gate"]})
                model.train()
            mem = mps_memory(device)
            row.update(mem)
            for k in peak_mem:
                peak_mem[k] = max(peak_mem[k], mem.get(k, 0))
            writer.writerow(row)
            csv_f.flush()
        _sync(device)
        train_seconds = time.perf_counter() - t_run
    finally:
        csv_f.close()

    return {
        "arm": arm, "seed": seed, "epochs": epochs, "steps": global_step, "batch_size": bs,
        "n_train_originals": n_orig, "n_train_views": n_views,
        "train_seconds": train_seconds, "initial_state_sha256": init_hash,
        "final_state_sha256": state_sha256({k: v for k, v in model.state_dict().items()}),
        "schedule": sched_hash, "peak_sampled_memory": peak_mem, "max_rss_bytes": max_rss_bytes(),
        "optimizer": opt,
    }


def _fail(out_dir, model, opt, arm, seed, epoch, b, global_step, tau, bad, comps, ids_cpu, oidx, tidx, x, y, g, stage):
    oidx_cpu = oidx.detach().cpu()
    info = {
        "status": "FAILED_NONFINITE", "arm": arm, "seed": seed, "epoch": epoch, "step_in_epoch": b,
        "global_step": global_step, "tau": tau, "stage": stage, "first_nonfinite_tensor": bad,
        "detection_note": "first non-finite tensor in the checked order (input, noise, named features in forward "
                          "order, outputs, losses / grads / params+Adam state); not proof of the first computational cause",
        "loss_components": {k: float(v.detach().cpu()) for k, v in comps.items()},
        "sample_original_ids": ids_cpu[oidx_cpu].tolist(),
        "sample_transforms": tidx.detach().cpu().tolist(),
        "rng": {"streams": [f"order(seed={seed})", f"gumbel(seed={seed})"],
                "note": "schedules are precomputed from named streams; batch noise saved in checkpoint"},
    }
    path = write_failure_checkpoint(os.path.join(out_dir, "failure"), model, opt, info,
                                    batch={"x": x, "y": y, "t": tidx, "gumbel": g, "original_index": oidx})
    raise NonFiniteError(f"{arm} seed {seed}: first non-finite tensor '{bad}' at global step {global_step} ({stage})",
                         checkpoint_path=path, tensor_name=bad)


def _save_interrupt(out_dir, model, opt, arm, seed, epoch, b, global_step):
    info = {"status": "INTERRUPTED", "arm": arm, "seed": seed, "epoch": epoch, "step_in_epoch": b,
            "global_step": global_step}
    torch.save({"info": info, "model_state": _cpu_state(model.state_dict()), "optimizer_state": _opt_state_cpu(opt)},
               os.path.join(out_dir, "interrupted.pt"))
    with open(os.path.join(out_dir, "interrupted.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def save_final_checkpoint(path, model, opt, summary):
    meta = {k: v for k, v in summary.items() if k != "optimizer"}
    torch.save({"model_state": _cpu_state(model.state_dict()), "optimizer_state": _opt_state_cpu(opt), "summary": meta},
               path)
