"""Technical-only checks on real hardware: data/split audit, CPU-MPS agreement, 32-original overfit,
runtime benchmark and an end-to-end smoke of the freeze -> campaign -> analysis path.

Never touches scientific validation/pilot images or trains scientific seeds.
"""
import json
import os
import time

import numpy as np
import torch

from .config import ARMS, EXPECTED_PARAMS, N_TRANSFORMS, scientific_config, technical_smoke_config
from .data import DataProvider, ViewSet
from .infer import evaluate_viewset, measure_latency
from .metrics import accuracy, device_correctness
from .models import build_model, count_params
from .train import mix_logits, train_run


def _json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def data_audit(provider):
    s = provider.split
    labels = provider._labels
    out = {"file_sha256": provider.file_hashes, "split_sha256": provider.split_hashes,
           "counts": {k: int(len(v)) for k, v in s.items()},
           "per_class": {k: np.bincount(labels[v], minlength=10).tolist() for k, v in s.items()}}
    sets = {k: set(v.tolist()) for k, v in s.items()}
    out["pairwise_disjoint"] = all(not (sets[a] & sets[b]) for a in sets for b in sets if a < b)
    out["ok"] = (out["pairwise_disjoint"] and out["per_class"]["train"] == [300] * 10
                 and out["per_class"]["val"] == [100] * 10 and out["per_class"]["pilot"] == [200] * 10
                 and out["counts"]["technical"] == 32)
    return out


@torch.no_grad()
def cpu_mps_agreement(model, x, atol, rtol):
    """Forward the same weights on CPU and MPS; tolerance |a-b| <= atol + rtol*|cpu| elementwise."""
    model = model.to("cpu").eval()
    ref = model(x)
    model.to("mps")
    got = {k: v.cpu() for k, v in model(x.to("mps")).items()}
    model.to("cpu")
    rep = {}
    ok = True
    for k, v in ref.items():
        diff = (got[k] - v).abs()
        bound = atol + rtol * v.abs()
        rep[k] = {"max_abs_diff": float(diff.max()), "max_abs_value": float(v.abs().max()),
                  "within_tol": bool((diff <= bound).all())}
        ok &= rep[k]["within_tol"]
    if "gate_logits" in ref:
        q_ref = torch.softmax(ref["gate_logits"] / 0.7, 1)
        q_got = torch.softmax(got["gate_logits"] / 0.7, 1)
        m_ref, m_got = mix_logits(ref["expert_logits"], q_ref), mix_logits(got["expert_logits"], q_got)
        d = (m_got - m_ref).abs()
        rep["soft07_logits"] = {"max_abs_diff": float(d.max()), "within_tol": bool((d <= atol + rtol * m_ref.abs()).all())}
        rep["soft07_argmax_agree"] = float((m_ref.argmax(1) == m_got.argmax(1)).float().mean())
        ok &= rep["soft07_logits"]["within_tol"]
    rep["ok"] = bool(ok)
    return rep


def overfit_arm(arm, seed, tech, cfg, device, out_dir):
    """Same recipe on 32 technical originals x 4 views (one batch of 128 per update), <=1000 updates."""
    tc = cfg["technical"]
    n_up = tc["overfit_max_updates"]
    curve = []
    labels = tech.labels

    def hook(step, model):
        if step % tc["overfit_eval_every"] == 0 or step == n_up:
            res = evaluate_viewset(model, tech, device, 128, cfg["eval"]["primary_tau"])
            curve.append({"update": step, "det_soft07": accuracy(device_correctness(res, labels, "soft07")),
                          "det_hard": accuracy(device_correctness(res, labels, "hard"))})

    model = build_model(arm, seed)
    t0 = time.perf_counter()
    summary = train_run(model, arm, seed, tech, cfg, device, out_dir, epochs=n_up, step_hook=hook)
    secs = time.perf_counter() - t0
    summary.pop("optimizer")
    with open(os.path.join(out_dir, "epochs.csv"), encoding="utf-8") as f:
        import csv
        stoch = [float(r["train_stochastic_acc"]) for r in csv.DictReader(f)]
    first = next((c["update"] for c in curve if c["det_soft07"] >= tc["overfit_target_acc"]), None)
    first_stoch = next((i + 1 for i, a in enumerate(stoch) if a >= tc["overfit_target_acc"]), None)
    return model, {
        "arm": arm, "seed": seed, "updates": summary["steps"], "seconds": secs,
        "first_update_det_soft07_ge_target": first,
        "first_update_stochastic_train_ge_target": first_stoch,
        "final_det_soft07": curve[-1]["det_soft07"], "final_det_hard": curve[-1]["det_hard"],
        "final_stochastic_train_acc": stoch[-1],
        "pass": first is not None and first <= n_up,
        "metric_note": "det_soft07: deterministic softmax(gate/0.7) logit mixture on all 128 training views, "
                       "eval mode; stochastic: Gumbel training-mixture accuracy of that update's batch",
        "curve": curve,
    }


def replicated_viewset(tech, n_orig, name):
    reps = int(np.ceil(n_orig / len(tech)))
    idx = np.tile(np.arange(len(tech)), reps)[:n_orig]
    return ViewSet(name, tech.ids[idx], tech.labels[idx], tech.views[torch.as_tensor(idx)].contiguous())


def benchmark(tech_cpu, cfg, device, out_dir):
    """Time two epochs per arm at the scientific shape (3000 train / 1000 val originals) using REPLICATED
    technical originals only; extrapolate the 18-run campaign."""
    pc = cfg["data"]["per_class"]
    train = replicated_viewset(tech_cpu, pc["train"] * 10, "technical_replicated_train").to(device)
    val = replicated_viewset(tech_cpu, pc["val"] * 10, "technical_replicated_val").to(device)
    lat_x = tech_cpu.views.reshape(-1, 1, 28, 28)[:128]
    rows = {}
    for arm in ARMS:
        model = build_model(arm, cfg["data"]["technical_seed"])
        d = os.path.join(out_dir, arm)
        summary = train_run(model, arm, cfg["data"]["technical_seed"], train, cfg, device, d, epochs=2, val_set=val)
        opt = summary.pop("optimizer")
        import csv
        with open(os.path.join(d, "epochs.csv"), encoding="utf-8") as f:
            ep = list(csv.DictReader(f))
        t_final = time.perf_counter()
        torch.save({"m": model.state_dict(), "o": opt.state_dict()}, os.path.join(d, "ckpt_timing.pt"))
        evaluate_viewset(model, val, device, cfg["eval"]["batch_size"])
        lat = measure_latency(model, lat_x, device, cfg["eval"]["latency_warmup"], cfg["eval"]["latency_repeats"])
        overhead = time.perf_counter() - t_final
        e1, e2 = float(ep[0]["epoch_seconds"]), float(ep[1]["epoch_seconds"])
        est = e1 + (cfg["train"]["epochs"] - 1) * e2 + overhead
        rows[arm] = {"epoch1_s": e1, "epoch2_s": e2, "steps_per_epoch": int(ep[0]["steps"]),
                     "ms_per_step_epoch2_incl_val": 1e3 * e2 / int(ep[0]["steps"]),
                     "post_run_overhead_s": overhead, "estimated_run_s": est, "latency": lat,
                     "peak_sampled_memory": summary["peak_sampled_memory"], "max_rss_bytes": summary["max_rss_bytes"]}
        del model, opt
        torch.mps.empty_cache()
    per_seed = sum(r["estimated_run_s"] for r in rows.values())
    n_seeds = len(cfg["train"]["seeds"])
    return {"data": "technical originals replicated to 3000 train / 1000 val (timing only, not scientific)",
            "per_arm": rows, "estimated_seed_s": per_seed, "estimated_campaign_s": per_seed * n_seeds,
            "cap_s": cfg["runtime"]["train_wallclock_cap_s"],
            "fraction_of_cap": per_seed * n_seeds / cfg["runtime"]["train_wallclock_cap_s"]}


def run_technical(project_root, out_dir, skip=()):
    from .campaign import setup_runtime
    from .freeze import create_freeze, verify_freeze
    from .campaign import run_campaign, authorize_pilot_access
    from .analysis import analyze
    from .data import PhaseError

    if os.path.exists(out_dir):
        raise FileExistsError(f"technical output directory exists: {out_dir}")
    os.makedirs(out_dir)
    cfg = scientific_config()
    device, runtime = setup_runtime(cfg, require_mps=True)
    report = {"runtime": runtime, "torch": torch.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    provider = DataProvider(cfg)
    report["data_audit"] = data_audit(provider)
    tech_cpu = provider.technical_views()
    report["param_counts"] = {a: {"computed": count_params(build_model(a, 9001)), "expected": EXPECTED_PARAMS[a],
                                  "rel_to_S": count_params(build_model(a, 9001)) / EXPECTED_PARAMS["S"] - 1}
                              for a in ARMS}
    x = tech_cpu.views.reshape(-1, 1, 28, 28)
    tc = cfg["technical"]
    report["cpu_mps_init"] = {a: cpu_mps_agreement(build_model(a, 9001), x, tc["cpu_mps_atol"], tc["cpu_mps_rtol"])
                              for a in ARMS}
    _json(os.path.join(out_dir, "technical_report.json"), report)

    if "overfit" not in skip:
        tech = tech_cpu.to(device)
        report["overfit"] = {}
        report["cpu_mps_trained"] = {}
        for arm in ARMS:
            model, res = overfit_arm(arm, cfg["data"]["technical_seed"], tech, cfg, device,
                                     os.path.join(out_dir, "overfit", arm))
            report["overfit"][arm] = res
            report["cpu_mps_trained"][arm] = cpu_mps_agreement(model, x, tc["cpu_mps_atol"], tc["cpu_mps_rtol"])
            print(f"[overfit] {arm}: pass={res['pass']} first_det_soft>=0.99 at update "
                  f"{res['first_update_det_soft07_ge_target']} final det_soft={res['final_det_soft07']:.4f} "
                  f"({res['seconds']:.1f}s)", flush=True)
            _json(os.path.join(out_dir, "technical_report.json"), report)
        _overfit_plot(report["overfit"], os.path.join(out_dir, "overfit_curves.png"))

    if "benchmark" not in skip:
        report["benchmark"] = benchmark(tech_cpu, cfg, device, os.path.join(out_dir, "benchmark"))
        print(f"[benchmark] estimated campaign {report['benchmark']['estimated_campaign_s']:.0f}s "
              f"({100 * report['benchmark']['fraction_of_cap']:.0f}% of cap)", flush=True)
        _json(os.path.join(out_dir, "technical_report.json"), report)

    if "smoke" not in skip:
        smoke_dir = os.path.join(out_dir, "smoke")
        os.makedirs(smoke_dir)
        manifest_path = os.path.join(smoke_dir, "freeze_manifest.json")
        run_dir = os.path.join(smoke_dir, "run")
        create_freeze(project_root, "technical_smoke", manifest_path, run_dir)
        manifest = verify_freeze(manifest_path, project_root)
        smoke = {}
        try:
            authorize_pilot_access(run_dir)
            smoke["phase_guard_before_training"] = "NOT BLOCKED (failure)"
        except PhaseError as e:
            smoke["phase_guard_before_training"] = f"blocked: {e}"
        t0 = time.perf_counter()
        status = run_campaign(manifest, run_dir)
        smoke["campaign_seconds"] = time.perf_counter() - t0
        smoke["run_status"] = {k: v["status"] for k, v in status["runs"].items()}
        smoke["pilot_evaluated"] = status["pilot_evaluated"]
        try:
            authorize_pilot_access(run_dir)
            smoke["phase_guard_second_pilot_eval"] = "NOT BLOCKED (failure)"
        except PhaseError as e:
            smoke["phase_guard_second_pilot_eval"] = f"blocked: {e}"
        res = analyze(run_dir)
        smoke["decision"] = res["decision"]["label"]
        smoke["ok"] = (status["training_complete"] and status["pilot_evaluated"] is True
                       and smoke["phase_guard_before_training"].startswith("blocked")
                       and smoke["phase_guard_second_pilot_eval"].startswith("blocked"))
        report["smoke"] = smoke
        print(f"[smoke] ok={smoke['ok']} {smoke['campaign_seconds']:.1f}s", flush=True)

    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _json(os.path.join(out_dir, "technical_report.json"), report)
    return report


def _overfit_plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, r in results.items():
        ax.plot([c["update"] for c in r["curve"]], [100 * c["det_soft07"] for c in r["curve"]], label=arm)
    ax.axhline(99, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("update")
    ax.set_ylabel("det. soft0.7 train acc (%)")
    ax.set_title("Technical overfit: 32 originals x 4 views (technical seed 9001)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
