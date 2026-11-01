"""Seed-major 18-run campaign, phase guard, and the single pilot evaluation."""
import datetime
import json
import os
import time
import traceback

import numpy as np
import torch

from .config import ARMS
from .data import DataProvider, PhaseError, PilotAccessToken
from .freeze import FreezeError, _sha256, verify_data_against_freeze
from .infer import NonFiniteEvalError, evaluate_viewset, measure_latency
from .models import build_model, count_params, identity_hashes
from .rng import state_sha256
from .train import CampaignInterrupted, NonFiniteError, max_rss_bytes, save_final_checkpoint, train_run

COMPLETE = "COMPLETE"


def run_key(seed, arm):
    return f"seed{seed}_{arm}"


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def setup_runtime(cfg, require_mps=True):
    rt = cfg["runtime"]
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("", "0"):
        raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK is set; refusing silent CPU fallback")
    torch.set_num_threads(rt["torch_threads"])
    try:
        torch.set_num_interop_threads(rt["torch_threads"])
    except RuntimeError:
        pass  # can only be set once per process; recorded below
    if not torch.backends.mps.is_available():
        if require_mps:
            raise RuntimeError("MPS device not available; scientific runs require MPS (no silent CPU fallback)")
        device = torch.device("cpu")
        frac = None
    else:
        device = torch.device("mps")
        frac = min(1.0, rt["mps_memory_cap_bytes"] / torch.mps.recommended_max_memory())
        torch.mps.set_per_process_memory_fraction(frac)
    return device, {
        "device": str(device), "torch_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(), "num_workers": rt["num_workers"],
        "mps_memory_fraction": frac,
        "mps_recommended_max_bytes": int(torch.mps.recommended_max_memory()) if device.type == "mps" else None,
    }


def expected_runs(cfg):
    return [(seed, arm) for seed in cfg["train"]["seeds"] for arm in cfg["train"]["arm_order_within_seed"]]


def run_campaign(manifest, out_dir, provider=None, require_mps=True):
    """Train every run (seed-major), then evaluate the pilot set exactly once if all runs completed."""
    cfg = manifest["config"]
    out_dir = os.path.abspath(out_dir)
    if out_dir != manifest["output_dir"]:
        raise FreezeError(f"output dir {out_dir} differs from frozen {manifest['output_dir']}")
    if os.path.exists(out_dir):
        raise FreezeError(f"output directory already exists (no silent overwrite/resume): {out_dir}")
    assert tuple(cfg["train"]["arm_order_within_seed"]) == ARMS
    device, runtime = setup_runtime(cfg, require_mps=require_mps)
    os.makedirs(os.path.join(out_dir, "runs"))
    write_json(os.path.join(out_dir, "freeze_manifest.json"), manifest)

    provider = provider or DataProvider(cfg)
    verify_data_against_freeze(manifest, provider)
    train_set = provider.train_views().to(device)
    val_set = provider.val_views().to(device)
    lat_x = provider.technical_views().views.reshape(-1, 1, 28, 28)[: cfg["eval"]["latency_batch"]]

    status = {
        "mode": cfg["mode"], "freeze_manifest_sha256": manifest.get("_manifest_sha256"),
        "started_utc": now_utc(), "runtime": runtime, "cap_s": cfg["runtime"]["train_wallclock_cap_s"],
        "runs": {run_key(s, a): {"status": "NOT_STARTED", "seed": s, "arm": a} for s, a in expected_runs(cfg)},
        "training_complete": False, "pilot_evaluated": False,
        "role_counts": {k: int(len(v)) for k, v in provider.role_ids.items()},
    }
    status_path = os.path.join(out_dir, "campaign_status.json")
    write_json(status_path, status)

    t0 = time.perf_counter()
    deadline = t0 + cfg["runtime"]["train_wallclock_cap_s"]
    interrupted = False
    for seed, arm in expected_runs(cfg):
        key = run_key(seed, arm)
        if not interrupted and time.perf_counter() > deadline:
            interrupted = True
        if interrupted:
            status["runs"][key]["status"] = "NOT_STARTED_CAP_REACHED"
            continue
        run_dir = os.path.join(out_dir, "runs", key)
        os.makedirs(run_dir)
        model = build_model(arm, seed)
        rec = status["runs"][key]
        rec.update({"status": "RUNNING", "started_utc": now_utc(), "total_params": count_params(model),
                    "experts_executed_per_input": model.experts_executed, "init_hashes": identity_hashes(model)})
        write_json(status_path, status)
        try:
            summary = train_run(model, arm, seed, train_set, cfg, device, run_dir, val_set=val_set, deadline=deadline)
            opt = summary.pop("optimizer")
            ckpt = os.path.join(run_dir, "final.pt")
            save_final_checkpoint(ckpt, model, opt, summary)
            try:
                val_res = evaluate_viewset(model, val_set, device, cfg["eval"]["batch_size"],
                                           cfg["eval"]["primary_tau"], cfg["eval"]["secondary_tau"])
            except NonFiniteEvalError as e:
                rec["final_checkpoint_sha256"] = _sha256(ckpt)  # checkpoint of the failing model is kept
                write_json(os.path.join(run_dir, "final_eval_failure.json"),
                           {"tensor": e.tensor_name, "view_range": e.view_range, "error": str(e)})
                raise NonFiniteError(str(e), checkpoint_path=ckpt, tensor_name=e.tensor_name) from e
            np.savez_compressed(os.path.join(run_dir, "val_outputs.npz"), ids=val_set.ids, labels=val_set.labels,
                                **val_res)
            latency = measure_latency(model, lat_x, device, cfg["eval"]["latency_warmup"], cfg["eval"]["latency_repeats"])
            rec.update({"status": COMPLETE, "finished_utc": now_utc(), "summary": summary,
                        "final_checkpoint_sha256": _sha256(ckpt), "latency": latency})
            write_json(os.path.join(run_dir, "run_manifest.json"), rec)
        except NonFiniteError as e:
            rec.update({"status": "FAILED_NONFINITE", "error": str(e), "first_nonfinite_tensor": e.tensor_name,
                        "failure_checkpoint": e.checkpoint_path})
        except CampaignInterrupted as e:
            rec.update({"status": "INTERRUPTED", "error": str(e)})
            interrupted = True
        except Exception as e:  # preserved as a failed run, never silently retried
            rec.update({"status": "FAILED_ERROR", "error": repr(e), "traceback": traceback.format_exc()})
        finally:
            rec["elapsed_campaign_s"] = time.perf_counter() - t0
            write_json(status_path, status)
            del model
            if device.type == "mps":
                torch.mps.empty_cache()

    # The cap covers the full training path (training steps, validation diagnostics, checkpoints, latency).
    status["train_wallclock_s"] = time.perf_counter() - t0
    status["cap_exceeded"] = status["train_wallclock_s"] > cfg["runtime"]["train_wallclock_cap_s"]
    status["max_rss_bytes"] = max_rss_bytes()
    status["training_complete"] = (all(r["status"] == COMPLETE for r in status["runs"].values())
                                   and not status["cap_exceeded"])
    status["finished_training_utc"] = now_utc()
    write_json(status_path, status)

    if status["training_complete"]:
        evaluate_pilot_once(out_dir, provider, device)
    else:
        status["pilot_note"] = "pilot evaluation NOT performed: campaign incomplete or failed (INVALID_OR_INCOMPLETE)"
        write_json(status_path, status)
    return read_json(status_path)


def authorize_pilot_access(out_dir):
    """Phase guard: pilot data only after every expected run finished with a verified final checkpoint."""
    status_path = os.path.join(out_dir, "campaign_status.json")
    if not os.path.exists(status_path):
        raise PhaseError("no campaign status; training has not run")
    status = read_json(status_path)
    manifest = read_json(os.path.join(out_dir, "freeze_manifest.json"))
    keys = [run_key(s, a) for s, a in expected_runs(manifest["config"])]
    bad = [k for k in keys if status["runs"].get(k, {}).get("status") != COMPLETE]
    if bad or not status.get("training_complete") or status.get("cap_exceeded"):
        raise PhaseError(f"pilot access refused; runs not complete: {bad}")
    for k in keys:
        ckpt = os.path.join(out_dir, "runs", k, "final.pt")
        if not os.path.exists(ckpt) or _sha256(ckpt) != status["runs"][k]["final_checkpoint_sha256"]:
            raise PhaseError(f"pilot access refused; final checkpoint missing or changed: {k}")
    if status.get("pilot_evaluated") or os.path.exists(os.path.join(out_dir, "pilot")):
        raise PhaseError("pilot set already evaluated once; refusing re-evaluation")
    return PilotAccessToken(out_dir, keys, _issuer="campaign.authorize_pilot_access")


def evaluate_pilot_once(out_dir, provider, device):
    token = authorize_pilot_access(out_dir)
    status_path = os.path.join(out_dir, "campaign_status.json")
    status = read_json(status_path)
    cfg = read_json(os.path.join(out_dir, "freeze_manifest.json"))["config"]
    pilot_dir = os.path.join(out_dir, "pilot")
    os.makedirs(pilot_dir)  # exist_ok=False: evaluate once
    pilot = provider.pilot_views(token).to(device)
    files = {}
    try:
        for key in token.verified_runs:
            rec = status["runs"][key]
            model = build_model(rec["arm"], rec["seed"])
            ck = torch.load(os.path.join(out_dir, "runs", key, "final.pt"), map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state"])
            if state_sha256(dict(model.state_dict())) != rec["summary"]["final_state_sha256"]:
                raise PhaseError(f"{key}: loaded state hash differs from training record")
            model.to(device)
            try:
                res = evaluate_viewset(model, pilot, device, cfg["eval"]["batch_size"],
                                       cfg["eval"]["primary_tau"], cfg["eval"]["secondary_tau"])
            except NonFiniteEvalError as e:  # categorical failure; nothing is scored for this run
                files[key] = {"all_finite": False, "tensor": e.tensor_name, "view_range": e.view_range}
                continue
            path = os.path.join(pilot_dir, f"{key}.npz")
            np.savez_compressed(path, ids=pilot.ids, labels=pilot.labels, **res)
            files[key] = {"sha256": _sha256(path), "all_finite": True}
            del model
    except Exception:
        status["pilot_evaluated"] = "FAILED"
        status["pilot_error"] = traceback.format_exc()
        write_json(status_path, status)
        raise
    write_json(os.path.join(pilot_dir, "pilot_manifest.json"),
               {"evaluated_utc": now_utc(), "n_originals": int(len(pilot.ids)), "files": files})
    status["pilot_evaluated"] = True
    status["pilot_all_finite"] = all(v["all_finite"] for v in files.values())
    write_json(status_path, status)
