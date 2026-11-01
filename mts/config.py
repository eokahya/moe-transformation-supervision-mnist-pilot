"""Single source of truth for the fixed pilot recipe.

Everything that can change a scientific outcome lives here and is hashed by the freeze
tool. Output locations are deliberately NOT part of the config.
"""
import copy
import hashlib
import json

PROJECT_NAME = "moe_transform_supervision"
PROTOCOL_ID = "PROTOCOL.txt incl. FINAL PRE-IMPLEMENTATION AMENDMENT 2026-11-01T07:38Z + docs/final_pro_amendment.txt"

ARMS = ("U", "S", "Cwide", "Baux", "Bplain", "Csmall")
MOE_ARMS = ("U", "S", "Cwide", "Csmall")          # gate + 4 expert logit vectors
INDEPENDENT_MOE_ARMS = ("U", "S")                 # four independent CNN experts
TIED_ARMS = ("Cwide", "Csmall")                   # shared h applied to rot90(x, -e)
SINGLE_ARMS = ("Baux", "Bplain")                  # one CNN, one class head
MATCHED_CONTROLS = ("Cwide", "Baux", "Bplain")    # total-parameter matched within 5% of S
PRIMARY_CONTRASTS = (("S", "U"), ("S", "Cwide"), ("S", "Baux"), ("S", "Bplain"))
SECONDARY_CONTRASTS = (("S", "Csmall"),)

N_TRANSFORMS = 4
N_EXPERTS = 4
N_CLASSES = 10

# Computed by hand (see README) and asserted at model construction.
EXPECTED_PARAMS = {
    "U": 182956,
    "S": 182956,
    "Cwide": 183177,
    "Baux": 182110,
    "Bplain": 181658,
    "Csmall": 121486,
}
EXPECTED_COMPONENT_PARAMS = {"gate": 100996, "expert": 20490}

_BASE = {
    "protocol_id": PROTOCOL_ID,
    "data": {
        "images_path": "/Users/emre/data/MNIST/raw/train-images-idx3-ubyte",
        "labels_path": "/Users/emre/data/MNIST/raw/train-labels-idx1-ubyte",
        "n_source": 60000,
        "split_seed": 20261101,
        "per_class": {"train": 300, "val": 100, "pilot": 200},
        "n_technical": 32,
        "technical_seed": 9001,
        "norm_mean": 0.1307,
        "norm_std": 0.3081,
        # transform t applies torch.rot90(x, k=t, dims=(-2, -1)) (counter-clockwise).
        "rot90_convention": "view_t = torch.rot90(x0, k=t, dims=(-2,-1)); C expert e = h(torch.rot90(x, k=-e))",
    },
    "train": {
        "seeds": [17, 29, 43],
        "epochs": 20,
        "batch_size": 128,
        "drop_last": False,
        "lr": 1e-3,
        "adam_betas": [0.9, 0.999],
        "adam_eps": 1e-8,
        "weight_decay": 0.0,
        "clip_norm": 1.0,
        "tau_start": 1.5,
        "tau_end": 0.7,
        "tau_schedule": "per-epoch linear: tau_e = tau_start + (tau_end - tau_start) * (e - 1) / (epochs - 1)",
        "balance_w": 0.1,
        "entropy_w": 0.01,
        "gate_ce_w": {"U": 0.0, "S": 1.0, "Cwide": 1.0, "Csmall": 1.0},
        "rot_ce_w": {"Baux": 1.0, "Bplain": 0.0},
        "gumbel_clamp": [1e-7, 1.0 - 1e-7],
        "arm_order_within_seed": list(ARMS),
        "seed_major": True,
    },
    "eval": {
        "primary_tau": 0.7,
        "secondary_tau": 1.0,
        "batch_size": 500,
        "latency_batch": 128,
        "latency_warmup": 10,
        "latency_repeats": 50,
    },
    "runtime": {
        "device": "mps",
        "torch_threads": 2,
        "num_workers": 0,
        "train_wallclock_cap_s": 3600.0,
        # Safety net for the MPS allocator (fraction of recommendedMaxWorkingSetSize
        # chosen at run time so that the cap is about this many bytes).
        "mps_memory_cap_bytes": 4 * 1024 ** 3,
    },
    "analysis": {
        "bootstrap_n": 10000,
        "bootstrap_seed": 20261102,
        "ci_level": 0.95,
        "go_min_s_minus_u_pp": 0.5,
        "go_min_s_minus_control_pp": 1.0,
        "go_min_s_minus_envelope_pp": 1.0,
        "no_support_ci_upper_below_pp": 1.0,
        # Bonferroni over the 3 prespecified matched controls: one-sided upper percentile 1 - 0.05/3.
        "no_support_alpha": 0.05,
        "no_support_n_controls": 3,
        "mismatch_delta_h_min_pp": 1.0,
        "mismatch_delta_s_max_pp": 0.25,
    },
    "technical": {
        "overfit_max_updates": 1000,
        "overfit_target_acc": 0.99,
        "overfit_eval_every": 10,
        # CPU vs MPS forward agreement (predeclared, see IMPLEMENTATION_REPORT).
        "cpu_mps_atol": 1e-4,
        "cpu_mps_rtol": 1e-4,
        "relabel_tol": 1e-5,
    },
}


def scientific_config():
    cfg = copy.deepcopy(_BASE)
    cfg["mode"] = "scientific"
    return cfg


def technical_smoke_config():
    """Same recipe, technical-only data, one technical seed, two epochs, small cap."""
    cfg = copy.deepcopy(_BASE)
    cfg["mode"] = "technical_smoke"
    cfg["train"]["seeds"] = [cfg["data"]["technical_seed"]]
    cfg["train"]["epochs"] = 2
    cfg["train"]["batch_size"] = 24  # 16 originals x 4 views = 64 -> batches 24, 24, 16 (unequal last batch)
    cfg["eval"]["batch_size"] = 12
    cfg["eval"]["latency_warmup"] = 2
    cfg["eval"]["latency_repeats"] = 5
    cfg["analysis"]["bootstrap_n"] = 2000
    cfg["runtime"]["train_wallclock_cap_s"] = 600.0
    return cfg


def config_hash(cfg):
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
