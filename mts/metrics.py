"""Metrics from stored per-view outputs.

Primary and secondary accuracies (soft tau=0.7, soft tau=1, hard) use the FP32 predictions the
model produced on the device (pred_* arrays). An independent float64 NumPy reconstruction from the
stored FP32 logits is reported as a numerical audit, with mismatch counts. Diagnostics that need
counterfactual mixtures (derangements, expert-by-transform CE) are float64 reconstructions and are
labelled as such.

Units: functions return FRACTIONS in [0, 1] unless the name ends in `_pp` (percentage points).
"""
import itertools

import numpy as np

from .config import MATCHED_CONTROLS, N_EXPERTS, N_TRANSFORMS

PERMUTATIONS_4 = tuple(itertools.permutations(range(N_EXPERTS)))           # 24, lexicographic
DERANGEMENTS_4 = tuple(p for p in PERMUTATIONS_4 if all(p[i] != i for i in range(N_EXPERTS)))  # 9
IDENTITY = tuple(range(N_EXPERTS))


def softmax(z, axis=-1):
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=axis, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(z, axis=-1):
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=axis, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=axis, keepdims=True))


def moe_logits(gate, expert, mode, tau=0.7, perm=IDENTITY):
    """Deterministic MoE output logits.

    gate (..., E), expert (..., E, C). mode 'soft' -> sum_e softmax(gate/tau)_e * l_{perm[e]};
    'hard' -> l_{perm[argmax gate]} (dense execution; selection after all experts ran).
    perm relabels which expert's logits each gate channel receives (derangement tests).
    """
    expert = np.asarray(expert, dtype=np.float64)[..., list(perm), :]
    if mode == "soft":
        q = softmax(np.asarray(gate, dtype=np.float64) / tau, axis=-1)
        return (q[..., None] * expert).sum(axis=-2)
    if mode == "hard":
        k = np.asarray(gate).argmax(axis=-1)
        return np.take_along_axis(expert, k[..., None, None], axis=-2)[..., 0, :]
    raise ValueError(mode)


def output_logits(res, mode, tau=0.7, perm=IDENTITY):
    if "gate_logits" in res:
        return moe_logits(res["gate_logits"], res["expert_logits"], mode, tau, perm)
    return np.asarray(res["class_logits"], dtype=np.float64)


def correctness(res, labels, mode, tau=0.7, perm=IDENTITY):
    """Bool (N_orig, 4): is the view's prediction equal to the source label."""
    pred = output_logits(res, mode, tau, perm).argmax(axis=-1)
    return pred == np.asarray(labels)[:, None]


DEVICE_PRED_KEYS = {"soft07": "pred_soft07", "soft10": "pred_soft10", "hard": "pred_hard"}


def device_correctness(res, labels, kind):
    """Bool (N_orig, 4) from the FP32 device predictions; kind in soft07 | soft10 | hard."""
    return np.asarray(res[DEVICE_PRED_KEYS[kind]]) == np.asarray(labels)[:, None]


def accuracy(correct):
    """Sample-weighted accuracy (fraction) over every (original, transform) view."""
    c = np.asarray(correct)
    return float(c.sum() / c.size)


def fit_channel_mapping(gate):
    """Hungarian-equivalent exhaustive search over the 24 bijections transform t -> gate channel sigma[t].

    gate (N, 4, E) logits; view axis 1 is the true transform. Maximises agreement count of
    argmax(gate) with sigma[t]; ties broken by lexicographic permutation order.
    """
    am = np.asarray(gate).argmax(axis=-1)          # (N, 4)
    conf = np.zeros((N_TRANSFORMS, N_EXPERTS), dtype=np.int64)
    for t in range(N_TRANSFORMS):
        conf[t] = np.bincount(am[:, t], minlength=N_EXPERTS)
    scores = [sum(conf[t, p[t]] for t in range(N_TRANSFORMS)) for p in PERMUTATIONS_4]
    best = int(np.argmax(scores))
    return PERMUTATIONS_4[best], int(scores[best]), conf


def gate_accuracy(gate, mapping=IDENTITY):
    am = np.asarray(gate).argmax(axis=-1)
    target = np.array(mapping)[np.arange(N_TRANSFORMS)][None, :]
    return float((am == target).mean())


def usage(gate, tau=0.7):
    gate = np.asarray(gate, dtype=np.float64)
    am = gate.argmax(axis=-1)
    q = softmax(gate / tau, axis=-1)
    hard = np.stack([np.bincount(am[:, t], minlength=N_EXPERTS) / am.shape[0] for t in range(N_TRANSFORMS)])
    return {
        "hard_overall": (np.bincount(am.ravel(), minlength=N_EXPERTS) / am.size).tolist(),
        "soft_overall": q.reshape(-1, N_EXPERTS).mean(axis=0).tolist(),
        "hard_by_transform": hard.tolist(),                 # rows t, cols expert
        "soft_by_transform": q.mean(axis=0).tolist(),
    }


def expert_transform_matrix(expert, labels):
    """acc[t, e] and mean CE[t, e] of expert e's logits on views with transform t."""
    expert = np.asarray(expert, dtype=np.float64)        # (N, 4, E, C)
    labels = np.asarray(labels)
    lsm = log_softmax(expert, axis=-1)
    ce = -np.take_along_axis(lsm, labels[:, None, None, None], axis=-1)[..., 0]   # (N, 4, E)
    acc = expert.argmax(axis=-1) == labels[:, None, None]
    return acc.mean(axis=0).tolist(), ce.mean(axis=0).tolist()


def true_route_accuracy(expert, labels, mapping=IDENTITY):
    """Accuracy when view t is classified by expert mapping[t] (diagnostic, not an upper bound)."""
    expert = np.asarray(expert)
    idx = np.array(mapping)
    sel = expert[:, np.arange(N_TRANSFORMS), idx]       # (N, 4, C)
    return float((sel.argmax(axis=-1) == np.asarray(labels)[:, None]).mean())


def derangement_drops(res, labels, tau=0.7):
    base_h = accuracy(correctness(res, labels, "hard", tau))
    base_s = accuracy(correctness(res, labels, "soft", tau))
    rows = []
    for p in DERANGEMENTS_4:
        h = accuracy(correctness(res, labels, "hard", tau, p))
        s = accuracy(correctness(res, labels, "soft", tau, p))
        rows.append({"perm": list(p), "hard_acc": h, "soft_acc": s,
                     "hard_drop_pp": 100 * (base_h - h), "soft_drop_pp": 100 * (base_s - s)})
    return {"identity_hard_acc": base_h, "identity_soft_acc": base_s, "derangements": rows,
            "mean_hard_drop_pp": float(np.mean([r["hard_drop_pp"] for r in rows])),
            "mean_soft_drop_pp": float(np.mean([r["soft_drop_pp"] for r in rows]))}


def diag_accuracies(arm, res, labels):
    """Light per-epoch validation diagnostics (fractions). U gate uses its best channel bijection."""
    out = {"soft": accuracy(device_correctness(res, labels, "soft07")),
           "hard": accuracy(device_correctness(res, labels, "hard")), "gate": ""}
    if "gate_logits" in res:
        mapping = fit_channel_mapping(res["gate_logits"])[0] if arm == "U" else IDENTITY
        out["gate"] = gate_accuracy(res["gate_logits"], mapping)
    elif "rot_logits" in res:
        out["gate"] = gate_accuracy(res["rot_logits"])
    return out


def run_metrics(arm, res, labels, tau_primary=0.7, tau_secondary=1.0, u_mapping=None):
    """All prespecified per-run metrics for one split. Fractions unless *_pp."""
    labels = np.asarray(labels)
    c_soft = device_correctness(res, labels, "soft07")
    c_soft1 = device_correctness(res, labels, "soft10")
    c_hard = device_correctness(res, labels, "hard")
    a_soft = correctness(res, labels, "soft", tau_primary)
    a_soft1 = correctness(res, labels, "soft", tau_secondary)
    a_hard = correctness(res, labels, "hard", tau_primary)
    m = {
        "predictor": "FP32 device predictions (primary); float64 reconstruction reported as audit only",
        "units": "fraction (0-1) unless suffixed _pp",
        "n_originals": int(len(labels)), "n_views": int(c_soft.size),
        "soft07_acc": accuracy(c_soft), "soft10_acc": accuracy(c_soft1), "hard_acc": accuracy(c_hard),
        "soft07_acc_by_transform": c_soft.mean(axis=0).tolist(),
        "hard_acc_by_transform": c_hard.mean(axis=0).tolist(),
        "per_original_soft07_correct": c_soft.sum(axis=1).astype(int).tolist(),
        "per_original_hard_correct": c_hard.sum(axis=1).astype(int).tolist(),
    }
    m["float64_audit"] = {
        "soft07_acc": accuracy(a_soft), "soft10_acc": accuracy(a_soft1), "hard_acc": accuracy(a_hard),
        "soft07_pred_mismatches": int((res["pred_soft07"] != output_logits(res, "soft", tau_primary).argmax(-1)).sum()),
        "soft10_pred_mismatches": int((res["pred_soft10"] != output_logits(res, "soft", tau_secondary).argmax(-1)).sum()),
        "hard_pred_mismatches": int((res["pred_hard"] != output_logits(res, "hard", tau_primary).argmax(-1)).sum()),
    }
    if "gate_logits" in res:
        gate, expert = res["gate_logits"], res["expert_logits"]
        mapping = IDENTITY if arm != "U" else tuple(u_mapping)
        m["gate_mapping_transform_to_channel"] = list(mapping)
        m["gate_mapping_source"] = "identity (supervised)" if arm != "U" else "fitted on validation only, applied unchanged"
        m["gate_acc"] = gate_accuracy(gate, mapping)
        m["usage"] = usage(gate, tau_primary)
        acc_m, ce_m = expert_transform_matrix(expert, labels)
        m["expert_by_transform_acc"] = acc_m
        m["expert_by_transform_ce"] = ce_m
        m["true_route_acc"] = true_route_accuracy(expert, labels, mapping)
        m["true_route_note"] = "oracle-label route diagnostic, NOT an upper bound" + (
            "; U uses the validation-fitted channel mapping" if arm == "U" else "")
        m["derangements"] = derangement_drops(res, labels, tau_primary)
        m["derangements"]["note"] = "float64 reconstruction from stored FP32 logits; gate fixed, experts relabelled"
    elif "rot_logits" in res:
        m["gate_acc"] = gate_accuracy(res["rot_logits"])
        m["gate_acc_source"] = "rotation head argmax"
    return m


# ---------------------------------------------------------------- cluster bootstrap

def bootstrap_indices(n, n_boot, seed, chunk=1000):
    """Yields (start, idx[m, n]) resamples of original positions; shared across arms, seeds, views."""
    rng = np.random.default_rng(seed)
    start = 0
    while start < n_boot:
        m = min(chunk, n_boot - start)
        yield start, rng.integers(0, n, size=(m, n))
        start += m


def cluster_bootstrap(counts, n_boot, seed, views_per_original=N_TRANSFORMS):
    """Resampled per-seed accuracies.

    counts: dict arm -> int array (n_seeds, n_originals) of correct views per original (0..4),
            columns aligned to the same original IDs for every arm and seed.
    Returns dict with arms list and acc_boot (n_boot, n_arms, n_seeds) fractions; a resample
    draws ORIGINALS (with all their views) and the same draw is used for every arm and seed.
    """
    arms = list(counts)
    k = np.stack([np.asarray(counts[a], dtype=np.float64) for a in arms])   # (A, S, n)
    a_, s_, n = k.shape
    flat = k.reshape(a_ * s_, n).T / (views_per_original * n)              # (n, A*S)
    acc = np.empty((n_boot, a_, s_))
    for start, idx in bootstrap_indices(n, n_boot, seed):
        w = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float64)
        acc[start:start + idx.shape[0]] = (w @ flat).reshape(idx.shape[0], a_, s_)
    return {"arms": arms, "acc_boot": acc}


def percentile_ci(samples, level=0.95):
    lo = (1 - level) / 2 * 100
    return [float(np.percentile(samples, lo)), float(np.percentile(samples, 100 - lo))]


def contrast_summary(counts, boot, a, b, level=0.95, views_per_original=N_TRANSFORMS, upper_level=None):
    """Mean-over-seeds paired difference a-b in pp with conditional cluster-bootstrap CI.

    upper_level: if given, also report the ONE-SIDED upper percentile at that level (e.g. 1 - 0.05/3
    for the Bonferroni-adjusted NO_SUPPORT bound).
    """
    ka = np.asarray(counts[a], dtype=np.float64)
    kb = np.asarray(counts[b], dtype=np.float64)
    n = ka.shape[1]
    per_seed = 100 * (ka.sum(axis=1) - kb.sum(axis=1)) / (views_per_original * n)
    ia, ib = boot["arms"].index(a), boot["arms"].index(b)
    dist = 100 * (boot["acc_boot"][:, ia] - boot["acc_boot"][:, ib]).mean(axis=1)
    out = {"contrast": f"{a}-{b}", "per_seed_pp": per_seed.tolist(), "mean_pp": float(per_seed.mean()),
           "ci_pp": percentile_ci(dist, level), "ci_level": level,
           "ci_note": "two-sided percentile paired original-ID cluster bootstrap, conditional on the fitted seed runs"}
    if upper_level is not None:
        out["upper_one_sided_pp"] = float(np.percentile(dist, 100 * upper_level))
        out["upper_one_sided_level"] = upper_level
    return out


def envelope_summary(counts, boot, s="S", controls=MATCHED_CONTROLS, level=0.95, views_per_original=N_TRANSFORMS):
    """S minus the per-seed MAX over matched controls (hindsight control envelope, not a deployable baseline)."""
    n = np.asarray(counts[s]).shape[1]
    acc = {a: np.asarray(counts[a], dtype=np.float64).sum(axis=1) / (views_per_original * n) for a in (s,) + tuple(controls)}
    env = np.max(np.stack([acc[c] for c in controls]), axis=0)
    per_seed = 100 * (acc[s] - env)
    i_s = boot["arms"].index(s)
    ic = [boot["arms"].index(c) for c in controls]
    dist = 100 * (boot["acc_boot"][:, i_s] - boot["acc_boot"][:, ic].max(axis=1)).mean(axis=1)
    return {"contrast": f"{s}-max({','.join(controls)})", "per_seed_pp": per_seed.tolist(),
            "per_seed_argmax_control": [controls[i] for i in np.argmax(np.stack([acc[c] for c in controls]), axis=0)],
            "mean_pp": float(per_seed.mean()), "ci_pp": percentile_ci(dist, level), "ci_level": level,
            "note": "conservative hindsight control envelope, not a deployable selected baseline"}


# ---------------------------------------------------------------- decision

def decide(campaign_valid, contrasts, envelope, acc_soft_pp, acfg, controls=MATCHED_CONTROLS):
    """Predeclared pilot investment rule. Invalid/incomplete takes precedence.

    contrasts: dict 'S-X' -> contrast_summary (pp). acc_soft_pp: dict arm -> per-seed primary acc (pp).
    """
    if not campaign_valid:
        return {"label": "INVALID_OR_INCOMPLETE", "criteria": {}, "note": "incomplete/failed campaign; no GO possible"}
    su = contrasts["S-U"]
    crit = {
        "mean_S_minus_U_ge_%.2fpp" % acfg["go_min_s_minus_u_pp"]: su["mean_pp"] >= acfg["go_min_s_minus_u_pp"],
        "ci_lower_S_minus_U_gt_0": su["ci_pp"][0] > 0,
        "envelope_mean_ge_%.2fpp" % acfg["go_min_s_minus_envelope_pp"]:
            envelope["mean_pp"] >= acfg["go_min_s_minus_envelope_pp"],
    }
    for c in controls:
        sc = contrasts[f"S-{c}"]
        crit[f"mean_S_minus_{c}_ge_%.2fpp" % acfg["go_min_s_minus_control_pp"]] = \
            sc["mean_pp"] >= acfg["go_min_s_minus_control_pp"]
        crit[f"all_seed_S_minus_{c}_gt_0"] = all(d > 0 for d in sc["per_seed_pp"])
    go = all(crit.values())

    # NO_SUPPORT: Bonferroni one-sided upper bounds (level 1 - alpha/3), NOT the descriptive 95% intervals.
    ns = {}
    for c in controls:
        s_acc = np.asarray(acc_soft_pp["S"])
        c_acc = np.asarray(acc_soft_pp[c])
        sc = contrasts[f"S-{c}"]
        if abs(sc.get("upper_one_sided_level", -1) - no_support_upper_level(acfg)) > 1e-12:
            raise ValueError(f"S-{c}: contrast lacks the Bonferroni one-sided upper bound")
        ns[c] = {"control_ge_S_all_seeds": bool(np.all(c_acc >= s_acc)),
                 "bonferroni_upper_S_minus_control_lt_%.2fpp" % acfg["no_support_ci_upper_below_pp"]:
                     bool(sc["upper_one_sided_pp"] < acfg["no_support_ci_upper_below_pp"]),
                 "bonferroni_upper_pp": sc["upper_one_sided_pp"]}
    no_support = any(v["control_ge_S_all_seeds"] and
                     v["bonferroni_upper_S_minus_control_lt_%.2fpp" % acfg["no_support_ci_upper_below_pp"]]
                     for v in ns.values())
    if go and no_support:  # mutually exclusive by construction; guard anyway
        raise AssertionError("GO and NO_SUPPORT simultaneously true")
    label = "GO_CONFIRMATORY" if go else ("NO_SUPPORT_FOR_BANK" if no_support else "INCONCLUSIVE")
    return {"label": label, "go_criteria": {k: bool(v) for k, v in crit.items()}, "no_support_criteria": ns,
            "note": "pilot investment rule only; no significance, equivalence or seed-population claim"}


def no_support_upper_level(acfg):
    """One-sided Bonferroni level over the prespecified matched controls: 1 - 0.05/3 = 0.98333..."""
    return 1.0 - acfg["no_support_alpha"] / acfg["no_support_n_controls"]


def mismatch_flag(delta_h_pp, delta_s_pp, acfg):
    flag = delta_h_pp >= acfg["mismatch_delta_h_min_pp"] and delta_s_pp <= acfg["mismatch_delta_s_max_pp"]
    return {"Delta_h_pp": delta_h_pp, "Delta_s_pp": delta_s_pp,
            "MISMATCH_CONSISTENT": bool(flag), "note": "consistent with soft/hard mismatch; not causal proof"}
