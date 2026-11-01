"""Post-campaign analysis: metrics JSON, CSV tables, PNG plots and a concise Turkish report.

Every reported number is computed here from stored NPZ/CSV/JSON outputs; nothing is typed in.
"""
import csv
import json
import os

import numpy as np

from .config import ARMS, MATCHED_CONTROLS, MOE_ARMS, PRIMARY_CONTRASTS, SECONDARY_CONTRASTS
from .metrics import (cluster_bootstrap, contrast_summary, decide, envelope_summary, fit_channel_mapping,
                      mismatch_flag, no_support_upper_level, run_metrics)


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _read_epochs(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def analyze(run_dir):
    run_dir = os.path.abspath(run_dir)
    manifest = _read_json(os.path.join(run_dir, "freeze_manifest.json"))
    status = _read_json(os.path.join(run_dir, "campaign_status.json"))
    cfg = manifest["config"]
    mode = cfg["mode"]
    seeds = cfg["train"]["seeds"]
    acfg = cfg["analysis"]
    tau0, tau1 = cfg["eval"]["primary_tau"], cfg["eval"]["secondary_tau"]
    out = os.path.join(run_dir, "analysis")
    os.makedirs(out)  # refuse silent overwrite

    runs = {}
    for seed in seeds:
        for arm in ARMS:
            key = f"seed{seed}_{arm}"
            rec = status["runs"][key]
            runs[key] = {
                "seed": seed, "arm": arm, "status": rec["status"], "total_params": rec.get("total_params"),
                "experts_executed_per_input": rec.get("experts_executed_per_input"),
                "train_seconds": rec.get("summary", {}).get("train_seconds"),
                "latency": rec.get("latency"), "init_hashes": rec.get("init_hashes"),
                "schedule": rec.get("summary", {}).get("schedule"),
                "peak_sampled_memory": rec.get("summary", {}).get("peak_sampled_memory"),
                "error": rec.get("error"), "first_nonfinite_tensor": rec.get("first_nonfinite_tensor"),
                "epochs": _read_epochs(os.path.join(run_dir, "runs", key, "epochs.csv")),
            }

    valid = bool(status.get("training_complete")) and status.get("pilot_evaluated") is True \
        and bool(status.get("pilot_all_finite"))
    result = {
        "mode": mode, "run_dir": run_dir, "units": "accuracies are fractions in per-run blocks; *_pp = percentage points",
        "campaign_valid": valid, "train_wallclock_s": status.get("train_wallclock_s"),
        "cap_s": status.get("cap_s"), "runtime": status.get("runtime"), "max_rss_bytes": status.get("max_rss_bytes"),
        "run_status": {k: v["status"] for k, v in runs.items()},
    }

    # validation-only U channel mapping (diagnostic; never used for any selection)
    u_maps = {}
    val_metrics = {}
    for key, r in runs.items():
        p = os.path.join(run_dir, "runs", key, "val_outputs.npz")
        if r["status"] != "COMPLETE" or not os.path.exists(p):
            continue
        v = _load_npz(p)
        if r["arm"] == "U":
            mapping, score, conf = fit_channel_mapping(v["gate_logits"])
            u_maps[r["seed"]] = {"mapping_transform_to_channel": list(mapping), "agreement_count": score,
                                 "argmax_confusion_transform_by_channel": conf.tolist()}
        m = run_metrics(r["arm"], v, v["labels"], tau0, tau1,
                        u_mapping=u_maps.get(r["seed"], {}).get("mapping_transform_to_channel"))
        val_metrics[key] = {k: m[k] for k in ("soft07_acc", "soft10_acc", "hard_acc") if k in m}
        if "gate_acc" in m:
            val_metrics[key]["gate_acc"] = m["gate_acc"]
    result["u_validation_channel_mapping"] = {str(k): v for k, v in u_maps.items()}
    result["validation_diagnostics"] = val_metrics

    if valid:
        pilot = {}
        ids_ref = None
        for key, r in runs.items():
            z = _load_npz(os.path.join(run_dir, "pilot", f"{key}.npz"))
            if ids_ref is None:
                ids_ref = z["ids"]
            if not np.array_equal(z["ids"], ids_ref):
                raise RuntimeError(f"{key}: pilot original IDs not aligned")
            pilot[key] = run_metrics(r["arm"], z, z["labels"], tau0, tau1,
                                     u_mapping=u_maps[r["seed"]]["mapping_transform_to_channel"]
                                     if r["arm"] == "U" else None)
        result["pilot_per_run"] = pilot

        def counts(metric):
            return {a: np.array([pilot[f"seed{s}_{a}"][metric] for s in seeds]) for a in ARMS}

        c_soft, c_hard = counts("per_original_soft07_correct"), counts("per_original_hard_correct")
        boot_soft = cluster_bootstrap(c_soft, acfg["bootstrap_n"], acfg["bootstrap_seed"])
        boot_hard = cluster_bootstrap(c_hard, acfg["bootstrap_n"], acfg["bootstrap_seed"])
        level = acfg["ci_level"]
        upper = no_support_upper_level(acfg)
        contrasts = {f"{a}-{b}": contrast_summary(c_soft, boot_soft, a, b, level, upper_level=upper)
                     for a, b in PRIMARY_CONTRASTS + SECONDARY_CONTRASTS}
        hard_contrasts = {f"{a}-{b}": contrast_summary(c_hard, boot_hard, a, b, level)
                          for a, b in PRIMARY_CONTRASTS + SECONDARY_CONTRASTS}
        envelope = envelope_summary(c_soft, boot_soft, "S", MATCHED_CONTROLS, level)
        acc_pp = {a: [100 * pilot[f"seed{s}_{a}"]["soft07_acc"] for s in seeds] for a in ARMS}
        result["primary_soft07_acc_pp"] = {a: {"per_seed": acc_pp[a], "mean": float(np.mean(acc_pp[a]))} for a in ARMS}
        result["hard_acc_pp"] = {a: {"per_seed": [100 * pilot[f"seed{s}_{a}"]["hard_acc"] for s in seeds]} for a in ARMS}
        result["soft10_acc_pp"] = {a: {"per_seed": [100 * pilot[f"seed{s}_{a}"]["soft10_acc"] for s in seeds]} for a in ARMS}
        for d in (result["hard_acc_pp"], result["soft10_acc_pp"]):
            for a in ARMS:
                d[a]["mean"] = float(np.mean(d[a]["per_seed"]))
        result["contrasts_soft07"] = contrasts
        result["contrasts_hard"] = hard_contrasts
        result["envelope_soft07"] = envelope
        result["mismatch"] = mismatch_flag(hard_contrasts["S-U"]["mean_pp"], contrasts["S-U"]["mean_pp"], acfg)
        result["bootstrap"] = {"n": acfg["bootstrap_n"], "seed": acfg["bootstrap_seed"],
                               "resampling_unit": "pilot original ID (all 4 views together); same draws for all arms/seeds",
                               "conditional_on": f"{len(seeds)} fitted seed runs; not a seed-population interval"}
        decision = decide(True, contrasts, envelope, acc_pp, acfg)
    else:
        decision = decide(False, None, None, None, acfg)
    if mode != "scientific":
        decision = {"label": "NOT_APPLICABLE_TECHNICAL_SMOKE", "rule_output_on_technical_data": decision,
                    "note": "technical smoke on 32 technical originals; NOT a scientific result"}
    result["decision"] = decision

    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    _write_tables(out, result, runs, seeds)
    _plots(out, result, runs, seeds, run_dir)
    write_turkish_report(out, result, runs, seeds)
    return result


def _write_tables(out, result, runs, seeds):
    with open(os.path.join(out, "per_run.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "arm", "status", "total_params", "experts_executed", "train_seconds",
                    "latency_median_ms", "val_soft07_acc", "pilot_soft07_acc", "pilot_soft10_acc", "pilot_hard_acc",
                    "pilot_gate_acc"])
        for key, r in runs.items():
            p = result.get("pilot_per_run", {}).get(key, {})
            v = result["validation_diagnostics"].get(key, {})
            w.writerow([r["seed"], r["arm"], r["status"], r["total_params"], r["experts_executed_per_input"],
                        r["train_seconds"], (r["latency"] or {}).get("median_ms"), v.get("soft07_acc"),
                        p.get("soft07_acc"), p.get("soft10_acc"), p.get("hard_acc"), p.get("gate_acc")])
    if "contrasts_soft07" in result:
        with open(os.path.join(out, "contrasts.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["metric", "contrast", "mean_pp"] + [f"seed{s}_pp" for s in seeds] + ["ci_low_pp", "ci_high_pp"])
            for metric, block in (("soft07", result["contrasts_soft07"]), ("hard", result["contrasts_hard"])):
                for name, c in block.items():
                    w.writerow([metric, name, c["mean_pp"]] + c["per_seed_pp"] + c["ci_pp"])
            e = result["envelope_soft07"]
            w.writerow(["soft07", e["contrast"], e["mean_pp"]] + e["per_seed_pp"] + e["ci_pp"])


def _plots(out, result, runs, seeds, run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pdir = os.path.join(out, "plots")
    os.makedirs(pdir)
    # training curves (always available for completed/partial runs)
    fig, axes = plt.subplots(2, len(ARMS), figsize=(3.2 * len(ARMS), 6), squeeze=False)
    for j, arm in enumerate(ARMS):
        for seed in seeds:
            ep = runs[f"seed{seed}_{arm}"]["epochs"]
            if not ep:
                continue
            x = [int(r["epoch"]) for r in ep]
            axes[0, j].plot(x, [float(r["total"]) for r in ep], label=f"seed {seed}")
            vals = [float(r["val_soft07_acc"]) * 100 for r in ep if r.get("val_soft07_acc") not in ("", None)]
            if vals:
                axes[1, j].plot(x[:len(vals)], vals, label=f"seed {seed}")
        axes[0, j].set_title(arm)
        axes[0, j].set_xlabel("epoch")
        axes[1, j].set_xlabel("epoch")
    axes[0, 0].set_ylabel("train total loss")
    axes[1, 0].set_ylabel("val soft0.7 acc (%) [diagnostic]")
    if axes[0, 0].get_legend_handles_labels()[0]:
        axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, "training_curves.png"), dpi=120)
    plt.close(fig)

    if "primary_soft07_acc_pp" not in result:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, arm in enumerate(ARMS):
        vals = result["primary_soft07_acc_pp"][arm]["per_seed"]
        ax.scatter([i] * len(vals), vals, color="k", s=14, zorder=3)
        ax.bar(i, np.mean(vals), color="#9ab", width=0.6)
    lo = min(min(result["primary_soft07_acc_pp"][a]["per_seed"]) for a in ARMS)
    ax.set_ylim(max(0, lo - 3), 100)
    ax.set_xticks(range(len(ARMS)), ARMS)
    ax.set_ylabel("pilot accuracy, deterministic soft tau=0.7 (%)")
    ax.set_title("Primary metric: seed values (dots) and mean (bar)")
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, "primary_accuracy.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    items = list(result["contrasts_soft07"].items()) + [("S-envelope", result["envelope_soft07"])]
    for i, (name, c) in enumerate(items):
        ax.errorbar(i, c["mean_pp"], yerr=[[c["mean_pp"] - c["ci_pp"][0]], [c["ci_pp"][1] - c["mean_pp"]]],
                    fmt="o", color="C0", capsize=4)
        ax.scatter([i] * len(c["per_seed_pp"]), c["per_seed_pp"], color="k", s=10, zorder=3)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(range(len(items)), [n for n, _ in items], rotation=20)
    ax.set_ylabel("paired difference (pp)")
    ax.set_title("Soft0.7 contrasts: mean, conditional 95% cluster CI, seeds")
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, "contrasts.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(MOE_ARMS), figsize=(3.4 * len(MOE_ARMS), 3.2))
    for ax, arm in zip(axes, MOE_ARMS):
        m = np.mean([result["pilot_per_run"][f"seed{s}_{arm}"]["expert_by_transform_acc"] for s in seeds], axis=0)
        im = ax.imshow(100 * m, vmin=0, vmax=100, cmap="viridis")
        for t in range(4):
            for e in range(4):
                ax.text(e, t, f"{100 * m[t, e]:.0f}", ha="center", va="center", color="w", fontsize=8)
        ax.set_title(f"{arm} (seed mean)")
        ax.set_xlabel("expert / gate channel")
        ax.set_ylabel("true transform")
    fig.colorbar(im, ax=axes, shrink=0.8, label="accuracy (%)")
    fig.savefig(os.path.join(pdir, "expert_by_transform_acc.png"), dpi=120)
    plt.close(fig)


def _f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def write_turkish_report(out, result, runs, seeds):
    L = []
    title = "MoE Dönüşüm Denetimi Pilotu — Sonuç Raporu"
    if result["mode"] != "scientific":
        title += " (TEKNİK DUMAN TESTİ — BİLİMSEL SONUÇ DEĞİLDİR)"
    L.append(f"# {title}\n")
    L.append("Bu rapor yalnızca kayıtlı çıktılardan otomatik üretilmiştir. Birimler: pp = yüzde puan.\n")
    dec = result["decision"]
    L.append(f"## Karar\n\n**{dec['label']}**\n")
    if result["mode"] != "scientific":
        L.append(f"(Teknik veride kural çıktısı: {dec['rule_output_on_technical_data']['label']}; yorumlanmamalıdır.)\n")
    L.append(f"Kampanya geçerli: {'evet' if result['campaign_valid'] else 'HAYIR'}. "
             f"Toplam eğitim süresi: {_f(result.get('train_wallclock_s'), 1)} s (sınır {_f(result.get('cap_s'), 0)} s).\n")
    L.append("## Koşu durumları\n")
    L.append("| koşu | durum | parametre | eğitim (s) | gecikme medyan (ms) |\n|---|---|---|---|---|")
    for key, r in runs.items():
        lat = (r["latency"] or {}).get("median_ms")
        L.append(f"| {key} | {r['status']} | {r['total_params']} | {_f(r['train_seconds'], 1)} | {_f(lat, 3)} |")
    L.append("")
    failed = {k: r for k, r in runs.items() if r["status"] != "COMPLETE"}
    if failed:
        L.append("Tamamlanmayan/başarısız koşular korunmuştur; doğruluk olarak raporlanmaz:\n")
        for k, r in failed.items():
            L.append(f"- {k}: {r['status']} {r.get('first_nonfinite_tensor') or ''} {r.get('error') or ''}")
        L.append("")
    if "primary_soft07_acc_pp" in result:
        L.append("## Birincil metrik: deterministik yumuşak karışım (τ=0.7), pilot doğruluğu (%)\n")
        L.append("| kol | " + " | ".join(f"seed {s}" for s in seeds) + " | ortalama | sert (ort.) | yumuşak τ=1 (ort.) |")
        L.append("|---|" + "---|" * (len(seeds) + 3))
        for a in ARMS:
            p = result["primary_soft07_acc_pp"][a]
            L.append(f"| {a} | " + " | ".join(_f(v) for v in p["per_seed"]) + f" | {_f(p['mean'])} | "
                     f"{_f(result['hard_acc_pp'][a]['mean'])} | {_f(result['soft10_acc_pp'][a]['mean'])} |")
        L.append("\n## Eşleştirilmiş farklar (pp), koşullu %95 küme-bootstrap GA\n")
        L.append("| fark | " + " | ".join(f"seed {s}" for s in seeds) +
                 " | ortalama | %95 GA (betimleyici) | Bonferroni tek yönlü üst sınır (%98,33) |")
        L.append("|---|" + "---|" * (len(seeds) + 3))
        for name, c in list(result["contrasts_soft07"].items()) + [(result["envelope_soft07"]["contrast"],
                                                                     result["envelope_soft07"])]:
            L.append(f"| {name} | " + " | ".join(_f(v) for v in c["per_seed_pp"]) +
                     f" | {_f(c['mean_pp'])} | [{_f(c['ci_pp'][0])}, {_f(c['ci_pp'][1])}] | "
                     f"{_f(c.get('upper_one_sided_pp'))} |")
        L.append("\nNO_SUPPORT kararı yalnızca Bonferroni düzeltmeli tek yönlü üst sınırları (1 − 0,05/3) kullanır; "
                 "%95 aralıklar betimleyicidir.")
        L.append("\nGA'lar 2000 pilot orijinali üzerinden (dört görünüm birlikte), tüm kollarda ve seedlerde aynı "
                 "yeniden örneklemeyle hesaplanmıştır; 3 eğitilmiş seed koşusuna koşulludur, seed popülasyonu "
                 "aralığı değildir. Zarf (envelope) karşılaştırması geriye dönük bir kontrol zarfıdır, "
                 "uygulanabilir bir seçilmiş taban değildir.\n")
        mm = result["mismatch"]
        L.append(f"Δ_h (sert S−U) = {_f(mm['Delta_h_pp'])} pp; Δ_s (yumuşak S−U) = {_f(mm['Delta_s_pp'])} pp; "
                 f"MISMATCH_CONSISTENT = {mm['MISMATCH_CONSISTENT']} (nedensel kanıt değildir).\n")
        L.append("### Karar kriterleri\n")
        rule = dec if result["mode"] == "scientific" else dec["rule_output_on_technical_data"]
        for k, v in rule.get("go_criteria", {}).items():
            L.append(f"- GO kriteri {k}: {'sağlandı' if v else 'sağlanmadı'}")
        for c, crit in rule.get("no_support_criteria", {}).items():
            L.append(f"- NO_SUPPORT ({c}): " + ", ".join(f"{k}={v}" for k, v in crit.items()))
        L.append("")
        L.append("## Yönlendirme tanıları (pilot, seed ortalaması)\n")
        L.append("| kol | kapı doğruluğu (%) | gerçek-etiket rotası (%) | ort. derangement düşüşü sert/yumuşak (pp) |")
        L.append("|---|---|---|---|")
        for a in ARMS:
            rs = [result["pilot_per_run"][f"seed{s}_{a}"] for s in seeds]
            ga = np.mean([r["gate_acc"] for r in rs]) * 100 if "gate_acc" in rs[0] else None
            tr = np.mean([r["true_route_acc"] for r in rs]) * 100 if "true_route_acc" in rs[0] else None
            if "derangements" in rs[0]:
                dh = np.mean([r["derangements"]["mean_hard_drop_pp"] for r in rs])
                ds = np.mean([r["derangements"]["mean_soft_drop_pp"] for r in rs])
                dd = f"{dh:.2f} / {ds:.2f}"
            else:
                dd = "—"
            L.append(f"| {a} | {_f(ga)} | {_f(tr)} | {dd} |")
        L.append("\nU'nun kanal eşlemesi yalnızca doğrulama kümesinde 24 permütasyonla uydurulup pilota "
                 "değiştirilmeden uygulanmıştır. Gerçek-etiket rotası bir üst sınır değildir. Pozitif yanlış-rota "
                 "maliyeti öğrenilmiş bağımlılığı betimler; zorunluluk veya grup temsili kanıtı değildir.\n")
    else:
        L.append("Pilot değerlendirmesi yapılmadı (kampanya eksik/başarısız). Bu durumda sıradan doğruluk "
                 "raporlanmaz.\n")
    L.append("## Sınırlamalar\n")
    L.append("- Sabit tarifli keşif pilotu: 3 seed, tek bölme, MNIST C4; eşdeğerlik, anlamlılık, nedensellik, "
             "seyrek hızlanma veya örnek verimliliği iddiası yoktur.")
    L.append("- Parametre eşleştirmesi FLOP/gecikme eşleştirmesi değildir; MoE kolları tüm uzmanları yoğun "
             "çalıştırır (sert çıktı dahil). C-small toplam parametrede eşleştirilmemiştir.")
    L.append("- Doğrulama metrikleri yalnızca tanısaldır; model/kontrol noktası seçimi yapılmamıştır (epoch 20).")
    L.append("- MPS sonuçları bit düzeyinde deterministik olmayabilir.")
    with open(os.path.join(out, "RAPOR_TR.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
