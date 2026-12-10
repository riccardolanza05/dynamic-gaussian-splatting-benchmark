"""Final per-scene comparison of the multi-view study (GS_STUDY=n3dv only): Protocols A and B side by side.

Reads the benchmark JSON of every 300-frame run directly (not the aggregated CSVs), because it needs values the
summary tables do not carry: the model size of the *last* Protocol A sample (for 4DGS native-4D the run-level size is
its best checkpoint, DISCLOSURES_MULTIVIEW 12) and the `first_crossing` record of each Protocol B run (the episode its
stop confirmed, METHODOLOGY_MULTIVIEW 7). A Protocol B run folder ending in `_partial` was stopped before a confirmed
crossing: its time is reported as a lower bound (its last training time).

Writes tables/table_final_comparison.csv (one row per scene and method, with per-scene ranks),
tables/table_final_summary.csv (one row per method: means, medians, wins) and
figures/45_final_scene_comparison.png. Does nothing for the other studies.
"""
import csv
import glob
import json
import os
import statistics

from study import STUDY, ANALYSIS_DIR

if STUDY != "n3dv":
    raise SystemExit(0)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("GS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, ANALYSIS_DIR)
TAB, FIG = os.path.join(OUT, "tables"), os.path.join(OUT, "figures")
for d in (TAB, FIG):
    os.makedirs(d, exist_ok=True)

METHODS = [("4dgaussian_n3dv_output", "4DGaussians", "#2a78d6"),
           ("4dgs_fudan_n3dv_output", "4DGS native-4D", "#eb6834"),
           ("spacetime_gaussians_output", "Spacetime Gaussians full", "#cc79a7")]
SCENES = ["coffee_martini", "cook_spinach", "cut_roasted_beef", "flame_salmon_1", "flame_steak", "sear_steak"]


def load(path):
    with open(path) as handle:
        return json.load(handle)


rows = {}
for mdir, label, _c in METHODS:
    for run in sorted(glob.glob(os.path.join(ROOT, mdir, "*_f300_*"))):
        bench = os.path.join(run, "benchmark")
        name = os.path.basename(run)
        if "_iters" in name:
            j = load(os.path.join(bench, "benchmark_iterations.json"))
            e = j["entries"]
            last = e[-1]
            r = rows.setdefault((j["scene"], label), {"scene": j["scene"], "method": label})
            r.update({"A_final_psnr": last["psnr"], "A_best_psnr": max(x["psnr"] for x in e),
                      "A_final_ssim": last["ssim"], "A_final_lpips_alex": last.get("lpips_alex"),
                      "A_training_min": last["training_time_s"] / 60.0, "A_images_seen": last["images_seen"],
                      "A_model_mb": last.get("model_storage_mb"), "A_primitives": last["num_gaussians"],
                      "A_peak_vram_gb": (j.get("peak_vram_mb_nvidia_smi") or 0) / 1024.0,
                      "A_peak_host_ram_gb": (j.get("peak_host_ram_mb_pss") or 0) / 1024.0})
        elif "_loss" in name:
            j = load(os.path.join(bench, "benchmark_target_eval_loss.json"))
            c, e = j["config"], j["entries"]
            r = rows.setdefault((j["scene"], label), {"scene": j["scene"], "method": label})
            fc = j.get("first_crossing") or {}
            hit = next((x for x in e if x["iteration"] == fc.get("iteration")
                        and x["eval_l1_loss"] <= c["target_eval_loss"]), None)
            if name.endswith("_partial") or hit is None:
                r.update({"B_target_l1": c["target_eval_loss"], "B_time_to_target_min": e[-1]["training_time_s"] / 60.0,
                          "B_lower_bound": True})
            else:
                r.update({"B_target_l1": c["target_eval_loss"], "B_time_to_target_min": hit["training_time_s"] / 60.0,
                          "B_lower_bound": False, "B_steps": hit["total_iterations"], "B_images_seen": hit["images_seen"],
                          "B_psnr": hit["psnr"], "B_model_mb": hit.get("model_storage_mb"),
                          "B_peak_vram_gb": (j.get("peak_vram_mb_nvidia_smi") or 0) / 1024.0})


def rank(scene, key, better):
    vals = [(rows[(scene, m)].get(key), m) for _d, m, _c in METHODS if rows.get((scene, m), {}).get(key) is not None]
    vals.sort(key=lambda v: v[0], reverse=(better == "max"))
    return dict((m, i + 1) for i, (_v, m) in enumerate(vals))


CRITERIA = [("A_best_psnr", "max"), ("A_final_psnr", "max"), ("A_final_lpips_alex", "min"), ("A_training_min", "min"),
            ("A_model_mb", "min"), ("B_time_to_target_min", "min"), ("B_model_mb", "min")]
for s in SCENES:
    for key, better in CRITERIA:
        for m, k in rank(s, key, better).items():
            rows[(s, m)]["rank_" + key] = k

cols = ["scene", "method", "A_final_psnr", "A_best_psnr", "A_final_ssim", "A_final_lpips_alex", "A_training_min",
        "A_images_seen", "A_model_mb", "A_primitives", "A_peak_vram_gb", "A_peak_host_ram_gb", "B_target_l1",
        "B_time_to_target_min", "B_lower_bound", "B_steps", "B_images_seen", "B_psnr", "B_model_mb", "B_peak_vram_gb"] \
    + ["rank_" + k for k, _b in CRITERIA]
with open(os.path.join(TAB, "table_final_comparison.csv"), "w", newline="") as handle:
    w = csv.DictWriter(handle, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for s in SCENES:
        for _d, m, _c in METHODS:
            if (s, m) in rows:
                w.writerow(dict((k, (round(v, 6) if isinstance(v, float) else v)) for k, v in rows[(s, m)].items()))

summary = []
for _d, m, _c in METHODS:
    rs = [rows[(s, m)] for s in SCENES if (s, m) in rows]
    out = {"method": m}
    for key in ("A_final_psnr", "A_best_psnr", "A_final_ssim", "A_final_lpips_alex", "A_training_min", "A_model_mb"):
        vals = [r[key] for r in rs if r.get(key) is not None]
        out["mean_" + key] = statistics.mean(vals)
    b = [r["B_time_to_target_min"] for r in rs if r.get("B_time_to_target_min") is not None]
    out["median_B_time_to_target_min"] = statistics.median(b)
    out["B_lower_bounds"] = sum(1 for r in rs if r.get("B_lower_bound"))
    mb = [r["B_model_mb"] for r in rs if r.get("B_model_mb") is not None]
    out["median_B_model_mb"] = statistics.median(mb) if mb else None
    for key, _b in CRITERIA:
        out["wins_" + key] = sum(1 for r in rs if r.get("rank_" + key) == 1)
    summary.append(out)
with open(os.path.join(TAB, "table_final_summary.csv"), "w", newline="") as handle:
    w = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
    w.writeheader()
    for out in summary:
        w.writerow(dict((k, (round(v, 6) if isinstance(v, float) else v)) for k, v in out.items()))

# Figure: one row per scene, three methods as dots, four criteria as columns.
panels = [("A_best_psnr", "Protocol A: best PSNR (dB)", None),
          ("A_training_min", "Protocol A: training (min)", [50, 100, 200, 500]),
          ("B_time_to_target_min", "Protocol B: time to the target (min)", [5, 10, 20, 50, 100, 200]),
          ("B_model_mb", "Protocol B: model at the target (MB)", [30, 100, 300, 1000, 2000])]
fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
fig.patch.set_facecolor("#fcfcfb")
for ax, (key, title, logx) in zip(axes, panels):
    ax.set_facecolor("#fcfcfb")
    for i, s in enumerate(SCENES):
        for k, (_d, m, colour) in enumerate(METHODS):
            r = rows.get((s, m), {})
            v = r.get(key)
            if v is None:
                continue
            y = i + (k - 1) * 0.18
            if key == "B_time_to_target_min" and r.get("B_lower_bound"):
                ax.plot([v], [y], marker=">", ms=9, color=colour, ls="none")
                ax.annotate("> %.0f" % v, (v, y), xytext=(6, -3), textcoords="offset points", fontsize=7.5, color=colour)
            else:
                ax.plot([v], [y], marker="o", ms=7, color=colour, ls="none")
    if logx:
        ax.set_xscale("log")
        ax.set_xticks(logx)
        ax.set_xticklabels([str(t) for t in logx])
        ax.minorticks_off()
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", color="#e1e0d9", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_yticks(range(len(SCENES)))
axes[0].set_yticklabels([s.replace("_", " ") for s in SCENES])
axes[0].invert_yaxis()
handles = [plt.Line2D([], [], marker="o", ls="none", color=c, label=m) for _d, m, c in METHODS]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.text(0.01, -0.04, "Neural 3D Video, all 300 frames, cam00 held out, 1352x1014, one NVIDIA L4. Protocol A: each method at its "
         "official budget. Protocol B: first crossing of 1.05 x the worst minimum eval L1 of the three methods, confirmed by 2 of "
         "the last 3 checks. Triangle: lower bound (run stopped at its credit ceiling before a confirmed crossing).",
         fontsize=7.5, color="#52514e", wrap=True)
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
fig.savefig(os.path.join(FIG, "45_final_scene_comparison.png"), dpi=130, bbox_inches="tight")
print("final comparison: %d scene-method rows, figure 45" % len(rows))
