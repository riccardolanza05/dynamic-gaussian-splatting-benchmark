# Analysis scripts

Turn the raw `benchmark_*.json` files of a study into tables, figures and an interactive dashboard. Needs Python 3 with `numpy`, `pandas` and `matplotlib`.

```bash
./run_all.sh                    # monocular study  (D-NeRF): reads and writes results/dnerf/
GS_STUDY=n3dv ./run_all.sh      # multi-view study (N3DV):   reads and writes results/n3dv/
```

Outputs go to `results/<study>/analysis/`; the two studies never overwrite each other. `GS_ROOT=/path` analyses a copy of a study's data stored elsewhere. `GS_STUDY=n3dv_f50` selects the 50-frame multi-view window, which was never run.

## What runs, in order

| Script | Writes |
|---|---|
| `aggregate.py` | `tables/curves_all.csv` (every sample), `tables/runs_summary.csv` (one row per run) |
| `tables.py` | `table_iso_iterations.csv`, `table_iso_loss.csv`, `table_aggregates_fair5.csv` (+ `table_official_readout.csv` for N3DV) |
| `fig_curves.py`, `fig_compare.py`, `fig_analysis.py`, `fig_agg.py`, `fig_extra.py`, `fig_fair.py` | figures 01–44 (PNG at 200 dpi and PDF) |
| `n3dv_final.py` | N3DV only: `table_final_comparison.csv`, `table_final_summary.csv`, figure 45 |
| `export_web.py`, `build_dashboard.py` | `dashboard_data.json`, `benchmark_dashboard.html` |

`study.py` holds everything that depends on the study: data root, method folders and labels, colours, scene lists, the scenes used for means (`FAIR`), partial runs (`PARTIAL`), non-evaluable pairs (`NOT_EVAL`) and the sentences figures print about the protocol. `common.py` is the shared setup (paths, palette, `savefig`).

The rebuilt dashboard loads Chart.js from a CDN. For an offline copy, as the committed monocular one, fetch `chart.umd.js` (Chart.js 4.4.4) and run `python3 build_dashboard.py --inline-lib /path/to/chart.umd.js`.

## Conventions baked into the numbers

* `iter_total` counts all steps, so 4DGaussians' 3 000 coarse steps are included.
* Protocol B costs are read at the **first crossing** (`fc_*` columns of `runs_summary.csv`), not when the run stopped; hits below the minimum of 1 000 main-stage steps are ignored.
* `images_seen` = steps × views per step: the budget axis that corrects for different batch sizes.
* Monocular means use the five scenes every method completed.

## Adding a method or a scene

1. Copy its output folder into the study's data root (`results/dnerf/` or `results/n3dv/`), with the same `<run>/benchmark/benchmark_*.json` layout.
2. In `study.py`, in the branch of that study: add the folder to `METHOD_DIR` and its label to `SHORT`; add the short tag to `C` (take the next colour of the palette), `ORDER` and `LABEL`; add new scenes to `SCENES` and `SCENE_LABEL`; mark incomplete runs in `PARTIAL` and non-evaluable pairs in `NOT_EVAL`; update `FAIR`.
3. Run `./run_all.sh` for that study. Every figure adapts to the number of methods.
