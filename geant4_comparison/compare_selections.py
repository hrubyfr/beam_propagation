"""Effect of the scintillator size and the trigger on the Geant4 beam width.

Collects the comparison.csv files written by compare_scan.py for several scans
(scintillator sizes) and triggers, and plots for each particle at one plane:
  - the Geant4 core width vs p, one line per (scan, trigger), with the full_pdg model,
  - the trigger efficiency vs p,
  - the width relative to a reference selection (default: first scan, trigger 'all').

Run from simulation_comparison/ after compare_scan.py, e.g.
    .venv/bin/python geant4_comparison/compare_selections.py \\
        --runs scint15cm/all scint15cm/all_scints scint10cm/all_scints

Writes results/selections_plane<k>.png and results/selections_plane<k>.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODEL_COLUMN = "full_pdg_sigma_mm"


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if v not in ("True", "False") else v == "True"
            except ValueError:
                pass
    return rows


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=here / "results",
                    help="directory with <scan_dir>/<trigger>/comparison.csv")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="<scan_dir>/<trigger> entries to compare (default: all found except "
                         "flat/*, the old scans without trigger information); the first one is "
                         "the reference")
    ap.add_argument("--plane", type=int, default=None, help="plane index (default: last)")
    args = ap.parse_args()

    runs = args.runs or sorted(str(p.parent.relative_to(args.results))
                               for p in args.results.glob("*/*/comparison.csv")
                               if p.parent.parent.name != "flat")
    if not runs:
        raise SystemExit(f"No */*/comparison.csv in {args.results} - run compare_scan.py first")
    data = {run: read_rows(args.results / run / "comparison.csv") for run in runs}
    ref = runs[0]

    plane = args.plane
    if plane is None:
        plane = int(max(r["plane"] for r in data[ref]))
    particles = list(dict.fromkeys(r["particle"] for r in data[ref]))

    def series(run, part, column):
        sel = sorted((r for r in data[run] if r["particle"] == part and r["plane"] == plane),
                     key=lambda r: r["p_MeV_c"])
        return (np.array([r["p_MeV_c"] for r in sel]),
                np.array([r.get(column, math.nan) for r in sel], dtype=float))

    fig, axes = plt.subplots(3, len(particles), figsize=(4.2 * len(particles), 9.5), squeeze=False,
                             sharex=True)
    table = []
    for j, part in enumerate(particles):
        ax_s, ax_e, ax_r = axes[0][j], axes[1][j], axes[2][j]
        p_ref, s_ref = series(ref, part, "g4_sigma_mm")
        for run in runs:
            p, s = series(run, part, "g4_sigma_mm")
            _, err = series(run, part, "g4_sigma_x_err_mm")
            _, eff = series(run, part, "g4_trigger_eff")
            line = ax_s.errorbar(p, s, err, marker="o", ms=3, label=run)
            ax_e.plot(p, eff, marker="o", ms=3, color=line[0].get_color())
            common = np.isin(p, p_ref)
            ratio = s[common] / s_ref[np.isin(p_ref, p)]
            ax_r.plot(p[common], ratio, marker="o", ms=3, color=line[0].get_color())
            for pi, si, ei in zip(p, s, eff):
                table.append({"run": run, "particle": part, "plane": plane, "p_MeV_c": int(pi),
                              "g4_sigma_mm": si, "trigger_eff": ei,
                              "sigma_over_ref": si / s_ref[p_ref == pi][0] if pi in p_ref else math.nan})
        p_m, s_m = series(ref, part, MODEL_COLUMN)
        ax_s.plot(p_m, s_m, "k--", lw=1, label="model full_pdg")
        ax_s.set_yscale("log")
        ax_s.set_title(f"{part}, plane {plane}", fontsize=9)
        ax_e.set_ylim(0, 1.05)
        ax_r.axhline(1, color="k", lw=0.8)
        ax_r.set_xlabel("p [MeV/c]")
        for ax in (ax_s, ax_e, ax_r):
            ax.grid(alpha=0.3)
        if j == 0:
            ax_s.set_ylabel("Geant4 core σ [mm]")
            ax_e.set_ylabel("trigger efficiency")
            ax_r.set_ylabel(f"σ / σ({ref})")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    out = args.results / f"selections_plane{plane}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)

    with open(args.results / f"selections_plane{plane}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"Wrote {out} and the table next to it ({len(runs)} selections, reference {ref})")


if __name__ == "__main__":
    main()
