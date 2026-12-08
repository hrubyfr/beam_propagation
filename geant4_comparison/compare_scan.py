"""Compare the Highland transport (several modes) with the Geant4 MCS_sim momentum scan.

Run from simulation_comparison/:
    .venv/bin/python geant4_comparison/compare_scan.py
    .venv/bin/python geant4_comparison/compare_scan.py --scan-dir scint10cm --trigger all_scints

Writes results/<scan_dir>/<trigger>/comparison.csv (one row per particle, momentum and
scoring plane) and plots.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g4_beamline import load_beamline  # noqa: E402
from g4_output import (TRIGGERS, FitSettings, fit_core_1d, fit_core_2d,  # noqa: E402
                       load_primaries_at_planes)
from highland import PRESETS, Particle, predict  # noqa: E402

HIGHLAND_ACCURACY = 0.11  # quoted accuracy of the Highland formula


def load_config(path: Path, scan_dir: str | None = None, trigger: str | None = None) -> dict:
    """Read the config; scan_dir and trigger override the values in the file."""
    cfg = yaml.safe_load(path.read_text())
    cfg.setdefault("scan_dir", "")
    cfg.setdefault("trigger", "all")
    if scan_dir is not None:
        cfg["scan_dir"] = scan_dir
    if trigger is not None:
        cfg["trigger"] = trigger
    out_dir = str(cfg["g4_output_dir"])
    cfg["scan_path"] = str(Path(out_dir) / cfg["scan_dir"]) if cfg["scan_dir"] else out_dir
    cfg["beamline_yaml"] = (str(cfg["beamline_yaml"]).replace("${scan_path}", cfg["scan_path"])
                            .replace("${g4_output_dir}", out_dir))
    return cfg


def mode_key(name: str) -> str:
    return name.lstrip("+")


# --------------------------------------------------------------------------- analysis


def analyse(cfg: dict, modes: list[str], particles: list[str], momenta: list[int]):
    beamline = load_beamline(cfg["beamline_yaml"])
    fit = FitSettings(**cfg.get("fit", {}))
    out_dir = Path(cfg["scan_path"])
    trigger = cfg["trigger"]
    rows, examples = [], {}

    for g4_name in particles:
        model_name = cfg["particles"][g4_name]
        for p in momenta:
            path = out_dir / cfg["file_pattern"].format(particle=g4_name, p=p)
            if not path.exists():
                print(f"  missing {path.name}, skipped")
                continue
            data = load_primaries_at_planes(path, trigger)
            predictions = {m: predict(beamline, Particle(model_name, float(p)), PRESETS[m])
                           for m in modes}
            trig_eff = data["n_selected"] / data["n_events"]
            print(f"{g4_name:7s} {p:5d} MeV/c: {data['n_events']} events, "
                  f"{data['n_selected']} pass trigger '{trigger}' ({trig_eff:.3f})")

            for k, z in enumerate(beamline.planes_mm):
                pl = data["planes"].get(k)
                if pl is not None and abs(pl["z"] - z) > 1e-3:
                    raise RuntimeError(f"{path.name}: plane {k} at z={pl['z']} mm, YAML says {z} mm "
                                       "- the scan and the beamline YAML come from different geometries")
                empty = np.empty(0)
                x, y = (pl["x"], pl["y"]) if pl else (empty, empty)
                f2 = fit_core_2d(x, y, fit)
                tx = fit_core_1d(pl["theta_x"] if pl else empty, fit)
                ty = fit_core_1d(pl["theta_y"] if pl else empty, fit)
                if f2.get("hist") is not None and k == len(beamline.planes_mm) - 1 and p == 500:
                    examples[g4_name] = f2

                g4_sigma = np.nanmean([f2["sigma_x"], f2["sigma_y"]])
                g4_theta = np.nanmean([tx["sigma"], ty["sigma"]]) if f2["n"] else math.nan
                row = {
                    "particle": g4_name, "p_MeV_c": p, "plane": k, "plane_z_mm": z,
                    "scan_dir": cfg["scan_dir"], "trigger": trigger,
                    "g4_n_events": data["n_events"], "g4_n_triggered": data["n_selected"],
                    "g4_trigger_eff": trig_eff,
                    "x_over_X0_from_gun": beamline.x_over_X0_between(beamline.gun_z_mm, z),
                    "g4_n_primaries": f2["n"], "g4_survival": f2["n"] / data["n_events"],
                    "g4_ekin_mean_MeV": float(np.mean(pl["ekin"])) if pl and len(pl["ekin"]) else math.nan,
                    "g4_sigma_x_mm": f2["sigma_x"], "g4_sigma_x_err_mm": f2["sigma_x_err"],
                    "g4_sigma_y_mm": f2["sigma_y"], "g4_sigma_y_err_mm": f2["sigma_y_err"],
                    "g4_rho": f2["rho"], "g4_fit_chi2_ndf": f2["chi2_ndf"],
                    "g4_rms_x_mm": f2["rms_x"], "g4_rms_y_mm": f2["rms_y"],
                    "g4_sigma_mm": g4_sigma,
                    "g4_theta0_x_mrad": tx["sigma"] * 1e3, "g4_theta0_y_mrad": ty["sigma"] * 1e3,
                    "g4_theta0_mrad": g4_theta * 1e3,
                }
                for m in modes:
                    pr = predictions[m][k]
                    key = mode_key(m)
                    row[f"{key}_sigma_mm"] = pr["sigma_x_mm"]
                    row[f"{key}_theta0_mrad"] = pr["sigma_theta_rad"] * 1e3
                    row[f"{key}_ekin_MeV"] = pr["ekin_MeV"]
                    row[f"{key}_stopped"] = pr["stopped"]
                    row[f"{key}_ratio_sigma"] = pr["sigma_x_mm"] / g4_sigma
                    row[f"{key}_ratio_theta0"] = pr["sigma_theta_rad"] / g4_theta
                rows.append(row)
    return beamline, rows, examples


# --------------------------------------------------------------------------- output


def write_csv(rows: list[dict], path: Path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# Scan and selection shown on every figure (set in main)
FIG_LABEL = ""


def _finish(fig):
    if FIG_LABEL:
        fig.suptitle(FIG_LABEL, fontsize=9)
    fig.tight_layout()


def _select(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def plot_sigma_vs_z(rows, modes, particles, momenta_show, out: Path):
    for part in particles:
        fig, axes = plt.subplots(1, len(momenta_show), figsize=(4.2 * len(momenta_show), 3.8),
                                 squeeze=False)
        for ax, p in zip(axes[0], momenta_show):
            sel = _select(rows, particle=part, p_MeV_c=p)
            if not sel:
                ax.set_visible(False)
                continue
            z = np.array([r["plane_z_mm"] for r in sel]) / 1000
            ax.errorbar(z, [r["g4_sigma_x_mm"] for r in sel], [r["g4_sigma_x_err_mm"] for r in sel],
                        fmt="ko", ms=5, label="Geant4 σx (core fit)", zorder=5)
            ax.errorbar(z, [r["g4_sigma_y_mm"] for r in sel], [r["g4_sigma_y_err_mm"] for r in sel],
                        fmt="ks", mfc="none", ms=5, label="Geant4 σy", zorder=5)
            for m in modes:
                ax.plot(z, [r[f"{mode_key(m)}_sigma_mm"] for r in sel], "-", marker=".", label=m)
            ax.set_title(f"{part}, {p} MeV/c")
            ax.set_xlabel("plane z [m]")
            ax.set_ylabel("σ [mm]")
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=7)
        _finish(fig)
        fig.savefig(out / f"sigma_vs_z_{part}.png", dpi=130)
        plt.close(fig)


def plot_ratio_grid(rows, modes, particles, n_planes, quantity: str, out: Path, planes=None):
    """Rows: particles, columns: planes; model/Geant4 ratio vs p, one line per mode."""
    planes = list(range(n_planes)) if planes is None else planes
    fig, axes = plt.subplots(len(particles), len(planes), figsize=(4 * len(planes), 3 * len(particles)),
                             squeeze=False, sharex=True)
    for i, part in enumerate(particles):
        for j, k in enumerate(planes):
            ax = axes[i][j]
            sel = sorted(_select(rows, particle=part, plane=k), key=lambda r: r["p_MeV_c"])
            ax.axhspan(1 - HIGHLAND_ACCURACY, 1 + HIGHLAND_ACCURACY, color="0.9", zorder=0)
            ax.axhline(1, color="k", lw=0.8)
            for m in modes:
                ax.plot([r["p_MeV_c"] for r in sel], [r[f"{mode_key(m)}_ratio_{quantity}"] for r in sel],
                        marker="o", ms=3, label=m)
            ax.set_title(f"{part}, plane {k} (z = {sel[0]['plane_z_mm'] / 1000:.2f} m)" if sel else part,
                         fontsize=9)
            ax.set_ylim(0.4, 1.4)
            ax.grid(alpha=0.3)
            if i == len(particles) - 1:
                ax.set_xlabel("p [MeV/c]")
            if j == 0:
                ax.set_ylabel(f"{'σ' if quantity == 'sigma' else 'θ0'} model / Geant4")
    axes[0][0].legend(fontsize=7)
    _finish(fig)
    name = f"ratio_{quantity}_all_planes.png" if len(planes) > 1 else f"ratio_{quantity}_plane{planes[0]}.png"
    fig.savefig(out / name, dpi=130)
    plt.close(fig)


def plot_fit_examples(examples: dict, out: Path):
    for part, f2 in examples.items():
        counts, xe, ye = f2["hist"]
        fig, ax = plt.subplots(figsize=(5.2, 4.5))
        mesh = ax.pcolormesh(xe, ye, counts.T, cmap="viridis", norm=matplotlib.colors.LogNorm())
        fig.colorbar(mesh, ax=ax, label="primaries / bin")
        t = np.linspace(0, 2 * np.pi, 200)
        for nsig in (1, 2):
            # ellipse of the fitted Gaussian (rho ~ 0)
            ax.plot(f2["mean_x"] + nsig * f2["sigma_x"] * np.cos(t),
                    f2["mean_y"] + nsig * f2["sigma_y"] * np.sin(t), "w--", lw=1)
        ax.set_title(f"{part} 500 MeV/c, last plane: σx={f2['sigma_x']:.2f}, σy={f2['sigma_y']:.2f} mm",
                     fontsize=9)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        _finish(fig)
        fig.savefig(out / f"fit_example_{part}.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    ap.add_argument("--modes", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    ap.add_argument("--particles", nargs="+", default=None)
    ap.add_argument("--momenta", nargs="+", type=int, default=None)
    ap.add_argument("--scan-dir", default=None,
                    help="scan subdirectory of g4_output_dir (default: scan_dir in the config)")
    ap.add_argument("--trigger", default=None, choices=TRIGGERS,
                    help="event selection (default: trigger in the config)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: results/<scan_dir>/<trigger>/)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.scan_dir, args.trigger)
    if args.out is None:
        args.out = here / "results" / (cfg["scan_dir"] or "flat") / cfg["trigger"]
    global FIG_LABEL
    FIG_LABEL = (f"Geant4 scan '{cfg['scan_dir'] or Path(cfg['scan_path']).name}', "
                 f"trigger: {'all events' if cfg['trigger'] == 'all' else 'primary in all scintillators'}")
    particles = args.particles or list(cfg["particles"])
    momenta = args.momenta or list(cfg["momenta_MeV_c"])
    args.out.mkdir(parents=True, exist_ok=True)

    beamline, rows, examples = analyse(cfg, args.modes, particles, momenta)
    if not rows:
        sys.exit("No scan files found - check g4_output_dir in the config")
    write_csv(rows, args.out / "comparison.csv")

    n_planes = len(beamline.planes_mm)
    show = [p for p in (100, 300, 500, 1000) if p in momenta] or momenta[:4]
    plot_sigma_vs_z(rows, args.modes, particles, show, args.out)
    plot_ratio_grid(rows, args.modes, particles, n_planes, "sigma", args.out, planes=[n_planes - 1])
    plot_ratio_grid(rows, args.modes, particles, n_planes, "sigma", args.out)
    plot_ratio_grid(rows, args.modes, particles, n_planes, "theta0", args.out)
    plot_fit_examples(examples, args.out)
    print(f"Wrote {len(rows)} rows and plots to {args.out}")


if __name__ == "__main__":
    main()
