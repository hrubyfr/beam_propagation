"""Read the MCS_sim output (ROOT, via uproot) and fit the Gaussian core of the beam.

The widths are Gaussian-core fits, the quantity the Highland formula describes: the
primaries' (x, y) at a scoring plane are filled into a 2D histogram and fitted with a 2D
Gaussian by a binned Poisson likelihood, iteratively restricted to +-core_window sigma, so
single-scattering tails and nuclear-interaction products do not inflate sigma.
Units: mm, MeV, rad.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import uproot
from scipy import optimize

PLANE_BRANCHES = ["eventID", "planeID", "planeZ", "trackID", "x", "y", "px", "py", "pz", "ekin"]
FILE_RE = re.compile(r"scan_(?P<particle>.+)_(?P<p>\d+)MeVc\.root$")

# Event selections (see load_primaries_at_planes)
TRIGGERS = ("all", "all_scints")


@dataclass
class FitSettings:
    bins: int = 100
    range_robust_sigma: float = 5.0
    core_window_sigma: float = 2.5
    iterations: int = 3
    min_primaries: int = 1000


# --------------------------------------------------------------------------- reading


def parse_scan_name(path: str | Path) -> tuple[str, int]:
    m = FILE_RE.search(Path(path).name)
    if not m:
        raise ValueError(f"Not a scan file name: {path}")
    return m["particle"], int(m["p"])


def load_primaries_at_planes(path: str | Path, trigger: str = "all") -> dict:
    """Primary (trackID 1) moving forward (pz > 0) at each scoring plane.

    trigger selects the events:
      "all"         every event
      "all_scints"  only events whose primary entered all three scintillators
                    (triggerAll == 1 in the 'primaries' tree). The condition uses the
                    whole event, so it also applies at planes upstream of a station.

    Returns {"n_events": all events, "n_selected": events passing the trigger,
    "planes": {planeID: {"z": plane z, "x", "y", "theta_x", "theta_y", "ekin": arrays}}}.
    """
    if trigger not in TRIGGERS:
        raise ValueError(f"Unknown trigger '{trigger}', expected one of {TRIGGERS}")
    with uproot.open(path) as f:
        a = f["planes"].arrays(PLANE_BRANCHES, library="np")
        prim = f["primaries"]
        n_events = prim.num_entries
        if trigger == "all":
            selected = None
            n_selected = n_events
        else:
            if "triggerAll" not in prim.keys():
                raise RuntimeError(f"{Path(path).name} has no triggerAll branch: it was written "
                                   "by an MCS_sim version without trigger information")
            t = prim.arrays(["eventID", "triggerAll"], library="np")
            selected = t["eventID"][t["triggerAll"] == 1]
            n_selected = len(selected)
    sel = (a["trackID"] == 1) & (a["pz"] > 0)
    if selected is not None:
        sel &= np.isin(a["eventID"], selected)
    planes = {}
    for pid in np.unique(a["planeID"]):
        m = sel & (a["planeID"] == pid)
        planes[int(pid)] = {
            "z": float(a["planeZ"][a["planeID"] == pid][0]),
            "x": a["x"][m],
            "y": a["y"][m],
            "theta_x": np.arctan2(a["px"][m], a["pz"][m]),
            "theta_y": np.arctan2(a["py"][m], a["pz"][m]),
            "ekin": a["ekin"][m],
        }
    return {"n_events": int(n_events), "n_selected": int(n_selected), "planes": planes}


# --------------------------------------------------------------------------- fitting helpers


def _robust(v: np.ndarray) -> tuple[float, float]:
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    if mad <= 0:
        mad = float(np.std(v)) or 1e-9
    return med, mad


def _hessian(f, p: np.ndarray) -> np.ndarray:
    """Central-difference Hessian of a scalar function."""
    n = len(p)
    h = 1e-4 * np.maximum(1.0, np.abs(p))
    H = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            pp = p.copy(); pp[i] += h[i]; pp[j] += h[j]
            pm = p.copy(); pm[i] += h[i]; pm[j] -= h[j]
            mp = p.copy(); mp[i] -= h[i]; mp[j] += h[j]
            mm = p.copy(); mm[i] -= h[i]; mm[j] -= h[j]
            H[i, j] = H[j, i] = (f(pp) - f(pm) - f(mp) + f(mm)) / (4 * h[i] * h[j])
    return H


def _poisson_fit(model, counts: np.ndarray, start: np.ndarray):
    """Binned Poisson maximum likelihood. Returns (params, covariance, pearson chi2)."""

    def nll(q):
        mu = model(q)
        if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
            return 1e300
        return float(np.sum(mu - counts * np.log(mu)))

    res = optimize.minimize(nll, start, method="Nelder-Mead",
                            options={"maxiter": 20000, "maxfev": 20000, "xatol": 1e-8, "fatol": 1e-8})
    res = optimize.minimize(nll, res.x, method="BFGS")
    try:
        cov = np.linalg.inv(_hessian(nll, res.x))
    except np.linalg.LinAlgError:
        cov = np.full((len(start), len(start)), np.nan)
    mu = model(res.x)
    chi2 = float(np.sum((counts - mu) ** 2 / mu))
    return res.x, cov, chi2


# --------------------------------------------------------------------------- 1D and 2D core fits


def fit_core_1d(v: np.ndarray, s: FitSettings = FitSettings()) -> dict:
    """Gaussian core fit of a 1D distribution. Returns mean, sigma (+errors), rms, n."""
    n = len(v)
    out = {"n": n, "rms": float(np.std(v)) if n else math.nan}
    if n < s.min_primaries:
        return out | {"mean": math.nan, "sigma": math.nan, "sigma_err": math.nan, "chi2_ndf": math.nan}
    mean, sig = _robust(v)
    counts, edges = np.histogram(v, s.bins, range=(mean - s.range_robust_sigma * sig,
                                                   mean + s.range_robust_sigma * sig))
    centers = 0.5 * (edges[1:] + edges[:-1])
    width = edges[1] - edges[0]
    for _ in range(s.iterations):
        m = np.abs(centers - mean) < s.core_window_sigma * sig
        c, n_core = centers[m], counts[m]

        def model(q, c=c):
            return np.exp(q[0]) * np.exp(-0.5 * ((c - q[1]) / np.exp(q[2])) ** 2)

        start = np.array([math.log(max(n * width / (math.sqrt(2 * math.pi) * sig), 1e-3)), mean, math.log(sig)])
        q, cov, chi2 = _poisson_fit(model, n_core, start)
        mean, sig = q[1], math.exp(q[2])
    return out | {
        "mean": float(mean),
        "sigma": float(sig),
        "sigma_err": float(sig * math.sqrt(cov[2, 2])) if np.isfinite(cov[2, 2]) else math.nan,
        "chi2_ndf": chi2 / max(len(n_core) - 3, 1),
    }


def fit_core_2d(x: np.ndarray, y: np.ndarray, s: FitSettings = FitSettings()) -> dict:
    """2D Gaussian core fit of the (x, y) distribution at a plane.

    Model: A exp(-Q/2), Q = [dx^2/sx^2 - 2 rho dx dy/(sx sy) + dy^2/sy^2] / (1 - rho^2).
    """
    n = len(x)
    out = {"n": n, "rms_x": float(np.std(x)) if n else math.nan,
           "rms_y": float(np.std(y)) if n else math.nan}
    nan_fit = {k: math.nan for k in ("mean_x", "mean_y", "sigma_x", "sigma_x_err", "sigma_y",
                                     "sigma_y_err", "rho", "chi2_ndf")}
    if n < s.min_primaries:
        return out | nan_fit | {"hist": None}
    mx, sx = _robust(x)
    my, sy = _robust(y)
    r = s.range_robust_sigma
    counts, xe, ye = np.histogram2d(x, y, s.bins, range=[[mx - r * sx, mx + r * sx],
                                                         [my - r * sy, my + r * sy]])
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    area = (xe[1] - xe[0]) * (ye[1] - ye[0])
    rho = 0.0
    for _ in range(s.iterations):
        m = (np.abs(X - mx) < s.core_window_sigma * sx) & (np.abs(Y - my) < s.core_window_sigma * sy)
        Xm, Ym, Nm = X[m], Y[m], counts[m]

        def model(q, Xm=Xm, Ym=Ym):
            ax, ay, rr = np.exp(q[3]), np.exp(q[4]), np.tanh(q[5])
            dx, dy = (Xm - q[1]) / ax, (Ym - q[2]) / ay
            return np.exp(q[0]) * np.exp(-0.5 * (dx * dx - 2 * rr * dx * dy + dy * dy) / (1 - rr * rr))

        amp = max(n * area / (2 * math.pi * sx * sy), 1e-3)
        start = np.array([math.log(amp), mx, my, math.log(sx), math.log(sy), math.atanh(rho)])
        q, cov, chi2 = _poisson_fit(model, Nm, start)
        mx, my, sx, sy, rho = q[1], q[2], math.exp(q[3]), math.exp(q[4]), math.tanh(q[5])

    def err(i, scale):
        return float(scale * math.sqrt(cov[i, i])) if np.isfinite(cov[i, i]) and cov[i, i] > 0 else math.nan

    return out | {
        "mean_x": float(mx), "mean_y": float(my),
        "sigma_x": float(sx), "sigma_x_err": err(3, sx),
        "sigma_y": float(sy), "sigma_y_err": err(4, sy),
        "rho": float(rho),
        "chi2_ndf": chi2 / max(len(Nm) - 6, 1),
        "hist": (counts, xe, ye),
    }
