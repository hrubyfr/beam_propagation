"""Highland-formula multiple-scattering transport through a layered beamline.

Several modes are available so that the simple method used in ../beam_setup.py can be
compared step by step with corrected versions:

transport
    "legacy"        exactly the update of beam_setup.beamline_layer.propagate():
                    var_x += (theta0 L)^2/3 + var_theta L^2 ; var_theta += theta0^2
                    (no x-theta correlation is tracked)
    "sigma_matrix"  Fermi-Eyges moments of one projection, including cov(x, theta):
                    var_x += 2 L cov + L^2 var_theta + theta0^2 L^2 / 3
                    cov   += L var_theta + theta0^2 L / 2
                    var_theta += theta0^2
log_mode
    "per_layer"     log term of each layer from that layer's own x/X0 (beam_setup.py)
    "cumulative"    log term from the total x/X0 between the gun and the plane where the
                    width is evaluated, applied to every layer upstream (Lynch & Dahl / PDG
                    recommendation for a composite scatterer)
log_form
    "highland"      1 + 0.038 ln(x/X0)
    "pdg"           1 + 0.038 ln(x z^2 / (X0 beta^2))
eloss
    "none"          p and beta are constant along the beamline (beam_setup.py)
    "bethe"         mean collision loss (Bethe-Bloch, no density effect) plus, for e+-,
                    the mean radiative loss E x/X0; layers are split into substeps

Lengths are in mm, energies and momenta in MeV (MeV/c), angles in rad.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable, Optional

from g4_beamline import Beamline, Layer

ELECTRON_MASS = 0.51099895  # MeV
BETHE_K = 0.307075  # MeV cm^2 / mol

MASSES_MeV = {
    "positron": ELECTRON_MASS,
    "electron": ELECTRON_MASS,
    "muon": 105.6583755,
    "pion": 139.57039,
    "proton": 938.27208816,
}

# Maximum areal density of one energy-loss substep [g/cm^2]
MAX_SUBSTEP_G_CM2 = 0.05


@dataclass(frozen=True)
class Particle:
    name: str
    p_MeV_c: float
    mass_MeV: Optional[float] = None
    charge: int = 1

    def __post_init__(self):
        if self.mass_MeV is None:
            try:
                object.__setattr__(self, "mass_MeV", MASSES_MeV[self.name])
            except KeyError:
                raise ValueError(f"Unknown particle '{self.name}', give mass_MeV") from None

    @property
    def energy_MeV(self) -> float:
        return math.hypot(self.p_MeV_c, self.mass_MeV)

    @property
    def kinetic_MeV(self) -> float:
        return self.energy_MeV - self.mass_MeV

    @property
    def beta(self) -> float:
        return self.p_MeV_c / self.energy_MeV

    @property
    def pbeta(self) -> float:
        return self.p_MeV_c * self.beta

    @property
    def is_electron_like(self) -> bool:
        return abs(self.mass_MeV - ELECTRON_MASS) < 1e-6

    def with_kinetic_energy(self, kinetic_MeV: float) -> "Particle":
        e = kinetic_MeV + self.mass_MeV
        return replace(self, p_MeV_c=math.sqrt(max(e * e - self.mass_MeV**2, 0.0)))


@dataclass(frozen=True)
class Mode:
    transport: str = "sigma_matrix"
    log_mode: str = "cumulative"
    log_form: str = "highland"
    eloss: str = "bethe"

    def __post_init__(self):
        checks = {
            "transport": ("legacy", "sigma_matrix"),
            "log_mode": ("per_layer", "cumulative"),
            "log_form": ("highland", "pdg"),
            "eloss": ("none", "bethe"),
        }
        for attr, allowed in checks.items():
            if getattr(self, attr) not in allowed:
                raise ValueError(f"{attr} must be one of {allowed}, not {getattr(self, attr)!r}")


# Each preset adds one correction to the previous one
PRESETS: dict[str, Mode] = {
    "legacy": Mode("legacy", "per_layer", "highland", "none"),
    "+covariance": Mode("sigma_matrix", "per_layer", "highland", "none"),
    "+cumulative_log": Mode("sigma_matrix", "cumulative", "highland", "none"),
    "+eloss": Mode("sigma_matrix", "cumulative", "highland", "bethe"),
    "full_pdg": Mode("sigma_matrix", "cumulative", "pdg", "bethe"),
}


# --------------------------------------------------------------------------- energy loss


def bethe_dEdx(particle: Particle, layer: Layer) -> float:
    """Mean collision stopping power [MeV cm^2/g], Bethe-Bloch without density effect."""
    m = layer.material
    beta2 = particle.beta**2
    gamma = particle.energy_MeV / particle.mass_MeV
    bg2 = (particle.p_MeV_c / particle.mass_MeV) ** 2
    ratio = ELECTRON_MASS / particle.mass_MeV
    t_max = 2 * ELECTRON_MASS * bg2 / (1 + 2 * gamma * ratio + ratio**2)
    i_mev = m.mean_excitation_eV * 1e-6
    log_term = 0.5 * math.log(2 * ELECTRON_MASS * bg2 * t_max / i_mev**2)
    return BETHE_K * particle.charge**2 * m.Z_over_A / beta2 * (log_term - beta2)


def energy_loss_MeV(particle: Particle, layer: Layer, areal_g_cm2: float) -> float:
    loss = bethe_dEdx(particle, layer) * areal_g_cm2
    if particle.is_electron_like:  # mean bremsstrahlung loss
        loss += particle.energy_MeV * areal_g_cm2 / layer.material.X0_g_cm2
    return loss


# --------------------------------------------------------------------------- transport


@dataclass
class _Step:
    layer_index: int
    length_mm: float
    x_over_X0: float
    pbeta: float  # at the middle of the step
    beta2: float


def _steps(layers: list[Layer], particle: Particle, mode: Mode):
    """Kinematics along the layers: returns (steps, particle at the end, stopped)."""
    steps: list[_Step] = []
    p = particle
    for i, layer in enumerate(layers):
        if mode.eloss == "none" or mode.transport == "legacy":
            n = 1  # the legacy update cannot be split into substeps
        else:
            n = max(1, math.ceil(layer.areal_density_g_cm2 / MAX_SUBSTEP_G_CM2))
        for _ in range(n):
            if mode.eloss == "bethe":
                areal = layer.areal_density_g_cm2 / n
                half = p.with_kinetic_energy(p.kinetic_MeV - 0.5 * energy_loss_MeV(p, layer, areal))
                if half.kinetic_MeV <= 0:
                    return steps, half, True
                end_t = p.kinetic_MeV - energy_loss_MeV(half, layer, areal)
                if end_t <= 0:
                    return steps, p.with_kinetic_energy(0.0), True
                mid, p = half, p.with_kinetic_energy(end_t)
            else:
                mid = p
            steps.append(_Step(i, layer.thickness_mm / n, layer.x_over_X0 / n, mid.pbeta,
                               mid.beta**2))
    return steps, p, False


def _log_arguments(steps: list[_Step], n_layers: int, mode: Mode) -> list[float]:
    """Argument of the Highland log term for each layer."""
    def weight(s: _Step) -> float:
        return s.x_over_X0 / s.beta2 if mode.log_form == "pdg" else s.x_over_X0

    if mode.log_mode == "cumulative":
        total = sum(weight(s) for s in steps)
        return [total] * n_layers
    per_layer = [0.0] * n_layers
    for s in steps:
        per_layer[s.layer_index] += weight(s)
    return per_layer


@dataclass
class TransportResult:
    var_x: float  # mm^2
    cov_x_theta: float  # mm rad
    var_theta: float  # rad^2
    particle: Particle  # kinematics at the end
    stopped: bool

    @property
    def sigma_x(self) -> float:
        return math.sqrt(self.var_x)

    @property
    def sigma_theta(self) -> float:
        return math.sqrt(self.var_theta)


def transport(layers: list[Layer], particle: Particle, mode: Mode,
              var_x0: float = 0.0, cov0: float = 0.0, var_theta0: float = 0.0) -> TransportResult:
    """Propagate the beam moments of one projection through the layers."""
    steps, end, stopped = _steps(layers, particle, mode)
    if stopped:
        nan = float("nan")
        return TransportResult(nan, nan, nan, end, True)

    log_args = _log_arguments(steps, len(layers), mode)
    var_x, cov, var_t = var_x0, cov0, var_theta0
    for s in steps:
        correction = 1 + 0.038 * math.log(log_args[s.layer_index])
        theta0 = 13.6 / s.pbeta * particle.charge * math.sqrt(s.x_over_X0) * correction
        L = s.length_mm
        if mode.transport == "legacy":
            var_x = var_x + (theta0 * L) ** 2 / 3 + var_t * L**2
            var_t = var_t + theta0**2
        else:
            var_x, cov, var_t = (
                var_x + 2 * L * cov + L**2 * var_t + theta0**2 * L**2 / 3,
                cov + L * var_t + theta0**2 * L / 2,
                var_t + theta0**2,
            )
    return TransportResult(var_x, cov, var_t, end, False)


def predict(beamline: Beamline, particle: Particle, mode: Mode,
            planes_mm: Optional[Iterable[float]] = None) -> list[dict]:
    """Beam width and angular spread at each scoring plane (pencil beam at the gun)."""
    out = []
    for z in planes_mm if planes_mm is not None else beamline.planes_mm:
        layers = beamline.layers_between(beamline.gun_z_mm, z)
        r = transport(layers, particle, mode)
        out.append({
            "plane_z_mm": z,
            "x_over_X0": sum(l.x_over_X0 for l in layers),
            "sigma_x_mm": r.sigma_x,
            "sigma_theta_rad": r.sigma_theta,
            "p_MeV_c": r.particle.p_MeV_c,
            "ekin_MeV": r.particle.kinetic_MeV,
            "stopped": r.stopped,
        })
    return out
