"""Load the MCS_sim beamline description (MCS_sim_beamline.yaml) for the Highland model.

The YAML is written by the Geant4 simulation at /run/initialize from an on-axis
geometry scan, so the layers, densities and radiation lengths used here are exactly
the ones Geant4 simulates. All lengths in this package are in mm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Atomic number and standard atomic weight [g/mol] of the elements in the MCS_sim materials
ELEMENTS = {
    "H": (1, 1.008),
    "C": (6, 12.011),
    "N": (7, 14.007),
    "O": (8, 15.999),
    "Cl": (17, 35.453),
    "Ar": (18, 39.948),
}


@dataclass(frozen=True)
class Material:
    name: str
    density_g_cm3: float
    X0_g_cm2: float
    mean_excitation_eV: float
    Z_over_A: float

    @property
    def X0_mm(self) -> float:
        return self.X0_g_cm2 / self.density_g_cm3 * 10.0


@dataclass(frozen=True)
class Layer:
    """A slab of uniform material along the beam axis."""

    name: str
    material: Material
    z_start_mm: float
    z_end_mm: float
    station: int = -1

    @property
    def thickness_mm(self) -> float:
        return self.z_end_mm - self.z_start_mm

    @property
    def x_over_X0(self) -> float:
        return self.thickness_mm / self.material.X0_mm

    @property
    def areal_density_g_cm2(self) -> float:
        return self.thickness_mm * 0.1 * self.material.density_g_cm3


@dataclass
class Beamline:
    gun_z_mm: float
    layers: list[Layer]  # ordered along +z, starting at the gun
    planes_mm: list[float]  # scoring-plane z positions (upstream face)
    materials: dict[str, Material] = field(default_factory=dict)

    def layers_between(self, z0: float, z1: float) -> list[Layer]:
        """Layers clipped to [z0, z1], so a transport can stop exactly at a plane."""
        out = []
        for l in self.layers:
            a, b = max(l.z_start_mm, z0), min(l.z_end_mm, z1)
            if b > a:
                out.append(Layer(l.name, l.material, a, b, l.station))
        return out

    def x_over_X0_between(self, z0: float, z1: float) -> float:
        return sum(l.x_over_X0 for l in self.layers_between(z0, z1))


def _z_over_a(fractions: dict[str, float]) -> float:
    missing = set(fractions) - set(ELEMENTS)
    if missing:
        raise ValueError(f"No Z/A data for elements {sorted(missing)}: add them to ELEMENTS")
    return sum(w * ELEMENTS[el][0] / ELEMENTS[el][1] for el, w in fractions.items())


def load_beamline(path: str | Path) -> Beamline:
    with open(path) as f:
        doc = yaml.safe_load(f)

    materials = {
        m["name"]: Material(
            name=m["name"],
            density_g_cm3=float(m["density"]),
            X0_g_cm2=float(m["radiation_length_areal"]),
            mean_excitation_eV=float(m["mean_excitation_energy"]),
            Z_over_A=_z_over_a(m["element_mass_fractions"]),
        )
        for m in doc["materials"]
    }

    gun_z = float(doc["beamline"]["gun_z"])
    all_layers = [
        Layer(
            name=str(l["name"]),
            material=materials[l["material"]],
            z_start_mm=float(l["z_start"]),
            z_end_mm=float(l["z_end"]),
            station=int(l.get("station", -1)),
        )
        for l in doc["layers"]
    ]
    world_end = max(l.z_end_mm for l in all_layers)
    beamline = Beamline(gun_z_mm=gun_z, layers=[], planes_mm=[], materials=materials)
    beamline.layers = Beamline(gun_z, all_layers, []).layers_between(gun_z, world_end)
    beamline.planes_mm = [float(p["z"]) for p in (doc.get("scoring_planes") or [])]
    return beamline
