"""Checks of the Highland transport.

Run from simulation_comparison/:  .venv/bin/python -m pytest geant4_comparison/tests
"""

import contextlib
import io
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
PROJECT = PACKAGE.parent
sys.path.insert(0, str(PACKAGE))

from g4_beamline import Layer, Material, load_beamline  # noqa: E402
from highland import PRESETS, Mode, Particle, energy_loss_MeV, predict, transport  # noqa: E402

VACUUM = Material("vacuum", 1e-30, 1e30, 1.0, 0.5)
PVC = Material("G4_POLYVINYL_CHLORIDE", 1.3, 25.513763, 108.2, 0.51201)
SIGMA = Mode("sigma_matrix", "per_layer", "highland", "none")
LEGACY = PRESETS["legacy"]


def slab(material, z0, z1, name="slab"):
    return Layer(name, material, z0, z1)


def theta0_of(layer, particle):
    x = layer.x_over_X0
    return 13.6 / particle.pbeta * math.sqrt(x) * (1 + 0.038 * math.log(x))


def test_uniform_slab_width():
    """A single uniform slab: sigma_x = theta0 L / sqrt(3) in both transports."""
    p = Particle("muon", 500.0)
    layer = slab(PVC, 0.0, 10.0)
    th = theta0_of(layer, p)
    for mode in (SIGMA, LEGACY):
        r = transport([layer], p, mode)
        assert r.sigma_theta == pytest.approx(th, rel=1e-12)
        assert r.sigma_x == pytest.approx(th * 10.0 / math.sqrt(3), rel=1e-12)


def test_kick_then_drifts():
    """Kick then drifts L1, L2: sigma_matrix gives theta0 (L1+L2), legacy theta0 sqrt(L1^2+L2^2)."""
    p = Particle("pion", 300.0)
    kick = slab(PVC, 0.0, 1e-4)  # thin: its own width is negligible
    L1, L2 = 1000.0, 2000.0
    drifts = [slab(VACUUM, 1e-4, 1e-4 + L1, "d1"), slab(VACUUM, 1e-4 + L1, 1e-4 + L1 + L2, "d2")]
    th = theta0_of(kick, p)
    sm = transport([kick, *drifts], p, SIGMA)
    lg = transport([kick, *drifts], p, LEGACY)
    assert sm.sigma_x == pytest.approx(th * (L1 + L2), rel=1e-6)
    assert lg.sigma_x == pytest.approx(th * math.hypot(L1, L2), rel=1e-6)


def test_sigma_matrix_substeps_are_exact():
    """Splitting a slab into pieces does not change the sigma-matrix result
    when the log term is evaluated for the whole slab (cumulative mode)."""
    p = Particle("proton", 800.0)
    whole = [slab(PVC, 0.0, 20.0)]
    pieces = [slab(PVC, 5.0 * i, 5.0 * (i + 1)) for i in range(4)]
    mode = Mode("sigma_matrix", "cumulative", "highland", "none")
    a, b = transport(whole, p, mode), transport(pieces, p, mode)
    assert a.var_x == pytest.approx(b.var_x, rel=1e-12)
    assert a.var_theta == pytest.approx(b.var_theta, rel=1e-12)


def test_bethe_proton_in_pvc():
    """200 MeV protons: PDG/NIST PSTAR gives about 4.0 MeV cm2/g in PVC-like plastics."""
    p = Particle("proton", 1.0).with_kinetic_energy(200.0)
    loss = energy_loss_MeV(p, slab(PVC, 0.0, 10.0), 1.0)  # per g/cm2
    assert loss == pytest.approx(4.0, rel=0.05)


def test_low_momentum_proton_stops():
    p = Particle("proton", 100.0)  # 5.3 MeV kinetic
    r = transport([slab(PVC, 0.0, 10.0)], p, PRESETS["+eloss"])
    assert r.stopped and math.isnan(r.sigma_x)


G4_YAML = Path("/home/frantisek/Software/Geant4_v11_4_2/MCS_sim-build/out/MCS_sim_beamline.yaml")


@pytest.mark.skipif(not G4_YAML.exists(), reason="Geant4 beamline YAML not available")
def test_g4_beamline_budget():
    """Total x/X0 from the gun to the last plane matches the YAML totals (0.10612)."""
    import yaml

    beamline = load_beamline(G4_YAML)
    doc = yaml.safe_load(G4_YAML.read_text())
    total = beamline.x_over_X0_between(beamline.gun_z_mm, beamline.planes_mm[-1])
    assert total == pytest.approx(doc["totals"]["x_over_X0"], rel=1e-6)
    rows = predict(beamline, Particle("muon", 1000.0), PRESETS["full_pdg"])
    assert len(rows) == len(beamline.planes_mm)
    assert all(r["sigma_x_mm"] > 0 for r in rows)


WCTE_CONFIG = Path("/home/frantisek/Analysis/beam_profile_estimation/config.json")


@pytest.mark.skipif(not WCTE_CONFIG.exists(), reason="WCTE config.json not available")
def test_legacy_reproduces_beam_setup():
    """legacy mode == beam_setup.beamline_setup.get_final_variance(HC_veto=False) on the WCTE line."""
    sys.path.insert(0, str(PROJECT))
    import beam_setup
    import layers as wcte_layers

    with contextlib.redirect_stdout(io.StringIO()):
        recipe = wcte_layers.return_built_beam(run_number=1373)
        setup = beam_setup.beamline_setup(name="regression")
        ref_particle = beam_setup.particle(name="pion", momentum_MeV_c=400.0)
        setup.set_particle(ref_particle)
        setup.create_setup(recipe)
        ref_var_x_cm2, ref_var_theta = setup.get_final_variance(HC_veto=False)

    # Same layers, in mm, with the per-layer density and X0 that beam_setup uses
    layers, z = [], 0.0
    for bl in setup.layers:
        mat = Material(bl.material, bl.density_gcm3, bl.radiation_length_gcm2, 100.0, 0.5)
        layers.append(Layer(bl.name or "", mat, z, z + bl.thickness_cm * 10.0))
        z += bl.thickness_cm * 10.0
    particle = Particle("pion", 400.0, mass_MeV=beam_setup.PARTICLES["pion"])

    r = transport(layers, particle, LEGACY)
    assert r.var_x / 100.0 == pytest.approx(ref_var_x_cm2, rel=1e-10)
    assert r.var_theta == pytest.approx(ref_var_theta, rel=1e-10)
