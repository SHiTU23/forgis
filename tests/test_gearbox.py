# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline unit tests for the gearbox geometry, layout, and STL -> USDA conversion (no Isaac Sim needed)."""

from __future__ import annotations

import math
import pathlib
import struct
import sys

import pytest

_SRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from forgis.assets import gearbox as gb  # noqa: E402
from forgis.assets.ur12e_cell import PLATEAU_POS, PLATEAU_SIZE, PLATEAU_TOP_Z  # noqa: E402

pytestmark = pytest.mark.unit

_TETRA = [
    ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
    ((0, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((0, 0, 0), (0, 0, 1), (1, 0, 0)),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
]


def _write_ascii_stl(path: pathlib.Path) -> None:
    lines = ["solid t"]
    for tri in _TETRA:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {x} {y} {z}" for x, y, z in tri]
        lines += ["endloop", "endfacet"]
    lines.append("endsolid t")
    path.write_text("\n".join(lines))


def _write_binary_stl(path: pathlib.Path) -> None:
    data = b"\0" * 80 + struct.pack("<I", len(_TETRA))
    for tri in _TETRA:
        data += struct.pack("<12fH", 0, 0, 0, *(c for v in tri for c in v), 0)
    path.write_bytes(data)


@pytest.mark.parametrize("writer", [_write_ascii_stl, _write_binary_stl])
def test_read_stl_merges_vertices_and_scales(tmp_path, writer):
    stl = tmp_path / "t.stl"
    writer(stl)
    mesh = gb.read_stl(stl, scale=1e-3)
    assert len(mesh.points) == 4
    assert len(mesh.triangles) == 4
    assert mesh.bounds() == ((0.0, 0.0, 0.0), (1e-3, 1e-3, 1e-3))


def test_mesh_to_usda_schemas(tmp_path):
    stl = tmp_path / "t.stl"
    _write_ascii_stl(stl)
    mesh = gb.read_stl(stl)
    gear = gb.mesh_to_usda(
        mesh, "Gear", rigid_body=True, density=1000.0, approximation="sdf", color=(1, 0, 0), sdf_resolution=64
    )
    assert gear.startswith("#usda 1.0")
    assert 'defaultPrim = "Gear"' in gear
    assert "PhysicsRigidBodyAPI" in gear and "PhysicsMassAPI" in gear
    assert "PhysxSDFMeshCollisionAPI" in gear and "sdfResolution = 64" in gear
    assert "faceVertexCounts = [3, 3, 3, 3]" in gear

    static = gb.mesh_to_usda(mesh, "Plate", rigid_body=False, density=None, approximation="none", color=(0, 0, 1))
    assert "PhysicsRigidBodyAPI" not in static and "PhysicsMassAPI" not in static
    assert 'physics:approximation = "none"' in static


@pytest.mark.parametrize("orbit_deg", gb.PLANET_ANGLES_DEG)
def test_planet_yaw_meshes_with_sun(orbit_deg):
    pitch = gb.GEAR_TOOTH_PITCH_DEG
    yaw = gb.meshing_planet_yaw_deg(orbit_deg)
    sun_phase = (orbit_deg - gb.GEAR_TOOTH_PHASE_DEG - gb.SUN_GEAR_YAW_DEG) % pitch
    planet_phase = (orbit_deg + 180.0 - gb.GEAR_TOOTH_PHASE_DEG - yaw) % pitch
    assert math.isclose((sun_phase + planet_phase) % pitch, 0.5 * pitch, abs_tol=1e-9)
    assert 0.0 <= yaw < pitch


def test_gear_geometry_is_consistent():
    assert math.isclose(gb.GEAR_PITCH_RADIUS * 2, gb.PLANET_ORBIT_RADIUS, abs_tol=1e-9)
    assert gb.GEAR_BORE_RADIUS > gb.CARRIER_POST_RADIUS


def test_assembled_layout():
    cx, cy, cz = gb.CARRIER_POS
    assert math.isclose(cz, PLATEAU_TOP_Z)
    half = 0.5 * gb.CARRIER_SIZE[0]
    assert PLATEAU_POS[0] - 0.5 * PLATEAU_SIZE[0] <= cx - half and cx + half <= PLATEAU_POS[0] + 0.5 * PLATEAU_SIZE[0]
    assert PLATEAU_POS[1] - 0.5 * PLATEAU_SIZE[1] <= cy - half and cy + half <= PLATEAU_POS[1] + 0.5 * PLATEAU_SIZE[1]

    assert gb.SUN_GEAR_POS[2] > cz + gb.CARRIER_PLATE_TOP_Z
    centers = [pos for pos, _ in gb.PLANET_GEAR_POSES]
    for x, y, z in centers:
        assert math.isclose(math.hypot(x - cx, y - cy), gb.PLANET_ORBIT_RADIUS, abs_tol=1e-9)
        assert math.hypot(x - cx, y - cy) + gb.GEAR_TIP_RADIUS < half  # stays on the carrier
        assert z > cz + gb.PLANET_SEAT_Z
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dist = math.dist(centers[i][:2], centers[j][:2])
            assert dist > 2 * gb.GEAR_TIP_RADIUS  # planets do not touch each other


def test_insertion_heights():
    cz = gb.CARRIER_POS[2]
    # Start hovering above the seated planets, finish on the carrier plate.
    assert cz + gb.PLANET_SEAT_Z + gb.GEAR_THICKNESS < gb.SUN_INSERTION_START_Z
    assert math.isclose(gb.SUN_INSERTED_Z, cz + gb.CARRIER_PLATE_TOP_Z)
    travel = gb.SUN_INSERTION_START_Z - gb.SUN_INSERTED_Z
    assert math.isclose(travel, 21.5 * gb.MM, abs_tol=1e-9)
    # Fully inserted, the sun's teeth overlap the planets' over (almost) the whole face width.
    engaged = min(gb.SUN_INSERTED_Z + gb.GEAR_THICKNESS, cz + gb.PLANET_TOP_Z) - max(
        gb.SUN_INSERTED_Z, cz + gb.PLANET_SEAT_Z
    )
    assert engaged >= 15.5 * gb.MM
    assert (gb.CARRIER_POS[0], gb.CARRIER_POS[1]) == gb.SUN_INSERTION_XY


def test_ring_geometry_is_consistent():
    # Internal gear: ring pitch radius - planet pitch radius = planet orbit radius.
    assert math.isclose(gb.RING_PITCH_RADIUS - gb.GEAR_PITCH_RADIUS, gb.PLANET_ORBIT_RADIUS, abs_tol=1e-9)
    # Equal planet spacing requires (Z_sun + Z_ring) / N_planets to be an integer.
    assert (gb.GEAR_NUM_TEETH + gb.RING_NUM_TEETH) % len(gb.PLANET_ANGLES_DEG) == 0
    # Planet tips reach past the ring's inner tips (teeth engage) but stay inside the ring's outer wall.
    assert gb.PLANET_ORBIT_RADIUS + gb.GEAR_TIP_RADIUS > gb.RING_INNER_TIP_RADIUS
    assert gb.PLANET_ORBIT_RADIUS + gb.GEAR_TIP_RADIUS < gb.RING_OUTER_RADIUS
    assert math.isclose(2 * gb.RING_OUTER_RADIUS, gb.CARRIER_SIZE[0])


@pytest.mark.parametrize("index", range(4))
def test_ring_yaw_meshes_with_every_planet(index):
    """The assembled ring yaw satisfies the mesh condition with all four planets at once."""
    pp, pr = gb.GEAR_TOOTH_PITCH_DEG, gb.RING_TOOTH_PITCH_DEG
    theta = gb.PLANET_ANGLES_DEG[index]
    psi = gb.meshing_planet_yaw_deg(theta)
    p = (theta - gb.GEAR_TOOTH_PHASE_DEG - psi) % pp
    q = (theta - gb.RING_TOOTH_PHASE_DEG - gb.RING_ALIGNED_YAW_DEG) % pr
    frac = (p / pp - q / pr) % 1.0
    assert math.isclose(frac, 0.5, abs_tol=1e-3)
    ring_yaw_i = gb.meshing_ring_yaw_deg(theta, psi)
    diff = (ring_yaw_i - gb.RING_ALIGNED_YAW_DEG + 0.5 * pr) % pr - 0.5 * pr
    assert abs(diff) < 1e-3


def test_ring_insertion_heights():
    cz = gb.CARRIER_POS[2]
    assert cz + gb.PLANET_TOP_Z < gb.RING_INSERTION_START_Z
    assert math.isclose(gb.RING_INSERTED_Z, cz + gb.RING_SEAT_Z)
    assert math.isclose(gb.RING_INSERTION_START_Z - gb.RING_INSERTED_Z, 21.5 * gb.MM, abs_tol=1e-9)
    assert (gb.CARRIER_POS[0], gb.CARRIER_POS[1]) == gb.RING_INSERTION_XY
    assert gb.RING_GEAR_POS[2] > gb.RING_INSERTED_Z


def test_ring_grip_is_on_the_wall_and_clear_of_the_planets():
    gx, gy, gz = gb.RING_GRIP_OFFSET
    r = math.hypot(gx, gy)
    # TCP between the inner finger (on the tooth tips) and the outer finger (outside the wall).
    assert gb.RING_INNER_TIP_RADIUS < r < gb.RING_OUTER_RADIUS
    assert 0.0 < gz < gb.RING_THICKNESS
    # The inner finger (just inside the tooth tips) stays clear of every planet, even with the ring turned by
    # a few degrees.
    finger_r = gb.RING_INNER_TIP_RADIUS - 2.0 * gb.MM
    for dyaw in (-10.0, 0.0, 10.0):
        a = math.radians(gb.RING_GRIP_ANGLE_DEG + dyaw)
        fx, fy = finger_r * math.cos(a), finger_r * math.sin(a)
        for theta in gb.PLANET_ANGLES_DEG:
            px = gb.PLANET_ORBIT_RADIUS * math.cos(math.radians(theta))
            py = gb.PLANET_ORBIT_RADIUS * math.sin(math.radians(theta))
            assert math.hypot(fx - px, fy - py) > gb.GEAR_TIP_RADIUS + 5.0 * gb.MM


def test_quaternion_is_xyzw_unit():
    q = gb.yaw_to_quat_xyzw(math.pi / 2)
    assert math.isclose(sum(c * c for c in q), 1.0)
    assert q[0] == 0.0 and q[1] == 0.0 and math.isclose(q[3], math.cos(math.pi / 4))


@pytest.mark.skipif(not gb.CARRIER_PART.stl_path.is_file(), reason="cad_files not available")
def test_cad_files_match_measured_geometry_and_convert(tmp_path, monkeypatch):
    lo, hi = gb.read_stl(gb.CARRIER_PART.stl_path, scale=gb.MM).bounds()
    for k in range(3):
        assert math.isclose(hi[k] - lo[k], gb.CARRIER_SIZE[k], abs_tol=1e-4)

    lo, hi = gb.read_stl(gb.SUN_GEAR_PART.stl_path, scale=gb.MM).bounds()
    assert math.isclose(hi[0], gb.GEAR_TIP_RADIUS, abs_tol=1e-4)
    assert math.isclose(hi[2] - lo[2], gb.GEAR_THICKNESS, abs_tol=1e-4)

    ring = gb.read_stl(gb.RING_GEAR_PART.stl_path, scale=gb.MM)
    lo, hi = ring.bounds()
    assert math.isclose(hi[0], gb.RING_OUTER_RADIUS, abs_tol=1e-4)
    assert math.isclose(hi[2] - lo[2], gb.RING_THICKNESS, abs_tol=1e-4)
    assert math.isclose(min(math.hypot(x, y) for x, y, _ in ring.points), gb.RING_INNER_TIP_RADIUS, abs_tol=1e-4)

    monkeypatch.setattr(gb, "GEARBOX_USD_DIR", tmp_path)
    paths = gb.ensure_gearbox_usd()
    assert set(paths) == {"carrier", "carrier_dynamic", "sun_gear", "planet_gear", "ring_gear"}
    for p in paths.values():
        text = pathlib.Path(p).read_text()
        assert gb.CONVERTER_VERSION in text[:512]
    assert all(gb._is_up_to_date(part) for part in gb.GEARBOX_PARTS)
    assert "PhysicsRigidBodyAPI" not in pathlib.Path(paths["carrier"]).read_text()[:2048]
    assert 'physics:approximation = "sdf"' in pathlib.Path(paths["carrier_dynamic"]).read_text()[:4096]

    # Parse with OpenUSD when available (it is inside the Isaac Lab environment).
    try:
        from pxr import Usd, UsdPhysics
    except ImportError:
        return
    for part in gb.GEARBOX_PARTS:
        stage = Usd.Stage.Open(str(part.usd_path))
        root = stage.GetDefaultPrim()
        assert root.GetName() == part.root_name
        assert root.HasAPI(UsdPhysics.RigidBodyAPI) == part.rigid_body
        assert root.GetChild("mesh").HasAPI(UsdPhysics.CollisionAPI)
