# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry, STL -> USD conversion, and scene configurations for the 130 mm planetary gearbox.

CAD sources (``<repo>/cad_files``, millimeters, Z-up, each part centered in XY with its bottom at ``z = 0``):

- ``gearbox_130mm_carrier.stl``: 130 x 130 mm carrier (assembly) plate. 6 mm thick base plate with a
  Ø23.6 mm center through-hole, and four Ø21.5 mm planet posts on a 38 mm radius at 0/90/180/270 deg.
  Each post stands on a Ø24.4 mm x 0.5 mm boss (planet seat at ``z = 6.5 mm``) and ends at ``z = 14.5 mm``.
- ``gearbox_130mm_sun_gear.stl``: spur gear, 19 teeth, module 2 (pitch Ø38 mm, tip Ø41 mm),
  Ø22 mm bore, 16 mm thick.
- ``gearbox_130mm_planet_gear_x4.stl``: a single planet gear (same geometry as the sun gear), instanced 4x.
- ``gearbox_130mm_ring_gear.stl``: internal ring gear, 57 teeth, module 2 (pitch Ø114 mm, inner tip Ø110 mm),
  Ø130 mm outside, 16 mm thick. It rests on the carrier plate (``z = 6 mm``) around the planets.

Sun (pitch radius 19 mm) + planet (19 mm) = 38 mm = post radius, and ring (57 mm) - planet (19 mm) = 38 mm, so
the assembled gearbox meshes. (19 + 57) / 4 planets = 19 is an integer, so all four planets can mesh at once.

The STL files are converted on demand into self-contained ``.usda`` files under
``forgis/assets/data/gearbox`` (scaled to meters, with UsdPhysics rigid body / collision / mass schemas).
Everything above :func:`build_carrier_cfg` is pure Python and importable without Isaac Sim.
"""

from __future__ import annotations

import math
import os
import struct
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from . import FORGIS_ASSETS_DIR
from .ur12e_cell import PLATEAU_TOP_Z

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
CAD_DIR = Path(os.environ.get("FORGIS_CAD_DIR", REPO_ROOT / "cad_files"))
"""Directory holding the gearbox STL files (override with the ``FORGIS_CAD_DIR`` environment variable)."""

GEARBOX_USD_DIR = FORGIS_ASSETS_DIR / "gearbox"
"""Directory where the generated ``.usda`` files are written (git-ignored, regenerated on demand)."""

CONVERTER_VERSION = "forgis-stl2usda-v3"
"""Bump to force regeneration of the cached USD files after changing the converter or physics settings."""

# ---------------------------------------------------------------------------
# Measured part geometry (meters, in each part's own STL frame)
# ---------------------------------------------------------------------------

MM = 1.0e-3

CARRIER_SIZE: tuple[float, float, float] = (130.0 * MM, 130.0 * MM, 14.5 * MM)
CARRIER_PLATE_TOP_Z: float = 6.0 * MM
"""Top of the 6 mm base plate; the sun gear rests here."""
CARRIER_CENTER_HOLE_RADIUS: float = 11.79 * MM
CARRIER_POST_RADIUS: float = 10.75 * MM
CARRIER_POST_TOP_Z: float = 14.5 * MM
PLANET_SEAT_Z: float = 6.5 * MM
"""Top of the 0.5 mm boss around each post; the planet gears rest here."""
PLANET_ORBIT_RADIUS: float = 38.0 * MM
PLANET_ANGLES_DEG: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
"""Angular positions of the four planet posts about the carrier center (from +X, counter-clockwise)."""

GEAR_NUM_TEETH: int = 19
GEAR_MODULE: float = 2.0 * MM
GEAR_PITCH_RADIUS: float = 0.5 * GEAR_MODULE * GEAR_NUM_TEETH  # 19 mm
GEAR_TIP_RADIUS: float = 20.5 * MM
GEAR_BORE_RADIUS: float = 11.0 * MM
GEAR_THICKNESS: float = 16.0 * MM
GEAR_TOOTH_PITCH_DEG: float = 360.0 / GEAR_NUM_TEETH
GEAR_TOOTH_PHASE_DEG: float = -4.737
"""Angle (from +X) of a tooth's center line in the gear STL at zero yaw (measured from the tip lands)."""

RING_NUM_TEETH: int = 57
RING_PITCH_RADIUS: float = 0.5 * GEAR_MODULE * RING_NUM_TEETH  # 57 mm
RING_INNER_TIP_RADIUS: float = 55.0 * MM
RING_OUTER_RADIUS: float = 65.0 * MM
RING_THICKNESS: float = 16.0 * MM
RING_TOOTH_PITCH_DEG: float = 360.0 / RING_NUM_TEETH
RING_TOOTH_PHASE_DEG: float = 4.7368
"""Angle (from +X) of an internal tooth's center line in the ring STL at zero yaw (measured from the tip lands)."""
RING_SEAT_Z: float = CARRIER_PLATE_TOP_Z
"""The ring rests on the carrier plate (flat out to r = 64 mm)."""

SPAWN_CLEARANCE_Z: float = 0.5 * MM
"""Gears are spawned this far above their seats so they start without interpenetration and settle."""

# ---------------------------------------------------------------------------
# Physics settings written into the generated USD
# ---------------------------------------------------------------------------

GEAR_DENSITY: float = 1240.0
"""kg/m^3 (PLA). Gives ~15 g per gear."""
GEAR_COLLISION_APPROXIMATION: str = "sdf"
"""Dynamic gears need an accurate non-convex collider for tooth meshing. ``"sdf"`` is the PhysX choice;
use ``"convexDecomposition"`` if your physics backend does not support SDF colliders."""
GEAR_SDF_RESOLUTION: int = 256
CARRIER_COLLISION_APPROXIMATION: str = "none"
"""The carrier is a static collider, so an exact triangle mesh (``"none"``) is allowed."""
CONTACT_OFFSET: float = 1.0 * MM
REST_OFFSET: float = 0.0

GEAR_COLOR: tuple[float, float, float] = (0.85, 0.55, 0.15)
SUN_GEAR_COLOR: tuple[float, float, float] = (0.80, 0.20, 0.15)
RING_GEAR_COLOR: tuple[float, float, float] = (0.30, 0.65, 0.35)
CARRIER_COLOR: tuple[float, float, float] = (0.15, 0.35, 0.65)

# ---------------------------------------------------------------------------
# Layout in the per-environment frame (see ``ur12e_cell`` for the convention)
# ---------------------------------------------------------------------------

CARRIER_POS: tuple[float, float, float] = (0.0, 0.65, PLATEAU_TOP_Z)
"""Carrier origin (center of its bottom face) on the +Y plateau, 0.65 m in front of the robot base."""
CARRIER_YAW_DEG: float = 0.0


def yaw_to_quat_xyzw(yaw_rad: float) -> tuple[float, float, float, float]:
    """Quaternion ``(x, y, z, w)`` for a rotation of ``yaw_rad`` about +Z."""
    return (0.0, 0.0, math.sin(0.5 * yaw_rad), math.cos(0.5 * yaw_rad))


def meshing_planet_yaw_deg(orbit_angle_deg: float, sun_yaw_deg: float = 0.0) -> float:
    """Planet yaw (deg, in ``[0, tooth_pitch)``) that meshes with the sun for a planet at ``orbit_angle_deg``.

    Both gears use the same STL. Along the line of centers, the sun's tooth phase ``s`` and the planet's
    tooth phase ``p`` (measured from the opposite direction) must satisfy ``s + p = pitch / 2`` (a tooth
    faces a gap). With ``s = theta - (phase + sun_yaw)`` and ``p = theta + 180 - (phase + planet_yaw)``
    this gives ``planet_yaw = 2 * theta + 180 - 2 * phase - sun_yaw - pitch / 2`` (mod pitch).
    """
    pitch = GEAR_TOOTH_PITCH_DEG
    yaw = 2.0 * orbit_angle_deg + 180.0 - 2.0 * GEAR_TOOTH_PHASE_DEG - sun_yaw_deg - 0.5 * pitch
    return yaw % pitch


def meshing_ring_yaw_deg(orbit_angle_deg: float, planet_yaw_deg: float) -> float:
    """Ring yaw (deg, in ``[0, ring_pitch)``) that meshes with a planet at ``orbit_angle_deg`` with ``planet_yaw_deg``.

    At the contact direction ``theta`` (outward from the carrier center) the planet's tooth phase ``p`` and the
    ring's internal tooth phase ``q`` must put a ring tooth into a planet gap. In tooth fractions:
    ``p / pitch_planet - q / pitch_ring = 1/2`` (mod 1), where ``p = theta - (phase_planet + planet_yaw)`` and
    ``q = theta - (phase_ring + ring_yaw)``. Rolling keeps this invariant (both gears turn the same way).
    """
    pp, pr = GEAR_TOOTH_PITCH_DEG, RING_TOOTH_PITCH_DEG
    p = (orbit_angle_deg - GEAR_TOOTH_PHASE_DEG - planet_yaw_deg) % pp
    q = pr * ((p / pp - 0.5) % 1.0)
    return (orbit_angle_deg - RING_TOOTH_PHASE_DEG - q) % pr


def _carrier_to_env(x: float, y: float, z: float) -> tuple[float, float, float]:
    c, s = math.cos(math.radians(CARRIER_YAW_DEG)), math.sin(math.radians(CARRIER_YAW_DEG))
    return (CARRIER_POS[0] + c * x - s * y, CARRIER_POS[1] + s * x + c * y, CARRIER_POS[2] + z)


SUN_GEAR_POS: tuple[float, float, float] = _carrier_to_env(0.0, 0.0, CARRIER_PLATE_TOP_Z + SPAWN_CLEARANCE_Z)
SUN_GEAR_YAW_DEG: float = CARRIER_YAW_DEG

PLANET_GEAR_POSES: tuple[tuple[tuple[float, float, float], float], ...] = tuple(
    (
        _carrier_to_env(
            PLANET_ORBIT_RADIUS * math.cos(math.radians(a)),
            PLANET_ORBIT_RADIUS * math.sin(math.radians(a)),
            PLANET_SEAT_Z + SPAWN_CLEARANCE_Z,
        ),
        CARRIER_YAW_DEG + meshing_planet_yaw_deg(a),
    )
    for a in PLANET_ANGLES_DEG
)
"""Assembled ``(position, yaw_deg)`` of each planet gear in the per-environment frame."""

# ---------------------------------------------------------------------------
# Sun gear insertion (heights of the sun gear's bottom face in the per-environment frame)
# ---------------------------------------------------------------------------

PLANET_TOP_Z: float = PLANET_SEAT_Z + GEAR_THICKNESS
"""Top face of the seated planet gears, in the carrier frame (22.5 mm)."""
INSERTION_START_CLEARANCE: float = 5.0 * MM
"""Gap between the sun gear's bottom face and the planet tops at the start of an insertion episode."""
SUN_INSERTED_Z: float = CARRIER_POS[2] + CARRIER_PLATE_TOP_Z
"""Sun gear fully inserted: its bottom face rests on the carrier plate."""
SUN_INSERTION_START_Z: float = CARRIER_POS[2] + PLANET_TOP_Z + INSERTION_START_CLEARANCE
"""Sun gear start height: hovering just above the planets, centered on the carrier."""
SUN_INSERTION_XY: tuple[float, float] = (SUN_GEAR_POS[0], SUN_GEAR_POS[1])
"""Insertion axis (carrier center) in the per-environment frame."""
SUN_ALIGNED_YAW_DEG: float = SUN_GEAR_YAW_DEG
"""A sun yaw at which its teeth mesh with the planets in their assembled poses (periodic in the tooth pitch)."""

# ---------------------------------------------------------------------------
# Ring gear (assembled pose and insertion heights of its bottom face, per-environment frame)
# ---------------------------------------------------------------------------

RING_ALIGNED_YAW_DEG: float = CARRIER_YAW_DEG + meshing_ring_yaw_deg(
    PLANET_ANGLES_DEG[0], meshing_planet_yaw_deg(PLANET_ANGLES_DEG[0])
)
"""A ring yaw at which its teeth mesh with all four assembled planets (periodic in the ring tooth pitch)."""
RING_GEAR_POS: tuple[float, float, float] = _carrier_to_env(0.0, 0.0, RING_SEAT_Z + SPAWN_CLEARANCE_Z)
"""Assembled ring position (bottom face center, just above its seat on the carrier plate)."""
RING_INSERTED_Z: float = CARRIER_POS[2] + RING_SEAT_Z
"""Ring fully inserted: its bottom face rests on the carrier plate."""
RING_INSERTION_START_Z: float = CARRIER_POS[2] + PLANET_TOP_Z + INSERTION_START_CLEARANCE
"""Ring start height: hovering just above the planets, centered on the carrier."""
RING_INSERTION_XY: tuple[float, float] = (RING_GEAR_POS[0], RING_GEAR_POS[1])

# Rim grasp: one finger inside the ring (on the tooth tips, r = 55 mm), one outside (r = 65 mm). The tool center
# point (TCP) is midway between the finger pads, near the top of the ring. The grasp sits at 45 deg, between two
# planets, so the inner finger clears the planet teeth (planet half-width at r = 53 mm is ~23 deg).
RING_GRIP_ANGLE_DEG: float = 45.0
RING_GRIP_RADIUS: float = 60.0 * MM
RING_GRIP_HEIGHT: float = 12.0 * MM
"""TCP height above the ring's bottom face (the finger pads cover the top ~8 mm of the 16 mm ring)."""
RING_GRIP_OFFSET: tuple[float, float, float] = (
    RING_GRIP_RADIUS * math.cos(math.radians(RING_GRIP_ANGLE_DEG)),
    RING_GRIP_RADIUS * math.sin(math.radians(RING_GRIP_ANGLE_DEG)),
    RING_GRIP_HEIGHT,
)
"""TCP position in the ring frame (origin at the ring's bottom face center). The TCP axes are the ring axes."""

# ---------------------------------------------------------------------------
# STL reading and USDA writing (pure Python)
# ---------------------------------------------------------------------------


@dataclass
class TriMesh:
    """Indexed triangle mesh."""

    points: list[tuple[float, float, float]]
    triangles: list[tuple[int, int, int]]

    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        xs, ys, zs = zip(*self.points, strict=True)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def read_stl(path: str | Path, scale: float = 1.0) -> TriMesh:
    """Read an ASCII or binary STL file into an indexed mesh, merging duplicate vertices."""
    data = Path(path).read_bytes()
    n_bin = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else -1
    if len(data) == 84 + 50 * n_bin:
        raw = (struct.unpack_from("<9f", data, 84 + 50 * i + 12) for i in range(n_bin))
        verts: Iterable[tuple[float, float, float]] = (
            (t[3 * k], t[3 * k + 1], t[3 * k + 2]) for t in raw for k in range(3)
        )
    else:
        verts = (
            tuple(float(v) for v in line.split()[1:4])  # type: ignore[misc]
            for line in data.decode("ascii", errors="replace").splitlines()
            if line.lstrip().startswith("vertex")
        )

    index: dict[tuple[float, float, float], int] = {}
    points: list[tuple[float, float, float]] = []
    corner_ids: list[int] = []
    for v in verts:
        key = (round(v[0] * scale, 9), round(v[1] * scale, 9), round(v[2] * scale, 9))
        idx = index.get(key)
        if idx is None:
            idx = index[key] = len(points)
            points.append(key)
        corner_ids.append(idx)
    if not corner_ids or len(corner_ids) % 3:
        raise ValueError(f"'{path}' is not a valid STL file ({len(corner_ids)} vertices).")
    tris = [tuple(corner_ids[i : i + 3]) for i in range(0, len(corner_ids), 3)]
    triangles = [t for t in tris if len(set(t)) == 3]  # drop degenerate triangles
    return TriMesh(points=points, triangles=triangles)  # type: ignore[arg-type]


def _fmt(v: float) -> str:
    return f"{v:.9g}"


def mesh_to_usda(
    mesh: TriMesh,
    root_name: str,
    *,
    rigid_body: bool,
    density: float | None,
    approximation: str,
    color: tuple[float, float, float],
    sdf_resolution: int | None = None,
) -> str:
    """Return a self-contained USDA layer with one ``Xform`` root (default prim) and a collision ``Mesh`` child."""
    root_apis = []
    if rigid_body:
        root_apis += ["PhysicsRigidBodyAPI", "PhysxRigidBodyAPI"]
    if density is not None:
        root_apis.append("PhysicsMassAPI")
    mesh_apis = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxCollisionAPI"]
    if approximation == "sdf":
        mesh_apis.append("PhysxSDFMeshCollisionAPI")

    def api_meta(apis: list[str], indent: str) -> str:
        # USD rejects an empty ``apiSchemas = []`` list, so omit the metadata block entirely when empty.
        if not apis:
            return " "
        names = ", ".join(f'"{a}"' for a in apis)
        return f" (\n{indent}    prepend apiSchemas = [{names}]\n{indent})\n"

    root_attrs = []
    if rigid_body:
        root_attrs += [
            "bool physics:rigidBodyEnabled = 1",
            "int physxRigidBody:solverPositionIterationCount = 16",
            "int physxRigidBody:solverVelocityIterationCount = 1",
            "float physxRigidBody:maxDepenetrationVelocity = 0.5",
        ]
    if density is not None:
        root_attrs.append(f"float physics:density = {_fmt(density)}")
    mesh_attrs = [
        f'uniform token physics:approximation = "{approximation}"',
        f"float physxCollision:contactOffset = {_fmt(CONTACT_OFFSET)}",
        f"float physxCollision:restOffset = {_fmt(REST_OFFSET)}",
    ]
    if approximation == "sdf" and sdf_resolution is not None:
        mesh_attrs.append(f"int physxSDFMeshCollision:sdfResolution = {sdf_resolution}")

    (x0, y0, z0), (x1, y1, z1) = mesh.bounds()
    points = ", ".join(f"({_fmt(p[0])}, {_fmt(p[1])}, {_fmt(p[2])})" for p in mesh.points)
    indices = ", ".join(str(i) for t in mesh.triangles for i in t)
    counts = ", ".join("3" for _ in mesh.triangles)
    ind = "        "
    return (
        "#usda 1.0\n"
        "(\n"
        f'    defaultPrim = "{root_name}"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        f'    customLayerData = {{ string generator = "{CONVERTER_VERSION}" }}\n'
        ")\n\n"
        f'def Xform "{root_name}"{api_meta(root_apis, "")}'
        "{\n" + "".join(f"    {a}\n" for a in root_attrs) + "\n"
        f'    def Mesh "mesh"{api_meta(mesh_apis, "    ")}'
        "    {\n"
        + "".join(f"{ind}{a}\n" for a in mesh_attrs)
        + f"{ind}float3[] extent = [({_fmt(x0)}, {_fmt(y0)}, {_fmt(z0)}), ({_fmt(x1)}, {_fmt(y1)}, {_fmt(z1)})]\n"
        f"{ind}int[] faceVertexCounts = [{counts}]\n"
        f"{ind}int[] faceVertexIndices = [{indices}]\n"
        f"{ind}point3f[] points = [{points}]\n"
        f"{ind}color3f[] primvars:displayColor = [({_fmt(color[0])}, {_fmt(color[1])}, {_fmt(color[2])})]\n"
        f'{ind}uniform token subdivisionScheme = "none"\n'
        "    }\n"
        "}\n"
    )


@dataclass(frozen=True)
class GearboxPart:
    """One STL -> USDA conversion job."""

    stl_name: str
    usd_name: str
    root_name: str
    rigid_body: bool
    color: tuple[float, float, float]
    sdf_resolution: int = GEAR_SDF_RESOLUTION
    """SDF grid resolution along the longest axis (dynamic parts with ``"sdf"`` collision only)."""

    @property
    def stl_path(self) -> Path:
        return CAD_DIR / self.stl_name

    @property
    def usd_path(self) -> Path:
        return GEARBOX_USD_DIR / self.usd_name


CARRIER_PART = GearboxPart("gearbox_130mm_carrier.stl", "carrier.usda", "Carrier", False, CARRIER_COLOR)
SUN_GEAR_PART = GearboxPart("gearbox_130mm_sun_gear.stl", "sun_gear.usda", "SunGear", True, SUN_GEAR_COLOR)
PLANET_GEAR_PART = GearboxPart("gearbox_130mm_planet_gear_x4.stl", "planet_gear.usda", "PlanetGear", True, GEAR_COLOR)
# The ring spans 130 mm but its yaw tolerance is ~0.5 mm at the pitch circle, so it gets a finer SDF grid.
RING_GEAR_PART = GearboxPart(
    "gearbox_130mm_ring_gear.stl", "ring_gear.usda", "RingGear", True, RING_GEAR_COLOR, sdf_resolution=512
)
# Free-standing carrier (dynamic): needs an SDF collider, fine enough for the 0.25 mm planet-bore/post clearance.
CARRIER_DYNAMIC_PART = GearboxPart(
    "gearbox_130mm_carrier.stl", "carrier_dynamic.usda", "Carrier", True, CARRIER_COLOR, sdf_resolution=512
)
GEARBOX_PARTS: tuple[GearboxPart, ...] = (
    CARRIER_PART,
    CARRIER_DYNAMIC_PART,
    SUN_GEAR_PART,
    PLANET_GEAR_PART,
    RING_GEAR_PART,
)


def _is_up_to_date(part: GearboxPart) -> bool:
    usd, stl = part.usd_path, part.stl_path
    if not usd.is_file() or usd.stat().st_mtime < stl.stat().st_mtime:
        return False
    with usd.open("r", encoding="utf-8") as f:
        head = f.read(512)
    return CONVERTER_VERSION in head


def convert_part(part: GearboxPart) -> Path:
    """Convert one STL file (mm) into a USDA file (m) with physics schemas; returns the USD path."""
    if not part.stl_path.is_file():
        raise FileNotFoundError(f"Gearbox CAD file not found: {part.stl_path} (set FORGIS_CAD_DIR to override).")
    mesh = read_stl(part.stl_path, scale=MM)
    text = mesh_to_usda(
        mesh,
        part.root_name,
        rigid_body=part.rigid_body,
        density=GEAR_DENSITY if part.rigid_body else None,
        approximation=GEAR_COLLISION_APPROXIMATION if part.rigid_body else CARRIER_COLLISION_APPROXIMATION,
        color=part.color,
        sdf_resolution=part.sdf_resolution if part.rigid_body else None,
    )
    part.usd_path.parent.mkdir(parents=True, exist_ok=True)
    # Write atomically so parallel training processes never read a half-written file.
    fd, tmp = tempfile.mkstemp(dir=part.usd_path.parent, suffix=".usda.tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, part.usd_path)
    return part.usd_path


def ensure_gearbox_usd(force: bool = False) -> dict[str, str]:
    """Generate any missing or outdated gearbox USD files; returns ``{usd_file_stem: usd_path}``."""
    paths = {}
    for part in GEARBOX_PARTS:
        if force or not _is_up_to_date(part):
            convert_part(part)
        paths[part.usd_path.stem] = str(part.usd_path)
    return paths


# ---------------------------------------------------------------------------
# Isaac Lab scene configurations (require Isaac Lab at call time)
# ---------------------------------------------------------------------------


def build_carrier_cfg(*, dynamic: bool = False, contact_sensors: bool = False):
    """Carrier (assembly) plate on the plateau.

    Args:
        dynamic: Make it a free rigid body that rests on the table and can be pushed around (a
            ``RigidObjectCfg``). Otherwise it is a fixed static collider (an ``AssetBaseCfg``).
        contact_sensors: Enable contact reporting on the (dynamic) carrier.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

    ensure_gearbox_usd()
    if dynamic:
        return RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Carrier",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(CARRIER_DYNAMIC_PART.usd_path), activate_contact_sensors=contact_sensors
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=CARRIER_POS, rot=yaw_to_quat_xyzw(math.radians(CARRIER_YAW_DEG))
            ),
        )
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Carrier",
        spawn=sim_utils.UsdFileCfg(usd_path=str(CARRIER_PART.usd_path)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=CARRIER_POS, rot=yaw_to_quat_xyzw(math.radians(CARRIER_YAW_DEG))),
    )


def _build_gear_cfg(
    part: GearboxPart,
    prim_name: str,
    *,
    kinematic: bool,
    contact_sensors: bool,
    pos: tuple[float, float, float],
    yaw_deg: float,
):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    ensure_gearbox_usd()
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(part.usd_path),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True) if kinematic else None,
            activate_contact_sensors=contact_sensors,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=yaw_to_quat_xyzw(math.radians(yaw_deg))),
    )


def build_sun_gear_cfg(
    *,
    kinematic: bool = False,
    contact_sensors: bool = False,
    pos: tuple[float, float, float] = SUN_GEAR_POS,
    yaw_deg: float = SUN_GEAR_YAW_DEG,
):
    """Sun gear, centered on the carrier.

    Args:
        kinematic: Make the gear a kinematic body whose pose is set by code (an end effector held by a stiff
            robot) instead of a dynamic body.
        contact_sensors: Enable PhysX contact reporting so a ``ContactSensorCfg`` can be attached to the gear.
        pos: Initial position in the per-environment frame (gear bottom face center).
        yaw_deg: Initial yaw about +Z.
    """
    return _build_gear_cfg(
        SUN_GEAR_PART, "SunGear", kinematic=kinematic, contact_sensors=contact_sensors, pos=pos, yaw_deg=yaw_deg
    )


def build_ring_gear_cfg(
    *,
    kinematic: bool = False,
    contact_sensors: bool = False,
    pos: tuple[float, float, float] = RING_GEAR_POS,
    yaw_deg: float = RING_ALIGNED_YAW_DEG,
):
    """Ring gear, centered on the carrier around the planets (same arguments as :func:`build_sun_gear_cfg`)."""
    return _build_gear_cfg(
        RING_GEAR_PART, "RingGear", kinematic=kinematic, contact_sensors=contact_sensors, pos=pos, yaw_deg=yaw_deg
    )


def build_planet_gear_cfg(index: int):
    """Dynamic planet gear ``index`` (0..3) on its carrier post, phased to mesh with the sun gear."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    ensure_gearbox_usd()
    pos, yaw_deg = PLANET_GEAR_POSES[index]
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/PlanetGear{index}",
        spawn=sim_utils.UsdFileCfg(usd_path=str(PLANET_GEAR_PART.usd_path)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=yaw_to_quat_xyzw(math.radians(yaw_deg))),
    )
