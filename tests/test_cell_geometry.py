# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline unit tests for the Forgis UR12e + Robotiq 2F-140 cell geometry."""

from __future__ import annotations

import pathlib
import sys
import unittest

_SRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from forgis.assets.ur12e_cell import (  # noqa: E402
    BASE_PLATE_BOTTOM_Z,
    BASE_PLATE_POS,
    BASE_PLATE_SIZE,
    BASE_PLATE_TOP_Z,
    GROUND_PLANE_Z,
    PLATEAU_BOTTOM_Z,
    PLATEAU_POS,
    PLATEAU_SIZE,
    PLATEAU_TOP_Z,
    PLATEAU_Y_MAX,
    PLATEAU_Y_MIN,
    ROBOT_BASE_POS,
    ROBOT_BASE_ROT_XYZW,
)


class TestUR12eCellGeometry(unittest.TestCase):
    def test_robot_origin_and_quaternion_xyzw(self) -> None:
        self.assertEqual(ROBOT_BASE_POS, (0.0, 0.0, 0.0))
        self.assertEqual(ROBOT_BASE_ROT_XYZW, (0.0, 0.0, 0.0, 1.0))

    def test_base_plate_geometry(self) -> None:
        self.assertEqual(BASE_PLATE_SIZE, (0.40, 0.40, 0.020))
        self.assertAlmostEqual(BASE_PLATE_TOP_Z, 0.000, places=9)
        self.assertAlmostEqual(BASE_PLATE_BOTTOM_Z, -0.020, places=9)
        self.assertAlmostEqual(BASE_PLATE_POS[0], 0.0, places=9)
        self.assertAlmostEqual(BASE_PLATE_POS[1], 0.0, places=9)
        self.assertAlmostEqual(BASE_PLATE_POS[2], -0.010, places=9)

    def test_plateau_geometry(self) -> None:
        self.assertEqual(PLATEAU_SIZE, (2.00, 2.00, 0.025))
        self.assertAlmostEqual(PLATEAU_TOP_Z, 0.005, places=9)
        self.assertAlmostEqual(PLATEAU_TOP_Z - ROBOT_BASE_POS[2], 0.005, places=9)
        self.assertAlmostEqual(PLATEAU_BOTTOM_Z, -0.020, places=9)
        self.assertAlmostEqual(PLATEAU_Y_MIN, 0.200, places=9)
        self.assertAlmostEqual(PLATEAU_Y_MAX, 2.200, places=9)
        self.assertAlmostEqual(PLATEAU_POS[0], 0.0, places=9)
        self.assertAlmostEqual(PLATEAU_POS[1], 1.200, places=9)
        self.assertAlmostEqual(PLATEAU_POS[2], -0.0075, places=9)

    def test_no_overlap_and_flush_ground(self) -> None:
        self.assertGreaterEqual(PLATEAU_Y_MIN, 0.5 * BASE_PLATE_SIZE[1])
        self.assertAlmostEqual(GROUND_PLANE_Z, -0.020, places=9)


if __name__ == "__main__":
    unittest.main()
