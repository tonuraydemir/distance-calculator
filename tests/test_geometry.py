"""Unit tests for the geometry and approach logic (no camera or model needed).

Run:  python -m unittest discover tests
"""

import math
import shutil
import tempfile
import unittest
from pathlib import Path

from distance_calculator.approach import APPROACHING, RECEDING, STATIONARY, ApproachMonitor, SessionLogger
from distance_calculator.geometry import (distance_to_camera, focal_from_fov, focal_from_reference,
                                          linear_slope, physical_distance_3d, physical_distance_plane,
                                          pixel_distance)


class GeometryTests(unittest.TestCase):
    def test_pixel_distance(self):
        self.assertAlmostEqual(pixel_distance((0, 0), (3, 4)), 5.0)

    def test_focal_round_trip(self):
        # 1.7 m kişi 3 m uzakta 400 px görünüyorsa f = 400*3/1.7; aynı f ile mesafe tekrar 3 m çıkmalı
        f = focal_from_reference(400, 3.0, 1.7)
        self.assertAlmostEqual(distance_to_camera(1.7, 400, f), 3.0)
        # Kutu iki katına çıkarsa mesafe yarıya iner
        self.assertAlmostEqual(distance_to_camera(1.7, 800, f), 1.5)

    def test_focal_from_fov(self):
        self.assertAlmostEqual(focal_from_fov(1000, 90), 500.0)

    def test_plane_distance(self):
        self.assertAlmostEqual(physical_distance_plane(250, 100), 2.5)

    def test_3d_distance_same_depth(self):
        f, principal = 500.0, (320, 240)
        # Aynı derinlikte 100 px yatay fark -> 100 * Z / f metre
        d = physical_distance_3d((320, 240), 5.0, (420, 240), 5.0, f, principal)
        self.assertAlmostEqual(d, 1.0)

    def test_3d_distance_depth_only(self):
        d = physical_distance_3d((320, 240), 2.0, (320, 240), 5.0, 500.0, (320, 240))
        self.assertAlmostEqual(d, 3.0)

    def test_slope(self):
        self.assertAlmostEqual(linear_slope([0, 1, 2, 3], [10, 8, 6, 4]), -2.0)


class ApproachTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.logger = SessionLogger(self.tmp)
        self.monitor = ApproachMonitor(self.logger, window=10)

    def tearDown(self):
        self.logger.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def feed(self, distances, cls="person", tid=1, fps=10):
        for i, d in enumerate(distances):
            box_h = 300.0 / d
            det = {"track_id": tid, "class_name": cls, "box": (100, 100, 150, 100 + box_h),
                   "center": (125 + i, 100 + box_h / 2), "distance_m": d}
            self.monitor.update(i, i / fps, [det])

    def test_approaching(self):
        self.feed([6 - 0.1 * i for i in range(30)])  # 1 m/s yaklaşıyor
        rec = self.monitor.active[1]
        self.assertEqual(rec.state, APPROACHING)
        self.assertEqual(rec.approach_events, 1)
        self.monitor.close_all()
        record = self.logger.records[0]
        self.assertTrue(record["approached_camera"])
        self.assertEqual(record["class_name"], "person")
        # Son ham değer 3.1 m; 5'li medyan filtre yüzünden en yakın kayıt 3.3 m olur
        self.assertAlmostEqual(record["closest_distance_m"], 3.3, places=3)
        self.assertEqual(len(record["path"]), 30)

    def test_receding_and_stationary(self):
        self.feed([2 + 0.1 * i for i in range(30)], tid=2)
        self.assertEqual(self.monitor.active[2].state, RECEDING)
        self.feed([4.0] * 30, tid=3)
        self.assertEqual(self.monitor.active[3].state, STATIONARY)

    def test_unknown_size_uses_box_growth(self):
        for i in range(30):
            h = 50 + 10 * i  # kutu büyüyor
            det = {"track_id": 9, "class_name": "kite", "box": (0, 0, h, h), "center": (h / 2, h / 2),
                   "distance_m": None}
            self.monitor.update(i, i / 10, [det])
        self.assertEqual(self.monitor.active[9].state, APPROACHING)


class RelinkTests(unittest.TestCase):
    def test_new_id_near_lost_object_is_same_row(self):
        tmp = Path(tempfile.mkdtemp())
        logger = SessionLogger(tmp)
        monitor = ApproachMonitor(logger)
        det = lambda tid, x: {"track_id": tid, "class_name": "person", "box": (x, 100, x + 100, 400),
                              "center": (x + 50, 250), "distance_m": 2.0}
        for i in range(10):
            monitor.update(i, i / 10, [det(1, 100)])
        # Takipçi 2 kare kaybedip aynı kişiye yeni id (7) veriyor
        for i in range(12, 20):
            d = det(7, 110)
            monitor.update(i, i / 10, [d])
            self.assertEqual(d["track_id"], 1)   # kalıcı id korunur
        monitor.close_all()
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(logger.records[0]["frames"], 18)
        # Başka sınıf veya uzaktaki nesne birleştirilmez
        monitor2 = ApproachMonitor(logger)
        for i in range(10):
            monitor2.update(i, i / 10, [det(1, 100)])
        far = det(8, 600)
        monitor2.update(12, 1.2, [far])
        self.assertEqual(far["track_id"], 8)
        logger.close()
        shutil.rmtree(tmp, ignore_errors=True)


class DistanceSourceTests(unittest.TestCase):
    def test_truncated_box(self):
        from distance_calculator.detector import is_truncated
        self.assertEqual(is_truncated((100, 50, 300, 480), 640, 480), (True, False))
        self.assertEqual(is_truncated((100, 50, 300, 400), 640, 480), (False, False))


class ClassSwitchTest(unittest.TestCase):
    def test_card_taking_person_track_is_new_object(self):
        from distance_calculator.approach import ApproachMonitor

        mon = ApproachMonitor(SessionLogger(Path(tempfile.mkdtemp())))
        def det(cls):
            return {"track_id": 1, "class_name": cls, "box": (100, 100, 300, 400),
                    "center": (200, 250), "distance_m": 0.5}
        for i in range(10):
            mon.update(i, i / 10, [det("person")])
        d = det("card")
        mon.update(10, 1.0, [d])
        self.assertNotEqual(d["track_id"], 1)
        self.assertEqual(mon.active[1].class_name, "person")
        self.assertEqual(mon.active[d["track_id"]].class_name, "card")


if __name__ == "__main__":
    unittest.main()
