"""Synthetic tracking, field projection and contact-state regressions."""

import unittest

import numpy as np

from contact_events import ContactEvents
from field_contact import near_wall, polygon_min_distance, project_polygon, robot_contact
from stable_robot_ids import StableRobotTracker


def box(x, width=40, signature=None, label="blue"):
    return dict(label=label, x1=x - width / 2, x2=x + width / 2, y1=0, y2=40,
                cx=x, cy=20, confidence=0.95, appearance=signature)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tracker = StableRobotTracker({"blue": 3, "red": 3})

    def test_crossing_recovers_ids_despite_reversed_detection_order(self):
        for step in (1, 5, 12):
            self.tracker.reset()
            left, right = self.tracker.update([box(50), box(170)], 0, 0)
            self.tracker.update([box(70), box(150)], step, 0.1)
            self.assertEqual(self.tracker.update([], step * 2, 0.2), [])
            result = self.tracker.update([box(70), box(150)], step * 5, 0.5)
            self.assertEqual(result, [right, left])

    def test_merge_is_display_only_and_does_not_steer_trajectory(self):
        ids = self.tracker.update([box(50), box(110)], 0, 0)
        self.tracker.update([box(60), box(100)], 1, 0.1)
        merged, = self.tracker.update([box(80, 65)], 2, 0.2)
        self.assertTrue(self.tracker.tracks[merged]["overflow"])
        self.assertEqual(self.tracker.tracks[ids[0]]["hits"], 2)
        self.assertEqual(self.tracker.update([box(60), box(100)], 5, 0.5), ids[::-1])

    def test_single_normal_box_at_crossing_cannot_claim_both_ids(self):
        ids = self.tracker.update([box(40), box(120)], 0, 0)
        self.tracker.update([box(60), box(100)], 1, 0.1)
        ambiguous, = self.tracker.update([box(80)], 2, 0.2)
        self.assertTrue(self.tracker.tracks[ambiguous]["overflow"])
        self.assertEqual(self.tracker.update([box(60), box(100)], 3, 0.3), ids[::-1])

    def test_appearance_breaks_motion_tie(self):
        a, b = (1, 0), (0, 1)
        ids = self.tracker.update([box(40, signature=a), box(80, signature=b)], 0, 0)
        self.tracker.update([box(50, signature=a), box(70, signature=b)], 1, 0.1)
        result = self.tracker.update([box(55, signature=b), box(65, signature=a)], 2, 0.2)
        self.assertEqual(result, ids[::-1])

    def test_distant_box_does_not_steal_track_and_expired_ids_stay_retired(self):
        original, = self.tracker.update([box(20)], 1, 0)
        far, = self.tracker.update([box(800)], 22, 0.7)
        self.assertNotEqual(original, far)
        self.assertEqual(self.tracker.update([box(20)], 30, 1.0), [original])
        new, = self.tracker.update([box(20)], 90, 3.0)
        self.assertNotEqual(original, new)

    def test_duplicate_and_alliance_isolation(self):
        ids = self.tracker.update([box(50), box(50), box(50, label="red")], 0, 0)
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual([self.tracker.tracks[i]["overflow"] for i in ids], [False, True, False])


def square(x, y=20, size=30):
    return np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]], np.float32)


class GeometryTests(unittest.TestCase):
    def test_scale_and_perspective_invariance(self):
        import cv2
        for scale in (0.5, 2, 4):
            camera = np.array([[scale, 0.2, 50], [0, scale, 10], [0, 0.003, 1]])
            def project(poly):
                image = cv2.perspectiveTransform(poly[:, None], camera)
                return project_polygon(image, np.linalg.inv(camera))
            for gap in (2, 5):
                contact, distance = robot_contact(project(square(20)), project(square(50 + gap)))
                self.assertEqual(contact, gap == 2)
                self.assertAlmostEqual(distance, gap, places=3)

    def test_corner_gap_and_intersection(self):
        self.assertTrue(robot_contact(square(0), square(32, 52))[0])
        self.assertFalse(robot_contact(square(0), square(33, 53))[0])
        self.assertTrue(robot_contact(square(0), square(28))[0])
        self.assertEqual(polygon_min_distance(square(0), square(10)), 0)
        self.assertAlmostEqual(polygon_min_distance(square(0), square(102)), 72)

    def test_ambiguous_overlap_cannot_rearm_contact(self):
        self.assertIsNone(robot_contact(square(0), square(2))[0])
        events = ContactEvents()
        alerts = []
        for i in range(10):
            unclear = 3 <= i < 7
            alerts.extend(events.update(i / 10, {1, 2}, {} if unclear else {(2, 1): [1]},
                                        {(1, 2)} if unclear else set()))
        self.assertEqual(alerts, [((2, 1), 1)])

    def test_bad_projection_falls_back(self):
        self.assertIsNone(project_polygon(square(10), None))
        self.assertIsNone(project_polygon(square(10), np.zeros((3, 3))))
        horizon = np.eye(3)
        horizon[2] = [1, 0, -20]
        self.assertIsNone(project_polygon(square(10), horizon))

    def test_field_boundaries(self):
        self.assertTrue(near_wall(square(2), 650, 320))
        self.assertFalse(near_wall(square(5), 650, 320))
        self.assertTrue(near_wall(square(619), 650, 320))
        self.assertFalse(near_wall(square(40, 400), 650, 320))


if __name__ == "__main__":
    unittest.main()
