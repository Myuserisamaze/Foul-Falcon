import unittest

from contact_events import ContactEvents, advance_phase


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.engine = ContactEvents()
        self.t = 0.0

    def replay(self, sequence):
        # C = touching, S = separated, ? = occluded, R = cached redraw
        alerts = []
        for frame in sequence:
            if frame != "R":
                self.t += 0.1
            visible = {1} if frame == "?" else {1, 2}
            contacts = {(1, 2): [2]} if frame in "CR" else {}
            alerts.extend(self.engine.update(self.t, visible, contacts))
        return alerts

    def test_redraws_are_not_observations(self):
        self.assertEqual(self.replay("CRRRCRRR"), [])
        self.assertEqual(self.replay("C"), [((1, 2), 2)])

    def test_continuous_contact(self):
        self.assertEqual(len(self.replay("C" * 90)), 1)

    def test_release_requires_visible_separation(self):
        self.assertEqual(len(self.replay("CCCSS???SSCCCSSSCCC")), 2)

    def test_gap_breaks_partial_evidence(self):
        self.replay("CC")
        self.t += 1
        self.assertEqual(self.replay("CC"), [])
        self.assertEqual(len(self.replay("CSS")), 1)
        self.t += 1
        self.assertEqual(self.replay("SCCC"), [])

    def test_reset_and_rewind(self):
        self.replay("CCC")
        self.engine.clear()
        self.t = 0.0
        self.assertEqual(len(self.replay("CCC")), 1)

    def test_independent_pairs_and_late_eligibility(self):
        pairs = {(1, 2): [], (1, 3): [3]}
        for t in (0, 0.1):
            self.assertFalse(self.engine.update(t, {1, 2, 3}, pairs))
        self.assertEqual(self.engine.update(0.2, {1, 2, 3}, pairs), [((1, 3), 3)])
        pairs[1, 2] = [1]
        self.assertEqual(self.engine.update(0.3, {1, 2, 3}, pairs), [((1, 2), 1)])

    def test_phase_clock_preserves_overshoot(self):
        phases = {"AUTO": 20, "WAITING": 4, "TRANSITION": 10}
        self.assertEqual(advance_phase("AUTO", 10, 30, phases), ("WAITING", 30, 4))
        self.assertEqual(advance_phase("AUTO", 10, 35, phases), ("TRANSITION", 34, 9))
        self.assertEqual(advance_phase("AUTO", 10, 44, phases), ("MATCH_OVER", None, 0))


if __name__ == "__main__":
    unittest.main()
