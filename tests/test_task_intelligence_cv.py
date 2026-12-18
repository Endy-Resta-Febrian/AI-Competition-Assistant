"""Phase 19.10: K-fold out-of-fold training helpers."""
import unittest

import numpy as np

from src.task_intelligence import cv_blend as cv


class CvBlendTests(unittest.TestCase):
    def setUp(self):
        r = np.random.RandomState(0)
        self.y = r.randint(0, 4, 400)
        self.groups = r.randint(0, 120, 400).astype(str)

    def test_folds_partition_rows(self):
        for g in (None, self.groups):
            sp = cv.make_folds(self.y, g, 5, 1)
            va = np.concatenate([v for _, v in sp])
            self.assertEqual(sorted(va.tolist()), list(range(400)))
            for tr, v in sp:
                self.assertFalse(set(tr) & set(v))

    def test_group_folds_never_split_a_group(self):
        for tr, v in cv.make_folds(self.y, self.groups, 5, 1):
            self.assertFalse(set(self.groups[tr]) & set(self.groups[v]))

    def test_hill_climb_prefers_the_better_model(self):
        r = np.random.RandomState(1)
        good = np.eye(4)[self.y] * 0.7 + 0.075
        bad = r.dirichlet(np.ones(4), 400)
        w = cv.hill_climb({"good": good, "bad": bad}, self.y)
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertGreater(w["good"], w["bad"])
        self.assertLess(cv.logloss(cv.blend({"good": good, "bad": bad}, w), self.y), cv.logloss(bad, self.y))

    def test_class_weights_favour_rare_classes(self):
        y = np.array([0] * 90 + [1] * 10)
        cw = cv._class_weights(y, 2)
        self.assertGreater(cw[1], cw[0])


if __name__ == "__main__":
    unittest.main()
