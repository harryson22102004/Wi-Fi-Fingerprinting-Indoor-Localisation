import unittest
from fingerprint.localizer import FingerprintLocalizer, mean_localisation_error

class LocalizerTests(unittest.TestCase):
    def setUp(self):
        self.model = FingerprintLocalizer(3).fit(
            [[-40, -60], [-50, -50], [-70, -40]],
            [(0, 0), (1, 0), (2, 0)])

    def test_nearest_fingerprint(self):
        self.assertEqual(self.model.predict_one([-41, -59]), (0, 0))

    def test_error_metric(self):
        self.assertAlmostEqual(mean_localisation_error([(0, 0), (1, 1)], [(0, 0), (1, 0)]), 0.5)

    def test_predict_before_fit(self):
        with self.assertRaises(RuntimeError):
            FingerprintLocalizer().predict_one([1, 2])

if __name__ == "__main__":
    unittest.main()
