import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from zip_abm.config import Config
from zip_abm.freight.clustering import weighted_kmeans
from zip_abm.freight.demand import ordinal_probs
from zip_abm.freight.emissions import EmissionModel


class CoreModelTests(unittest.TestCase):
    def test_ordinal_probabilities_are_valid(self):
        n = 4
        probs = ordinal_probs(
            np.array([0, 1, 0, 1]),
            np.array([24, 36, 58, 72]),
            np.zeros(n),
            np.array([0, 1, 0, 0]),
            np.array([0, 0, 1, 0]),
            np.array([1, 2, 3, 4]),
            np.array([0, 1, 2, 1]),
        )
        self.assertEqual(probs.shape, (n, 5))
        self.assertTrue(np.all(probs >= 0))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))

    def test_weighted_kmeans_edge_cases_are_deterministic(self):
        rng = np.random.default_rng(11)
        empty = weighted_kmeans(np.empty((0, 2)), np.empty(0), 2, rng)
        self.assertEqual(empty.size, 0)
        points = np.array([[0.0, 0.0], [0.1, 0.1], [10.0, 10.0]])
        labels = weighted_kmeans(points, np.ones(3), 1, rng)
        self.assertTrue(np.array_equal(labels, np.zeros(3, dtype=np.int32)))

    def test_emissions_preserve_distance_and_time_units(self):
        cfg = Config(n_agents=1)
        model = EmissionModel(cfg)
        one_mile = model.move_emissions("van", speed_mph=20, miles=1)
        self.assertAlmostEqual(one_mile["CO2"], cfg.van_factors[20]["CO2"])
        idle_minute = model.van_idling_emissions(60)
        self.assertAlmostEqual(idle_minute["CO2"], 0.0128)

    def test_config_uses_local_project_outputs(self):
        cfg = Config(n_agents=1)
        package_root = Path(__file__).resolve().parents[1]
        self.assertTrue(cfg.outputs_dir.is_relative_to(package_root))
        self.assertTrue(cfg.cache_dir.is_relative_to(package_root))


class PublicationTests(unittest.TestCase):
    def test_release_has_no_private_paths_or_scaffolding(self):
        root = Path(__file__).resolve().parents[1]
        machine_path = r"[A-Za-z]:\\(?:Users\\" + "far" + "di|Prog" + "ramming)"
        terms = [
            "Chat" + "GPT",
            "Open" + "AI",
            "Co" + "dex",
            "Clau" + "de",
            "Gem" + "ini",
            "ace" + "_tools",
            "/mnt" + "/data",
        ]
        pattern = re.compile("(?:" + machine_path + "|" + "|".join(terms) + ")", re.I)
        hits = []
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".py", ".md", ".toml", ".txt", ".csv", ".cff"}:
                if pattern.search(path.read_text(encoding="utf-8", errors="ignore")):
                    hits.append(str(path.relative_to(root)))
        self.assertEqual(hits, [])

    def test_release_has_no_large_or_forbidden_data_files(self):
        root = Path(__file__).resolve().parents[1]
        forbidden_suffixes = {".gpkg", ".shp", ".dbf", ".tif", ".graphml", ".pkl", ".joblib", ".zip"}
        large = []
        forbidden = []
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.stat().st_size > 10 * 1024 * 1024:
                large.append(str(path.relative_to(root)))
            if path.suffix.lower() in forbidden_suffixes:
                forbidden.append(str(path.relative_to(root)))
        self.assertEqual(large, [])
        self.assertEqual(forbidden, [])


if __name__ == "__main__":
    unittest.main()
