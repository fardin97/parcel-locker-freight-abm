import csv
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from zip_abm.config import Config
from zip_abm.analysis.factorial_inference import (
    benjamini_hochberg,
    exact_paired_sign_flip,
    factorial_effect_projector,
    greenhouse_geisser_rm_test,
)
from zip_abm.freight.clustering import weighted_kmeans
from zip_abm.freight.demand import ordinal_probs
from zip_abm.freight.emissions import EmissionModel
from zip_abm.freight.trips import Leg, run_drive_legs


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

    def test_drive_edge_activity_is_prorated_across_midnight(self):
        class OneEdgeRouter:
            drive_edges_gdf = pd.DataFrame(
                {"speed_mph": [30.0], "length": [1609.344]}
            )

            @staticmethod
            def shortest_edges_congested(vehicle, origin, destination, start_t):
                return (
                    np.array([0], dtype=np.int32),
                    np.array([1609.344], dtype=np.float64),
                    120.0,
                )

        cfg = Config(n_agents=1)
        model = EmissionModel(cfg)
        edge_vmt = np.zeros(1)
        hourly_vmt = np.zeros((24, 1))
        hourly_co2 = np.zeros((24, 1))
        hourly_nox = np.zeros((24, 1))
        hourly_pm10 = np.zeros((24, 1))

        end_t, total_vmt, total_co2, total_nox, total_pm10 = run_drive_legs(
            cfg,
            OneEdgeRouter(),
            [Leg(mode_bin=6, vehicle="van", o_node=1, d_node=2, start_t=86340)],
            edge_vmt,
            hourly_vmt,
            model,
            edge_co2_kg_by_hour=hourly_co2,
            edge_nox_kg_by_hour=hourly_nox,
            edge_pm10_kg_by_hour=hourly_pm10,
        )

        self.assertEqual(end_t, 86460)
        self.assertAlmostEqual(total_vmt, 1.0)
        self.assertAlmostEqual(hourly_vmt[23, 0], 0.5)
        self.assertAlmostEqual(hourly_vmt[0, 0], 0.5)
        self.assertAlmostEqual(hourly_vmt.sum(), total_vmt)
        self.assertAlmostEqual(hourly_co2[23, 0], total_co2 / 2)
        self.assertAlmostEqual(hourly_co2[0, 0], total_co2 / 2)
        self.assertAlmostEqual(hourly_co2.sum(), total_co2)
        self.assertAlmostEqual(hourly_nox.sum(), total_nox)
        self.assertAlmostEqual(hourly_pm10.sum(), total_pm10)

    def test_config_uses_local_project_outputs(self):
        cfg = Config(n_agents=1)
        package_root = Path(__file__).resolve().parents[1]
        self.assertTrue(cfg.outputs_dir.is_relative_to(package_root))
        self.assertTrue(cfg.cache_dir.is_relative_to(package_root))


class FactorialInferenceTests(unittest.TestCase):
    def test_exact_sign_flip_enumerates_all_ten_seed_assignments(self):
        result = exact_paired_sign_flip(np.ones(10))
        self.assertEqual(result.permutations, 1024)
        self.assertAlmostEqual(result.mean_difference, 1.0)
        self.assertAlmostEqual(result.p_exact, 2 / 1024)

    def test_bh_adjustment_is_monotone_in_rank(self):
        adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.002, np.nan])
        np.testing.assert_allclose(adjusted[:4], [0.02, 0.04, 0.04, 0.008])
        self.assertTrue(np.isnan(adjusted[4]))
        with self.assertRaises(ValueError):
            benjamini_hochberg([0.01, np.inf])

    def test_factorial_projectors_are_orthogonal(self):
        main_a = factorial_effect_projector((3, 2), (0,))
        main_b = factorial_effect_projector((3, 2), (1,))
        interaction = factorial_effect_projector((3, 2), (0, 1))
        np.testing.assert_allclose(main_a @ main_b, 0.0, atol=1e-12)
        np.testing.assert_allclose(main_a @ interaction, 0.0, atol=1e-12)
        self.assertAlmostEqual(float(np.trace(main_a)), 2.0)
        self.assertAlmostEqual(float(np.trace(main_b)), 1.0)
        self.assertAlmostEqual(float(np.trace(interaction)), 2.0)

    def test_greenhouse_geisser_test_uses_subject_effect_error(self):
        rng = np.random.default_rng(528)
        subject_offsets = rng.normal(0.0, 2.0, size=(10, 1))
        cell_effect = np.array([0.0, 0.1, 1.0, 1.1, 2.0, 2.1])
        panel = subject_offsets + cell_effect + rng.normal(0.0, 0.2, size=(10, 6))
        result = greenhouse_geisser_rm_test(
            panel, level_counts=(3, 2), effect_axes=(0,)
        )
        self.assertEqual(result.n_subjects, 10)
        self.assertAlmostEqual(result.df1_uncorrected, 2.0)
        self.assertAlmostEqual(result.df2_uncorrected, 18.0)
        self.assertGreaterEqual(result.gg_epsilon, 0.5)
        self.assertLessEqual(result.gg_epsilon, 1.0)
        self.assertGreater(result.f_statistic, 100.0)
        self.assertLess(result.p_gg, 1e-8)


class PublicationTests(unittest.TestCase):
    def test_curated_results_preserve_headline_values(self):
        root = Path(__file__).resolve().parents[1]
        with (root / "results" / "factorial_effect_summary.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            effects = list(csv.DictReader(handle))
        self.assertEqual(len(effects), 14)
        preference = {row["city"]: row for row in effects if row["effect"] == "pl_pref"}
        self.assertAlmostEqual(
            float(preference["NYC"]["median_variance_share_pct"]),
            52.766783396603614,
        )
        self.assertAlmostEqual(
            float(preference["Seattle"]["median_variance_share_pct"]),
            71.18099771431613,
        )

        with (root / "results" / "main_factor_tradeoffs.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            tradeoffs = list(csv.DictReader(handle))
        self.assertEqual(len(tradeoffs), 18)
        preference_nox = [
            float(row["mean_system_nox_change_pct"])
            for row in tradeoffs
            if row["effect"] == "pl_pref"
        ]
        self.assertAlmostEqual(min(preference_nox), -84.58748964323999)
        self.assertAlmostEqual(max(preference_nox), -79.02560278975986)

    def test_public_evidence_is_aggregate_only(self):
        root = Path(__file__).resolve().parents[1]
        forbidden_columns = {
            "pid",
            "person_id",
            "order_id",
            "home_x",
            "home_y",
            "latitude",
            "longitude",
            "route_geometry",
            "receptor_id",
        }
        for path in (root / "results").glob("*.csv"):
            with path.open(encoding="utf-8", newline="") as handle:
                header = next(csv.reader(handle))
            self.assertFalse(
                forbidden_columns.intersection(header),
                f"row-level column found in {path.name}",
            )

    def test_relative_markdown_links_resolve(self):
        root = Path(__file__).resolve().parents[1]
        link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        missing = []
        for path in root.rglob("*.md"):
            for target in link_pattern.findall(path.read_text(encoding="utf-8")):
                target = target.strip().split("#", 1)[0]
                if not target or re.match(r"^[a-z]+://", target, re.I):
                    continue
                resolved = (path.parent / target).resolve()
                if not resolved.exists():
                    missing.append(f"{path.relative_to(root)} -> {target}")
        self.assertEqual(missing, [])

    def test_figure_and_proprietary_boundary_are_published(self):
        root = Path(__file__).resolve().parents[1]
        figure = root / "figures" / "factorial_results.png"
        self.assertTrue(figure.exists())
        self.assertGreater(figure.stat().st_size, 50_000)
        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertIn("private AERMOD integration", readme)
        self.assertIn("cannot be reproduced from this extraction alone", readme)
        self.assertNotIn("distance-decay", readme.lower())

    def test_source_manifest_has_valid_checksums(self):
        root = Path(__file__).resolve().parents[1]
        with (root / "results" / "SOURCE_MANIFEST.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 5)
        for row in rows:
            self.assertRegex(row["source_sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(row["publication_file"].startswith("results/"))
            self.assertTrue(row["transformation"].strip())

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
