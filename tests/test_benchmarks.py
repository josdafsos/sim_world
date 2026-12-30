"""Verify benchmark workloads without putting machine-specific timing limits in CI."""

import argparse
import gzip
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.maps import MAPS, SIZES, encode, read_map, restore_world, tiles
from benchmarks.paths import add_json_argument, new_result, result_path, write_result
from benchmarks.profile_simulation import profile_case
from benchmarks.simulation import DEFAULT_DAYS, advance, cases, comparison, outcome, run_sample, scenario
from benchmarks.work import BASELINE, compare, count_work, measure
from tests.support import SimulationTest


class BenchmarkTests(SimulationTest):
    def test_local_reports_round_trip_and_refuse_overwrite(self):
        parser = argparse.ArgumentParser()
        add_json_argument(parser)
        with TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            with patch("benchmarks.paths.RESULTS_DIR", results), patch("builtins.print"):
                path = parser.parse_args(["--json", "after.json"]).json
                self.assertEqual(path, results / "after.json")
                write_result(path, {"days": 60})
                with self.assertRaises(argparse.ArgumentTypeError):
                    new_result("after.json")
                with self.assertRaises(FileExistsError):
                    write_result(path, {})
                self.assertEqual(json.loads(result_path("after.json").read_text()), {"days": 60})

    def test_explicit_paths_bypass_local_results(self):
        for value in ("./after.json", "benchmarks/baseline.json", str(BASELINE)):
            with self.subTest(value=value):
                self.assertEqual(result_path(value), Path(value))

    def test_saved_maps_restore_exactly_with_water_and_plants(self):
        self.assertEqual(set(SIZES), {30, 50, 100})
        for size in SIZES:
            with self.subTest(size=size):
                snapshot, _ = read_map(size)
                world = restore_world(snapshot)
                self.assertEqual(world.map_size, (size, size))
                self.assertEqual(encode(tiles(world)), encode(snapshot["tiles"]))
                self.assertFalse(world.creatures)
                self.assertIsNone(world.screen)
                self.assertTrue(np.any(world.water_source_mat))
                self.assertTrue(np.any(world.water_relative_height))
                self.assertTrue(np.any(world.vegetation_presence_map))
                self.assertEqual(len(set(map(tuple, snapshot["starts"]))), 10)

    def test_changed_map_is_rejected(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "manifest.json").write_bytes((MAPS / "manifest.json").read_bytes())
            (directory / "30.json.gz").write_bytes(gzip.compress(b"{}"))
            with self.assertRaisesRegex(ValueError, "has changed"):
                read_map(30, directory)

    def test_equal_day_workloads_repeat_without_mutating_the_map_or_rng(self):
        snapshot, _ = read_map(30)
        original = encode(snapshot)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        for with_cows in (False, True):
            with self.subTest(with_cows=with_cows):
                timing, first = run_sample(snapshot, with_cows, 2)
                _, second = run_sample(snapshot, with_cows, 2)
                self.assertEqual(first, second)
                self.assertEqual(first["creature_turns"], 8 if with_cows else 0)
                self.assertEqual(first["actions"] > 0, with_cows)
                self.assertEqual(timing["turn_ns"] > 0, with_cows)
                self.assertEqual(encode(snapshot), original)
                self.assertEqual(random.getstate(), python_state)
                np.testing.assert_equal(np.random.get_state(), numpy_state)

    def test_profile_preserves_workload_and_separates_creature_turns(self):
        snapshot, digest = read_map(30)
        for with_cows in (False, True):
            with self.subTest(with_cows=with_cows):
                _, expected = run_sample(snapshot, with_cows, 1)
                expected["map_sha256"] = digest
                result = profile_case(30, with_cows, 1, 1, expected)
                phases = result["phase_ms_per_day"]
                self.assertAlmostEqual(sum(phases.values()), result["ms_per_day"])
                self.assertEqual(phases["observations"] > 0, with_cows)
                self.assertEqual(phases["other_turn"] > 0, with_cows)
                functions = {row["function"] for row in result["profile"]}
                self.assertIn("prepare_growth", functions)
                self.assertEqual("get_current_obs" in functions, with_cows)

    def test_comparison_flags_different_work_even_when_time_improves(self):
        baseline = dict(map_sha256="map", final_sha256="end", actions=100,
                        creature_turns=4, ms_per_day=10.0)
        faster = dict(baseline, ms_per_day=8.0)
        self.assertEqual(comparison(faster, baseline), "-20.0%")
        for key in ("map_sha256", "actions", "creature_turns", "final_sha256"):
            self.assertEqual(comparison({**faster, key: None}, baseline), "changed")

    def test_one_day_work_budgets_preserve_results_without_a_timer(self):
        snapshot, _ = read_map(30)
        for with_cows in (False, True):
            with self.subTest(with_cows=with_cows):
                with scenario(snapshot, with_cows) as (world, agent):
                    turns, _ = advance(world, 1)
                    expected = outcome(world, agent.actions, turns, decimals=8)
                with (patch("benchmarks.simulation.perf_counter_ns", side_effect=AssertionError),
                      patch("simulation.world.time") as clock):
                    result = measure(30, with_cows, 1)
                    self.assertEqual(result, measure(30, with_cows, 1))
                    clock.perf_counter.assert_not_called()
                self.assertEqual({key: result[key] for key in expected}, expected)
                work = result["work"]
                # First-day ceilings keep the small CI test independent of the
                # duration of the full 60-day run. Improvements can go below them.
                limits = {
                    "mask_scans": 4, "mask_cells": 4 * 30 * 30,
                    "water_pads": 2, "water_pad_cells": 2 * 30 * 30,
                    "plant_sums": 298, "plant_sum_cells": 298 * 25,
                    "plant_random_draws": 7934 if with_cows else 7906,
                    "observations": 398 if with_cows else 0,
                    "movement_costs": 3688 if with_cows else 0,
                    "tile_lookups": 3777 if with_cows else 0,
                    "stack_probes": 98791 if with_cows else 0,
                }
                self.assertEqual(work.keys(), limits.keys())
                for key, limit in limits.items():
                    self.assertLessEqual(work[key], limit, key)

    def test_lookup_counts_early_returns_and_ignores_unrelated_iterations(self):
        # Exercise the counter independently of the world's choice of lookup algorithm.
        world = SimpleNamespace(creatures=[1, 2, 3])
        world.get_creature_on_tile = lambda tile: next((c for c in world.creatures if c == tile), None)
        with count_work(world) as work:
            self.assertEqual(world.get_creature_on_tile(1), 1)
            self.assertEqual(work["stack_probes"], 1)
            self.assertEqual(sum(world.creatures), 6)
            self.assertIsNone(world.get_creature_on_tile(4))
            self.assertEqual(work["tile_lookups"], 2)
            self.assertEqual(work["stack_probes"], 4)

    def test_work_budgets_reject_regressions_and_changed_workloads(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.assertEqual(baseline["days"], DEFAULT_DAYS)
        self.assertEqual(list(baseline["cases"]), [name for name, _, _ in cases()])
        case = baseline["cases"]["30x30 random"]
        self.assertEqual(compare(case, case), (True, []))
        work = dict(case["work"])
        work["stack_probes"] -= 1
        improved = dict(case, work=work)
        self.assertTrue(compare(improved, case)[0])
        for key in ("map_sha256", "actions", "creature_turns", "final_cows", "final_sha256"):
            self.assertFalse(compare({**improved, key: None}, case)[0])
        work["observations"] += 1
        self.assertFalse(compare(improved, case)[0])
        del work["observations"]
        self.assertFalse(compare(improved, case)[0])
