"""Queue scheduling, residency, limits and warmup using an injected fake synthesizer (no ONNX)."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

from tests._helpers import FakeSynthesizer, make_manager

from ttswebui.engine import ConcurrencyFullError, WARMUP_TEXT


def wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


class Job:
    """One manager.use() call on a background thread that holds its slot until released."""

    def __init__(self, test: unittest.TestCase, manager, name: str, admissions: list, errors: list) -> None:
        self.manager = manager
        self.name = name
        self.admissions = admissions
        self.errors = errors
        self.release = threading.Event()
        self.entered = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        test.addCleanup(self.release.set)

    def _run(self) -> None:
        try:
            with self.manager.use(self.name) as (model_id, _synth):
                self.admissions.append(model_id)
                self.entered.set()
                self.release.wait(15)
        except Exception as exc:  # noqa: BLE001 - recorded for assertions
            self.errors.append(exc)
            self.entered.set()

    def wait_entered(self, timeout: float = 5.0) -> None:
        if not self.entered.wait(timeout):
            raise AssertionError(
                f"job {self.name!r} was not admitted (admissions={self.admissions}, "
                f"pending={self.manager.pending_count})"
            )

    def join(self, timeout: float = 10.0) -> None:
        self.release.set()
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise AssertionError(f"job {self.name!r} did not finish")


class SchedulingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bv2sched_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def start(self, manager, name: str, admissions: list, errors: list) -> Job:
        return Job(self, manager, name, admissions, errors)

    def test_health_fields(self) -> None:
        manager, base_dir, ft_dir, _ = make_manager(
            self.tmp, workers=2, resident_models=3, concurrency=4, auto_schedule=True
        )
        health = manager.health()
        self.assertEqual(health["model"], "base")
        self.assertEqual(health["concurrency"], 4)
        self.assertEqual(health["workers"], 2)
        self.assertEqual(health["resident_models"], 3)
        self.assertIs(health["auto_schedule"], True)
        self.assertEqual(health["loaded_models"], [])
        self.assertTrue({"base", "ft_a", "ft_b"} <= set(health["available_models"]))
        self.assertEqual(health["model_dir"], str(base_dir))
        self.assertEqual(health["finetuned_dir"], str(ft_dir))

    def test_invalid_limits_rejected(self) -> None:
        for kwargs in (
            {"workers": 0},
            {"workers": 9},
            {"resident_models": 0},
            {"resident_models": 9},
            {"concurrency": 0},
            {"concurrency": 256},
            {"workers": 2, "concurrency": 1},
            {"auto_schedule": "yes"},
        ):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                with self.assertRaises(ValueError):
                    make_manager(self.tmp, **kwargs)

    def test_default_fifo_dispatches_in_arrival_order(self) -> None:
        manager, *_ = make_manager(self.tmp, workers=1, resident_models=2, concurrency=6)
        admissions: list[str] = []
        errors: list[Exception] = []

        t0 = self.start(manager, "base", admissions, errors)
        t0.wait_entered()
        t1 = self.start(manager, "ft_a", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 1))
        t2 = self.start(manager, "ft_b", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 2))
        self.assertEqual(admissions, ["base"])

        t0.release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 2))
        self.assertEqual(admissions, ["base", "ft_a"])
        t1.release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 3))
        self.assertEqual(admissions, ["base", "ft_a", "ft_b"])
        t2.release.set()
        for job in (t0, t1, t2):
            job.thread.join(10)
        self.assertEqual(errors, [])

    def test_fifo_skips_blocked_head_to_run_admissible_resident_job(self) -> None:
        manager, *_ = make_manager(self.tmp, workers=2, resident_models=1, concurrency=6)
        admissions: list[str] = []
        errors: list[Exception] = []

        t0 = self.start(manager, "base", admissions, errors)
        t0.wait_entered()  # occupies worker slot 1; base is the only resident model
        blocked = self.start(manager, "ft_a", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 1))
        # ft_a cannot load while the sole resident slot is busy, so it must wait.

        head_of_line = self.start(manager, "base", admissions, errors)
        self.assertTrue(wait_until(lambda: len(admissions) == 2))
        self.assertEqual(admissions, ["base", "base"])
        self.assertEqual(manager.pending_count, 1)  # ft_a still waiting

        t0.release.set()
        head_of_line.release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 3))
        self.assertEqual(admissions, ["base", "base", "ft_a"])
        self.assertEqual(manager.pending_count, 0)
        blocked.join()
        self.assertEqual(errors, [])

    def test_auto_schedule_prefers_backlogged_model(self) -> None:
        manager, *_ = make_manager(
            self.tmp, workers=1, resident_models=1, concurrency=6, auto_schedule=True
        )
        admissions: list[str] = []
        errors: list[Exception] = []

        t0 = self.start(manager, "base", admissions, errors)
        t0.wait_entered()
        base_next = self.start(manager, "base", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 1))
        a1 = self.start(manager, "ft_a", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 2))
        a2 = self.start(manager, "ft_a", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 3))

        t0.release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 2))
        self.assertEqual(admissions, ["base", "ft_a"], "backlog of 2 should beat the resident job")
        a1.release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 3))
        self.assertEqual(admissions[2], "ft_a")
        a2.release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 4))
        self.assertEqual(admissions[3], "base")
        base_next.release.set()
        for job in (t0, base_next, a1, a2):
            job.thread.join(10)
        self.assertEqual(errors, [])

    def test_same_queue_under_default_fifo_keeps_resident_job_first(self) -> None:
        manager, *_ = make_manager(
            self.tmp, workers=1, resident_models=1, concurrency=6, auto_schedule=False
        )
        admissions: list[str] = []
        errors: list[Exception] = []

        t0 = self.start(manager, "base", admissions, errors)
        t0.wait_entered()
        base_next = self.start(manager, "base", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 1))
        a1 = self.start(manager, "ft_a", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 2))
        a2 = self.start(manager, "ft_a", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 3))

        t0.release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 2))
        self.assertEqual(admissions, ["base", "base"])
        base_next.release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 3))
        self.assertEqual(admissions[2], "ft_a")
        a1.release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 4))
        self.assertEqual(admissions[3], "ft_a")
        a2.release.set()
        for job in (t0, base_next, a1, a2):
            job.thread.join(10)
        self.assertEqual(errors, [])

    def _aging_scenario(self, subdir: str, aging_seconds: float | None) -> str:
        """Queue an older non-resident request, then a newer resident one; return the second admission."""
        import ttswebui.engine as engine_module

        manager, *_ = make_manager(
            self.tmp / subdir, workers=1, resident_models=1, concurrency=6, auto_schedule=True
        )
        admissions: list[str] = []
        errors: list[Exception] = []
        context = (
            mock.patch.object(engine_module, "AUTO_SCHEDULE_AGING_SECONDS", aging_seconds)
            if aging_seconds is not None
            else nullcontext()
        )
        with context:
            t0 = self.start(manager, "base", admissions, errors)
            t0.wait_entered()
            non_resident_job = self.start(manager, "ft_a", admissions, errors)
            self.assertTrue(wait_until(lambda: manager.pending_count == 1))
            time.sleep(0.15)  # older than one short tick, far below the real 20s threshold
            resident_job = self.start(manager, "base", admissions, errors)
            self.assertTrue(wait_until(lambda: manager.pending_count == 2))

            t0.release.set()
            self.assertTrue(wait_until(lambda: len(admissions) == 2))
            second = admissions[1]

            non_resident_job.release.set()
            resident_job.release.set()
            self.assertTrue(wait_until(lambda: len(admissions) == 3))
            for job in (t0, resident_job, non_resident_job):
                job.thread.join(10)
        self.assertEqual(errors, [])
        return second

    def test_auto_schedule_waiting_ages_boost_starved_model(self) -> None:
        # Default 10s tick: 0.15s of waiting gives no boost, so the resident job wins.
        self.assertEqual(self._aging_scenario("fresh", None), "base")
        # Short 0.05s tick: the older non-resident request gains +2..4 boost and wins.
        self.assertEqual(self._aging_scenario("aged", 0.05), "ft_a")

    def test_auto_schedule_threshold_scales_with_workers(self) -> None:
        manager, *_ = make_manager(
            self.tmp, workers=4, resident_models=1, concurrency=10, auto_schedule=True
        )
        admissions: list[str] = []
        errors: list[Exception] = []

        holds = []
        for _ in range(4):
            job = self.start(manager, "base", admissions, errors)
            job.wait_entered()
            holds.append(job)
        self.assertEqual(admissions, ["base"] * 4)

        resident_job = self.start(manager, "base", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 1))
        a_jobs = []
        for expected in (2, 3, 4):
            job = self.start(manager, "ft_a", admissions, errors)
            self.assertTrue(wait_until(lambda: manager.pending_count == expected))
            a_jobs.append(job)

        # Only one base hold finishes: ft_a has 3 pending < max(2, workers)=4, so the resident
        # base job is admitted first instead of switching models.
        holds[0].release.set()
        self.assertTrue(wait_until(lambda: len(admissions) == 5))
        self.assertEqual(admissions[4], "base")

        for job in [*holds[1:], resident_job, *a_jobs]:
            job.release.set()
        for job in [*holds, resident_job, *a_jobs]:
            job.thread.join(10)
        self.assertEqual(errors, [])
        self.assertEqual(admissions.count("ft_a"), 3)

    def test_auto_schedule_liveness_fallback_with_empty_cache(self) -> None:
        manager, *_ = make_manager(
            self.tmp, workers=1, resident_models=1, concurrency=2, auto_schedule=True
        )
        admissions: list[str] = []
        errors: list[str] = []

        def run():
            try:
                with manager.use("base") as (model_id, _synth):
                    admissions.append(model_id)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(5)
        self.assertFalse(thread.is_alive(), "single request on empty cache deadlocked")
        self.assertEqual(admissions, ["base"])
        self.assertEqual(errors, [])

    def test_lru_eviction_of_idle_models(self) -> None:
        manager, base_dir, _ft_dir, instances = make_manager(
            self.tmp, workers=1, resident_models=2, concurrency=2
        )

        def use_once(name: str) -> None:
            with manager.use(name) as (_model_id, _synth):
                pass

        use_once("base")
        self.assertEqual(manager.loaded_model_ids, ["base"])
        use_once("ft_a")
        self.assertEqual(manager.loaded_model_ids, ["base", "ft_a"])
        base_instance = next(item for item in instances if item.model_dir.resolve() == base_dir.resolve())

        use_once("ft_b")
        self.assertEqual(manager.loaded_model_ids, ["ft_a", "ft_b"])
        self.assertTrue(base_instance.closed, "idle LRU model should be closed on eviction")
        self.assertEqual(manager._running, 0)

    def test_concurrency_limit_and_auto_queue(self) -> None:
        manager, *_ = make_manager(self.tmp, workers=1, resident_models=1, concurrency=2)
        admissions: list[str] = []
        errors: list[Exception] = []

        t0 = self.start(manager, "base", admissions, errors)
        t0.wait_entered()
        queued = self.start(manager, "base", admissions, errors)
        self.assertTrue(wait_until(lambda: manager.pending_count == 1))

        with self.assertRaises(ConcurrencyFullError):
            with manager.use("base"):
                pass

        t0.release.set()
        queued.wait_entered()
        self.assertEqual(admissions, ["base", "base"])
        queued.release.set()
        t0.thread.join(10)
        queued.thread.join(10)
        self.assertEqual(errors, [])
        self.assertEqual(manager.pending_count, 0)
        self.assertEqual(manager._running, 0)

    def test_model_load_failure_propagates_and_server_keeps_working(self) -> None:
        def factory(path):
            if Path(path).name == "ft_b":
                raise RuntimeError("boom loading ft_b")
            return FakeSynthesizer(path)

        manager, *_ = make_manager(
            self.tmp, workers=1, resident_models=1, concurrency=2, factory=factory
        )
        with self.assertRaisesRegex(RuntimeError, "boom loading ft_b"):
            with manager.use("ft_b"):
                pass
        self.assertEqual(manager.pending_count, 0)
        self.assertEqual(manager._running, 0)

        with manager.use("base") as (model_id, _synth):
            self.assertEqual(model_id, "base")
        self.assertEqual(manager.loaded_model_ids, ["base"])

    def test_warmup_uses_default_model_and_releases_slot(self) -> None:
        manager, _base_dir, _ft_dir, instances = make_manager(
            self.tmp, workers=1, resident_models=1, concurrency=2, auto_schedule=True
        )
        elapsed = manager.warmup()
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(manager.loaded_model_ids, ["base"])
        self.assertEqual(instances[0].calls[0][0], WARMUP_TEXT)
        self.assertEqual(manager._running, 0)
        self.assertEqual(manager.pending_count, 0)


if __name__ == "__main__":
    unittest.main()
