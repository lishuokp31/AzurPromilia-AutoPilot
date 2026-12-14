"""不漏报优先（高召回）策略回归测试。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from skibo.ui_preferences import PreferencesError, UiPreferences
from src.perception.minimap_icon_v2 import (
    MinimapIconV2Detector,
    THROTTLE_RECOVERY_STREAK,
    THROTTLE_SLOW_STREAK,
)
from src.perception.recall_policy import ENV_KEY, resolve_recall_priority
from src.perception.world_range import WorldRangeProbe, WorldRangeReading, WorldRangeResult


class RecallPolicyTests(unittest.TestCase):
    def test_resolution_priority_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(ENV_KEY, None)
                self.assertTrue(resolve_recall_priority(root=root))
                self.assertFalse(resolve_recall_priority(False, root=root))
                pref = root / "config" / "ui_preferences.json"
                pref.parent.mkdir(parents=True, exist_ok=True)
                pref.write_text(json.dumps({"recall_priority": False}), encoding="utf-8")
                self.assertFalse(resolve_recall_priority(root=root))
                os.environ[ENV_KEY] = "1"
                self.assertTrue(resolve_recall_priority(root=root))
                self.assertFalse(resolve_recall_priority(False, root=root))

    def test_ui_preferences_validates_recall_priority(self):
        with TemporaryDirectory() as tmp:
            store = UiPreferences(tmp)
            self.assertTrue(store.read()["recall_priority"])
            self.assertFalse(store.patch({"recall_priority": False})["recall_priority"])
            self.assertTrue(store.patch({"recall_priority": True})["recall_priority"])
            with self.assertRaises(PreferencesError):
                store.patch({"recall_priority": "yes"})


class V2RecallDetectorTests(unittest.TestCase):
    def _make_stub_detector(self, *, recall_priority: bool):
        det = MinimapIconV2Detector.__new__(MinimapIconV2Detector)
        det.recall_priority = recall_priority
        det.VERSION = "minimap-icon-v2"
        det.scales = (128,)
        det.max_candidates = 16 if recall_priority else 8
        det.objectness_threshold = 0.5
        det.negative_probability_threshold = 0.5
        det.suspect_objectness_threshold = 0.25 if recall_priority else 0.35
        det.suspect_special_threshold = 0.25 if recall_priority else 0.35
        det.refine_candidates = 4 if recall_priority else 2
        det.refine_trigger_special = 0.15 if recall_priority else 0.20
        det.egg_probability_threshold = 0.55
        det.min_interval_seconds = 0.25 if recall_priority else 0.5
        det.slow_frame_seconds = 0.2
        det.rejected = []
        det.detected_eggs = []
        det.last_diagnostics = {}
        det._last_inference_at = None
        det._throttle_active = False
        det._slow_streak = 0
        det._fast_streak = 0
        det._last_frame_seconds = 0.0
        return det

    def test_v2_exposes_detected_eggs_only_in_recall_priority(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        proposals = [{"center": (160.0, 120.0), "source": "purple_component"}]
        fake_obj = np.array([0.92], dtype=np.float32)
        fake_probs = np.array([[0.88, 0.04, 0.05, 0.03]], dtype=np.float32)
        fake_off = np.zeros((1, 2), dtype=np.float32)

        for flag, expected_len in ((True, 1), (False, 0)):
            det = self._make_stub_detector(recall_priority=flag)
            det._infer = lambda ch, desc: (fake_obj, fake_probs, fake_off, 0.01)
            with patch("src.perception.minimap_icon_v2.propose_special_centers", return_value=proposals), \
                 patch("src.perception.minimap_icon_v2.ambiguous_glare_evidence", return_value=None):
                found = det.detect(frame, world_visible=True)
            self.assertEqual(found, [])
            self.assertEqual(len(det.detected_eggs), expected_len)
            self.assertEqual(det.last_diagnostics["detected_eggs"], expected_len)

    def test_v2_throttle_requires_streak_and_recovers(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        proposals = [{"center": (160.0, 120.0), "source": "purple_component"}]
        fake_obj = np.array([0.1], dtype=np.float32)
        fake_probs = np.array([[0.1, 0.1, 0.1, 0.7]], dtype=np.float32)
        fake_off = np.zeros((1, 2), dtype=np.float32)

        det = self._make_stub_detector(recall_priority=True)
        det._infer = lambda ch, desc: (fake_obj, fake_probs, fake_off, 0.01)

        clock = {"t": 10.0}
        step_dur = {"dt": 0.35}

        def fake_perf_counter():
            val = clock["t"]
            clock["t"] += step_dur["dt"]
            return val

        with patch("src.perception.minimap_icon_v2.propose_special_centers", return_value=proposals), \
             patch("src.perception.minimap_icon_v2.ambiguous_glare_evidence", return_value=None), \
             patch("src.perception.minimap_icon_v2.time.perf_counter", side_effect=fake_perf_counter):
            # Single slow frame must NOT lock throttling
            det.detect(frame, world_visible=True)
            self.assertFalse(det.throttle_active)
            # Slow streak activates throttling
            for _ in range(THROTTLE_SLOW_STREAK - 1):
                clock["t"] += 1.0
                det.detect(frame, world_visible=True)
            self.assertTrue(det.throttle_active)
            # Fast streak automatically recovers and clears throttle_active
            step_dur["dt"] = 0.01
            for _ in range(THROTTLE_RECOVERY_STREAK):
                clock["t"] += 1.0
                det.detect(frame, world_visible=True)
            self.assertFalse(det.throttle_active)


class WorldRangeAndJournalRecallTests(unittest.TestCase):
    def test_world_range_probe_interval_follows_recall_priority(self):
        fast = WorldRangeProbe(lambda **kw: [], recall_priority=True)
        slow = WorldRangeProbe(lambda **kw: [], recall_priority=False)
        self.assertEqual(fast.interval, WorldRangeProbe.RECALL_INTERVAL)
        self.assertEqual(slow.interval, WorldRangeProbe.INTERVAL)

    def test_world_buoy_single_frame_range_gate_follows_recall_priority(self):
        from src.map.discovery_journal import DiscoveryJournal

        class _Clock:
            def perf_counter(self):
                return 100.0

            def time(self):
                return 1700000100.0

        for flag, expected_specials in ((True, 1), (False, 0)):
            with TemporaryDirectory() as tmp:
                report = {}
                journal = DiscoveryJournal(
                    detector=SimpleNamespace(cnn_enabled=False, cnn_selected=False, detect=lambda *a, **k: []),
                    sightings=SimpleNamespace(records=[], directory=Path(tmp), path=Path(tmp) / "s.json"),
                    egg_path=Path(tmp) / "eggs.json",
                    map_id="sprout_valley",
                    units_per_meter=3.2768,
                    radius_m=60.0,
                    report=report,
                    log=lambda *a, **k: None,
                    ocr=None,
                    show_count=lambda *a, **k: None,
                    clock=_Clock(),
                    recall_priority=flag,
                )
                ctx = ("run1", "route1", "sprout_valley")
                source = {
                    "frame_id": "f1",
                    "captured_at": 100.0,
                    "icon_epoch": journal.shared_icon_epoch,
                    "run_id": "run1",
                    "route_id": "route1",
                    "map_id": "sprout_valley",
                }
                journal.register_icon_source(source)
                journal._shared_runtime.fixes[100.0] = {"position": [100.0, 200.0]}
                reading = WorldRangeReading("special", (500.0, 400.0), (480.0, 420.0, 40.0, 18.0), "140m", 140, 0.95)
                result = WorldRangeResult("f1", 100.0, ctx, journal.shared_icon_epoch, (reading,), "ok", {"special": 1})
                journal.accept_world_range(result)
                self.assertEqual(len(journal.sightings.records), expected_specials)


if __name__ == "__main__":
    unittest.main()
