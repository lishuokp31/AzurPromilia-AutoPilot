"""Offline map-overlay checks. Images, reviews and files are synthetic."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from skibo.game_map_overlay import MapRegistration
from skibo.game_map_window import hit_regions
from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime


class OverlayTests(unittest.TestCase):
    def test_qq_capture_keeps_only_the_bound_map_without_reading_frames(self):
        from skibo.game_map_overlay import GameMapOverlay, MapView

        overlay = GameMapOverlay(Path('.'), 'http://localhost/')
        view = MapView(123, (0, 0, 2560, 1440), 'island', (), 1.)
        gui = Mock()
        gui.GetForegroundWindow.return_value = 456
        source = Mock()
        source.invalid = False
        with patch.dict(sys.modules, {'win32gui': gui}), \
                patch('skibo.recording_observer.ManualWindowSource', return_value=source), \
                patch('skibo.game_map_overlay.is_qq_screenshot') as screenshot:
            for target, capture, keep in [((123, 1), True, True), ((123, 1), False, False),
                                          (None, True, False), ((789, 1), True, False)]:
                overlay.current = view
                source.foreground.return_value = target
                screenshot.return_value = capture
                observed = []
                def wait(_):
                    observed.append(overlay.current)
                    return len(observed) == 2
                with patch.object(overlay.stopped, 'wait', side_effect=wait):
                    overlay._observe()
                self.assertIs(observed[-1], view if keep else None)
        source.frame.assert_not_called()

    def test_only_qq_screenshot_process_holds_the_overlay(self):
        from skibo.overlay_focus import is_qq_screenshot

        process = Mock()
        process.GetWindowThreadProcessId.return_value = (7, 345)
        modules = {'win32process': process, 'pywintypes': Mock(error=RuntimeError)}
        with patch.dict(sys.modules, modules), patch('psutil.Process') as proc:
            proc.return_value.name.return_value = 'QQScreenShot.EXE'
            self.assertFalse(is_qq_screenshot(0))
            self.assertTrue(is_qq_screenshot(99))
            proc.assert_called_once_with(345)
            proc.return_value.name.return_value = 'QQ.exe'
            self.assertFalse(is_qq_screenshot(99))
            proc.side_effect = OSError()
            self.assertFalse(is_qq_screenshot(99))

    def test_topmost_is_verified_even_if_windows_reports_success(self):
        from skibo.game_map_window import promote_overlay

        flags = Mock(SWP_NOACTIVATE=16, SWP_NOOWNERZORDER=512, SWP_SHOWWINDOW=64,
                     SWP_NOSIZE=1, SWP_NOMOVE=2, HWND_TOPMOST=-1, HWND_NOTOPMOST=-2,
                     GWL_EXSTYLE=-20, WS_EX_TOPMOST=8)
        gui = Mock()
        gui.GetWindowLong.side_effect = [0, 8, 8]
        self.assertTrue(promote_overlay(gui, flags, 99, (640, 377, 2560, 1440)))
        calls = [call.args for call in gui.SetWindowPos.call_args_list]
        self.assertEqual(calls[0], (99, -1, 640, 377, 2560, 1440, 16 | 512 | 64))
        self.assertEqual([call[1] for call in calls], [-1, -2, -1])
        self.assertTrue(all(call[-1] == (16 | 512 | 1 | 2) for call in calls[1:]))
        gui.SetWindowPos.reset_mock()
        self.assertTrue(promote_overlay(gui, flags, 99))
        gui.SetWindowPos.assert_called_once_with(99, -1, 0, 0, 0, 0, 16 | 512 | 1 | 2)

    def test_fullscreen_capture_reopens_after_stall_and_resets_on_recovery(self):
        from skibo.game_map_overlay import GameMapOverlay

        overlay = GameMapOverlay(Path('.'), 'http://localhost/')
        source = Mock()
        good = np.full((1080, 1920, 3), 100, dtype=np.uint8)
        black = np.zeros_like(good)
        source.frame.side_effect = [(None, None), (good, 1.8), (black, 2.1), (None, None),
                                    (None, None), (good, 5.2)]
        with patch('skibo.game_map_overlay.time.perf_counter', side_effect=[1., 2.1, 3.3, 4.2]):
            self.assertIsNone(overlay._read_frame(source, (1, 2))[0])
            self.assertIs(overlay._read_frame(source, (1, 2))[0], good)
            self.assertIsNone(overlay._read_frame(source, (1, 2))[0])
            self.assertIsNone(overlay._read_frame(source, (1, 2))[0])
            source.close.assert_not_called()
            self.assertIsNone(overlay._read_frame(source, (1, 2))[0])
            source.close.assert_called_once()
            self.assertIs(overlay._read_frame(source, (1, 2))[0], good)

    def test_zoomed_adventure_map_retries_with_wider_viewport(self):
        from src.tasks.screen_state import ADVENTURE_MAP

        reg = MapRegistration.__new__(MapRegistration)
        reg.cv = cv2
        reg.previous_map = reg.thumbnail = reg.match = None
        reg.maps = Mock()
        reg.maps.names.return_value = ['island']
        reg.maps.get.return_value = Mock(world_size=(8192, 8192), base_image_path='base.png',
                                         source_path=Path('island.json'))
        reg.classifier = Mock()
        state = reg.classifier.classify.return_value
        state.is_bigmap, state.title_conflict = True, False
        state.map_level, state.map_name = ADVENTURE_MAP, 'island'
        registrar = Mock()
        registrar.last_inlier_span = (570, 340)
        registrar.solve_affine.side_effect = [None, np.eye(2, 3)]
        registrar.world_to_px.side_effect = lambda x, y, m: (480 + x, 270 - y)
        reg._registrar = Mock(return_value=registrar)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        match = reg.locate(frame)
        self.assertIsNotNone(match)
        self.assertEqual(registrar.solve_affine.call_args.args[0].shape, (540, 960, 3))
        self.assertAlmostEqual(match[1][2], .5)
        self.assertAlmostEqual(match[1][5], .5)
        self.assertEqual(reg.locate(frame), match)
        self.assertEqual(registrar.solve_affine.call_count, 2)
        state.is_bigmap = False
        state.map_level = None
        state.map_name = ''
        reg.classifier.classify.side_effect = lambda frame, read, force: (read(frame), state)[1]
        reg.ocr = Mock()
        reg.ocr.try_ocr_with_status.return_value = ([], 'ok')
        self.assertIsNone(reg.locate(frame))

    def test_window_clips_to_interactive_pixels_at_display_scale(self):
        regions = list(hit_regions([[-.1, .1, .25, .5, .005], [.9, .2, 1.2, .4, 'diamond'],
                                    [0, 0, .25, .5], [0, 0, float('nan'), 1], [1, 0, 0, 1]], 1920, 1080))
        self.assertEqual(regions, [(0, 108, 480, 432, 10), (1728, 216, 192, 216, 'diamond'),
                                   (0, 0, 480, 540, 0)])

    def test_transient_registration_miss_keeps_same_map_only_while_fresh(self):
        from skibo.game_map_overlay import MapView, update_map_view

        bounds = (0, 0, 1920, 1080)
        match = ('island', (.01, 0, .5, 0, -.01, .5))
        previous = MapView(10, bounds, *match, 1.0)
        self.assertIs(update_map_view(previous, 10, bounds, None, 1.25, 1.28, True), previous)
        self.assertIsNone(update_map_view(previous, 10, bounds, None, 1.25, 1.28, False))
        self.assertIsNone(update_map_view(previous, 10, bounds, None, 1.9, 1.91, True))
        self.assertIsNone(update_map_view(previous, 11, bounds, None, 1.25, 1.28, True))
        self.assertIsNone(update_map_view(previous, 10, (1, 0, 1920, 1080), None, 1.25, 1.28, True))
        next_view = update_map_view(previous, 10, bounds, match, 1.3, 1.32, True)
        self.assertEqual(next_view.captured, 1.3)

    def test_projection_updates_do_not_empty_visible_region(self):
        from skibo.game_map_window import reset_region_for

        old = ('island', 10, (0, 0, 1920, 1080), (.01, 0, .5, 0, -.01, .5))
        pan = (*old[:3], (.01, 0, .51, 0, -.01, .5))
        self.assertFalse(reset_region_for(old, pan))
        self.assertTrue(reset_region_for(old, ('forest', *old[1:])))
        self.assertTrue(reset_region_for(old, (old[0], old[1], (0, 0, 1600, 900), old[3])))
        self.assertTrue(reset_region_for(old, None))

    def test_review_persists_by_map_and_notifies_both_views(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            app = create_app(MockRuntime(root), root, token="synthetic", readonly=False)
            app.state.hub.publish = Mock()
            client = TestClient(app, base_url="http://localhost")
            for key, status in [('sightings:a', 'captured'), ('eggs:b', 'false_positive')]:
                path = '/api/maps/forest/discovery-reviews'
                self.assertEqual(client.post(path, json=dict(key=key, status=status)).status_code, 401)
                response = client.post(path, headers={'X-Kibo-Token': 'synthetic'}, json=dict(key=key, status=status))
                self.assertTrue(response.json()['ok'])
                self.assertEqual(client.get(path).json()['reviews'][key]['status'], status)
                self.assertEqual(client.get(path.replace('forest', 'island')).json()['reviews'], {})
            self.assertEqual(app.state.hub.publish.call_count, 2)
            app.state.hub.publish.assert_called_with({'type': 'discovery_review_changed', 'map_id': 'forest'})
            # A separate API instance (desktop restart) sees the same archive.
            ui = create_app(MockRuntime(root), root, token="synthetic", readonly=True)
            self.assertEqual(ui.state.api.discovery_reviews('forest')['reviews']['eggs:b']['status'], 'false_positive')

    def test_map_registration_tracks_pan_zoom_and_rejects_unmatched_frames(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            maps = root / 'assets/map'
            maps.mkdir(parents=True)
            rng = np.random.default_rng(14)
            base = np.full((1920,1920,3), 230, dtype=np.uint8)
            for _ in range(5000):
                xy = tuple(map(int,rng.integers(0,1920,2)))
                color = tuple(map(int,rng.integers(0,200,3)))
                cv2.circle(base, xy, int(rng.integers(2,15)), color, -1)
            cv2.imencode('.png',base)[1].tofile(str(maps/'island.png'))
            (maps/'island.json').write_text(json.dumps(dict(name='island', world_size=[8192,8192],
                boundary=[[-4096,-4096],[4096,-4096],[4096,4096],[-4096,4096]], base_image='island.png')))
            reg = MapRegistration(root)
            with patch.object(reg.ocr, 'try_ocr_with_status', return_value=([], 'unavailable')):
                for left, top, width, height in [(430,520,960,540), (670,610,640,360)]:
                    frame = cv2.resize(base[top:top+height,left:left+width],(1920,1080))
                    mid, (a,b,c,d,e,f) = reg.locate(frame)
                    self.assertEqual(mid, 'island')
                    # World (0,0) is reference pixel (960,960).
                    self.assertAlmostEqual(c, (960-left)/width, delta=.004)
                    self.assertAlmostEqual(f, (960-top)/height, delta=.004)
                    self.assertGreater(a,0)
                    self.assertLess(e,0)
                self.assertIsNone(reg.locate(np.zeros((1080,1920,3),dtype=np.uint8)))

    def test_promote_overlay_topmost_detaches_owner_and_retries_if_needed(self):
        import win32con
        from skibo.game_map_window import promote_overlay_topmost

        state = {'owner': 0x123456789, 'ex': 0, 'calls': []}

        def get_long_ptr(_hwnd, idx):
            self.assertEqual(idx, win32con.GWL_HWNDPARENT)
            return state['owner']

        def set_long_ptr(_hwnd, idx, val):
            self.assertEqual(idx, win32con.GWL_HWNDPARENT)
            state['owner'] = val.value or 0
            return 0

        class FakeUser:
            def SetWindowPos(self, _hwnd, insert_after, x, y, w, h, flags):
                z = insert_after.value
                state['calls'].append((z, x, y, w, h, flags))
                if len(state['calls']) == 1:
                    # Simulate Windows ignoring first TOPMOST while style was stale.
                    state['ex'] &= ~win32con.WS_EX_TOPMOST
                elif z == (0xFFFFFFFFFFFFFFFF if (1 << 64) > 0 and z and z > 0 else -1) or z in (-1, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF):
                    state['ex'] |= win32con.WS_EX_TOPMOST
                return True

        with patch('win32gui.GetWindowLong', side_effect=lambda _h, _i: state['ex']), \
             patch('win32gui.SetWindowLong', side_effect=lambda _h, _i, v: state.__setitem__('ex', v)):
            ok = promote_overlay_topmost(
                42,
                user=FakeUser(),
                get_long_ptr=get_long_ptr,
                set_long_ptr=set_long_ptr,
                rect_bounds=(0, 0, 3840, 2160),
                show=True,
            )

        self.assertTrue(ok)
        self.assertEqual(state['owner'], 0)
        self.assertEqual(len(state['calls']), 3)
        self.assertTrue(state['calls'][0][5] & win32con.SWP_NOOWNERZORDER)
        self.assertEqual(state['calls'][2][1:5], (0, 0, 3840, 2160))

    def test_fast_bigmap_supports_1080p_and_4k_resolutions(self):
        from src.map.patrol_motion import fast_bigmap

        f1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertFalse(fast_bigmap(f1080))
        f1080[625, 1860] = (198, 227, 239)
        f1080[723, 1850] = (195, 228, 242)
        self.assertTrue(fast_bigmap(f1080))

        f4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
        self.assertFalse(fast_bigmap(f4k))
        f4k[1250, 3720] = (198, 227, 239)
        f4k[1446, 3700] = (195, 228, 242)
        self.assertTrue(fast_bigmap(f4k))

    def test_registrar_disk_cache_avoids_png_redecode_and_retains_all_maps(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            maps = root / 'assets/map'
            maps.mkdir(parents=True)
            for idx, name in enumerate(('island', 'forest')):
                rng = np.random.default_rng(100 + idx)
                base = np.full((1920, 1920, 3), 230, dtype=np.uint8)
                for _ in range(3000):
                    xy = tuple(map(int, rng.integers(0, 1920, 2)))
                    color = tuple(map(int, rng.integers(0, 200, 3)))
                    cv2.circle(base, xy, int(rng.integers(2, 15)), color, -1)
                cv2.imencode('.png', base)[1].tofile(str(maps / f'{name}.png'))
                (maps / f'{name}.json').write_text(json.dumps(dict(
                    name=name, world_size=[8192, 8192],
                    boundary=[[-4096, -4096], [4096, -4096], [4096, 4096], [-4096, 4096]],
                    base_image=f'{name}.png',
                )))

            reg1 = MapRegistration(root)
            with patch.object(reg1.ocr, 'try_ocr_with_status', return_value=([], 'unavailable')):
                # Unmatched frame walks both maps; both lightweight registrars stay cached.
                self.assertIsNone(reg1.locate(np.zeros((2160, 3840, 3), dtype=np.uint8)))
            self.assertEqual(set(reg1.registrars.keys()), {'island', 'forest'})
            for r in reg1.registrars.values():
                self.assertIsNone(r.base_1920)
            self.assertTrue((root / 'data/cache/bigmap_sift/island.npz').is_file())
            self.assertTrue((root / 'data/cache/bigmap_sift/forest.npz').is_file())

            # A fresh MapRegistration loads from .npz cache without opening PNGs.
            reg2 = MapRegistration(root)
            with patch('PIL.Image.open', side_effect=AssertionError('should not decode PNG when cache is warm')), \
                 patch.object(reg2.ocr, 'try_ocr_with_status', return_value=([], 'unavailable')):
                island_img = cv2.imdecode(np.fromfile(str(maps / 'island.png'), dtype=np.uint8), cv2.IMREAD_COLOR)
                frame_4k = cv2.resize(island_img[520:1060, 430:1390], (3840, 2160))
                res = reg2.locate(frame_4k)
                self.assertIsNotNone(res)
                self.assertEqual(res[0], 'island')
