"""Passive registration of the game's adventure map for the interactive discovery overlay."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time

from skibo.overlay_focus import is_qq_screenshot

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MapView:
    hwnd: int
    bounds: tuple[int, int, int, int]
    map_id: str
    # World x/y -> normalized client x/y. Independent of Windows DPI and WebView zoom.
    projection: tuple[float, ...]
    captured: float


def update_map_view(previous, hwnd, bounds, match, stamp, now, map_visible):
    if not bounds or now - stamp > 1.5:
        return None
    if match:
        return MapView(hwnd, bounds, *match, stamp)
    # Bridge short registration misses only while the same map is still visible.
    if (map_visible and previous and (previous.hwnd, previous.bounds) == (hwnd, bounds)
            and now - previous.captured <= .6):
        return previous
    return None


class MapRegistration:
    _MAX_PROBE_WIDTH = 686

    def __init__(self, root):
        import cv2
        from src.map.map_data import MapRegistry
        from src.tasks.screen_state import ScreenClassifier
        from src.core.ocr import get_ocr_engine
        self.root = Path(root)
        self.cache_dir = self.root / 'data/cache/bigmap_sift'
        self.maps = MapRegistry(self.root / 'assets/map')
        self.classifier = ScreenClassifier()
        self.ocr = get_ocr_engine()
        self.registrars = {}
        self.previous_map = None
        self.map_visible = False
        self.thumbnail = None
        self.match = None
        self.cv = cv2

    def _registrar(self, world):
        from src.map.bigmap_registrar import BigMapRegistrar

        mid = world.source_path.stem
        if mid not in self.registrars:
            # Lightweight feature-only registrar backed by .npz cache:
            # retains all maps without keeping base images or thrashing 8192px PNG decodes.
            self.registrars[mid] = BigMapRegistrar.from_image_or_cache(
                world.base_image_path,
                self.cache_dir / f'{mid}.npz',
                max_features=15000,
                probe_nfeatures=1500,
            )
        return self.registrars[mid]

    def locate(self, frame):
        import numpy as np
        cv = self.cv
        from src.map.patrol_motion import fast_bigmap
        from src.tasks.screen_state import ADVENTURE_MAP
        # Use the existing OCR model only if it is already warm. Never wait for
        # the controller's inference lock or initialize a second model.
        name_hint = None
        adventure_visible = fast_bigmap(frame)
        self.map_visible = adventure_visible
        if not adventure_visible:
            statuses = set()
            def read(crop):
                boxes, status = self.ocr.try_ocr_with_status(crop)
                statuses.add(status)
                return boxes
            state = self.classifier.classify(frame, read, force=True)
            if state.title_conflict or (state.is_bigmap and state.map_level != ADVENTURE_MAP):
                return None
            if not state.is_bigmap and statuses == {'ok'}:
                return None
            name_hint = state.map_name if state.is_bigmap else None
            adventure_visible = state.is_bigmap
            # Only hold the old projection if OCR has not identified a different map.
            self.map_visible = adventure_visible and (not name_hint or name_hint == self.previous_map)
        height, width = frame.shape[:2]
        # Exclude the HUD/minimap and side panels. Matches must span the map canvas.
        x, y = width // 7, height // 6
        roi = frame[y:height-y, x:width-x]
        scale = min(0.5, self._MAX_PROBE_WIDTH / max(1, roi.shape[1]))
        probe = cv.resize(
            roi,
            (max(1, int(round(roi.shape[1] * scale))), max(1, int(round(roi.shape[0] * scale)))),
            interpolation=cv.INTER_AREA,
        )
        thumb = cv.resize(probe, (96, 54), interpolation=cv.INTER_AREA)
        if (self.match is not None and np.array_equal(self.thumbnail, thumb)
                and (not name_hint or self.previous_map == name_hint)):
            return self.match
        self.thumbnail, self.match = thumb, None
        names = [name_hint] if name_hint in self.maps.names() else self.maps.names()
        if name_hint and name_hint not in names:
            return None
        if self.previous_map in names:
            names.remove(self.previous_map)
            names.insert(0, self.previous_map)
        self.match = self._match_probe(names, probe, (x, y, roi.shape[1], roi.shape[0]), width, height)
        if self.match is None and adventure_visible:
            # At high zoom, the centre crop can contain too few landmarks.
            wide = cv.resize(frame, (width // 2, height // 2), interpolation=cv.INTER_AREA)
            self.match = self._match_probe(names, wide, (0, 0, width, height), width, height)
        return self.match

    def _match_probe(self, names, probe, viewport, width, height):
        import numpy as np
        x, y, roi_width, roi_height = viewport
        for name in names:
            world = self.maps.get(name)
            if world.world_size != (8192, 8192) or not world.base_image_path:
                continue
            registrar = self._registrar(world)
            matrix = registrar.solve_affine(probe)
            if matrix is None:
                continue
            span_x, span_y = registrar.last_inlier_span
            if (span_x < probe.shape[1]*.25 or span_y < probe.shape[0]*.25
                    or abs(math.atan2(matrix[1, 0], matrix[0, 0])) > math.radians(6)):
                continue
            def convert(wx, wy):
                px, py = registrar.world_to_px(wx, wy, matrix)
                return np.array(((px * roi_width / probe.shape[1] + x) / width,
                                 (py * roi_height / probe.shape[0] + y) / height))
            origin = convert(0, 0)
            dx, dy = convert(1, 0) - origin, convert(0, 1) - origin
            self.previous_map = name
            return world.source_path.stem, (dx[0], dy[0], origin[0], dx[1], dy[1], origin[1])
        return None


class GameMapOverlay:
    def __init__(self, root, url, *, enabled: bool = True, busy_fn=None):
        self.root, self.url = root, url
        self._enabled = bool(enabled)
        self._busy_fn = busy_fn
        self.stopped = threading.Event()
        self.current: MapView | None = None
        self._missing_since = None
        self.overlay_hwnd = 0
        self.worker = threading.Thread(target=self._observe, name='game-map-observer', daemon=True)
        self.window = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self.current = None

    def start(self):
        self.worker.start()

    def close(self):
        self.stopped.set()
        self.current = None
        self.worker.join(3)
        if self.window:
            self.window.join(2)

    def _read_frame(self, source, target):
        frame, stamp = source.frame(target)
        # A fullscreen transition may leave WGC open with no frames or a black surface.
        if frame is not None and stamp is not None and frame[::32, ::32].max() > 3:
            self._missing_since = None
            return frame, stamp
        now = time.perf_counter()
        if self._missing_since is None:
            self._missing_since = now
        elif now - self._missing_since >= 2.0:
            log.info('Game map capture stalled, reopening the game window capture')
            self._missing_since = None
            source.close()
        return None, None

    def _observe(self):
        from functools import partial
        import win32gui
        from skibo.recording_observer import ManualWindowSource
        from skibo.game_map_window import run_window
        from src.core.wgc_capture import WgcCapture

        # Keep capture frame interval aligned with the fast overlay poll cadence.
        capture_factory = partial(WgcCapture, min_frame_interval=.12)
        source = ManualWindowSource(capture_factory=capture_factory)
        registration = None
        last_window_start = -math.inf

        def ensure_window(reason: str) -> None:
            nonlocal last_window_start
            if ((self.window is None or not self.window.is_alive())
                    and time.monotonic() - last_window_start > 30):
                last_window_start = time.monotonic()
                log.info('Game map overlay starting WebView2 window (%s)', reason)
                self.window = threading.Thread(target=run_window, args=(self,), name='game-map-window', daemon=True)
                self.window.start()

        try:
            while not self.stopped.is_set():
                interval = .25 if source.capture else .5
                if self.stopped.wait(.16 if self.current else interval):
                    break
                try:
                    busy = False
                    if self._busy_fn is not None:
                        try:
                            busy = bool(self._busy_fn())
                        except Exception:
                            busy = False
                    if not self._enabled or busy:
                        self._missing_since = None
                        if self.current is not None:
                            self.current = None
                        source.close()
                        continue
                    target = source.foreground()
                    foreground = win32gui.GetForegroundWindow()
                    if not target or foreground not in (target[0], self.overlay_hwnd):
                        self._missing_since = None
                        current = self.current
                        if target and current and current.hwnd == target[0] and is_qq_screenshot(foreground):
                            # Keep the last registration; never sample the screenshot tool.
                            continue
                        self.current = None
                        source.close()
                        if source.invalid:
                            source = ManualWindowSource(capture_factory=capture_factory)
                        continue
                    # Pre-warm hidden WebView2 window while the game is in foreground so
                    # opening the map does not pay Chromium cold-start latency.
                    ensure_window('prewarm')
                    frame, stamp = self._read_frame(source, target)
                    if frame is None or stamp is None:
                        now = time.perf_counter()
                        if self.current and now - self.current.captured > 1.5:
                            self.current = None
                        continue
                    if registration is None:
                        registration = MapRegistration(self.root)
                    match = registration.locate(frame)
                    if self.stopped.is_set():
                        break
                    g = source.context
                    bounds = (g.screen_left, g.screen_top, g.width, g.height) if g else None
                    self.current = update_map_view(self.current, target[0], bounds, match, stamp,
                                                   time.perf_counter(), registration.map_visible)
                    if not self.current:
                        continue
                    ensure_window(f'matched map={self.current.map_id} bounds={self.current.bounds}')
                except Exception:
                    self._missing_since = None
                    self.current = None
                    log.warning('Game map observation failed', exc_info=True)
                    source.close()
                    if self.stopped.wait(3):
                        break
        finally:
            self.current = None
            source.close()
