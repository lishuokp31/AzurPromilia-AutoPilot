"""常驻扫描：边玩游戏边被动记录已访问奇波刷新点、特殊奇波、奇波蛋与 40m 蛋消失，
接入最新小地图 CNN + 3D 浮标距离 OCR 识别，并支持可选前台定时切人自动刷新（与巡航间隔通用）。
"""
from __future__ import annotations

from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
import time

from src.autopilot.scan_pulse import DEFAULT_INTERVAL_S, MIN_SWITCH_CD_S, parse_party_keys, submit_key_tap
from src.core.game_window import find_game_hwnd
from src.core.interaction import NativeInteraction
from src.interaction.foreground import is_foreground
from src.map.daily_patrol import (
    DailyPatrolStore,
    SCAN_RADIUS_METERS,
    kibo_day,
    load_patrol_points,
    map_identity,
)
from src.map.egg_vanish import LiveEggVanishTracker

logger = logging.getLogger(__name__)

SCAN_INTERVAL_SECONDS = 0.40
RECALL_SCAN_INTERVAL_SECONDS = 0.20
FLUSH_INTERVAL_SECONDS = 4.0
DEFAULT_POSE_ERROR_M = 8.0
TRAIL_STEP_METERS = 5.0
MAX_TRAIL_POINTS = 2000


def _tap_foreground_digit(interaction, hwnd, key, active, stop):
    """返回供下次刷新复用的通道，以及本次是否已提交给线程。"""
    if not hwnd or not is_foreground(hwnd):
        return interaction, False
    try:
        if interaction is None or interaction.hwnd_window.hwnd != hwnd:
            if interaction is not None:
                interaction.close()
            interaction = NativeInteraction(hwnd)
        return interaction, submit_key_tap(interaction, key, lambda: active() and is_foreground(hwnd), stop)
    except Exception:
        logger.debug('Persistent refresh input unavailable', exc_info=True)
        return interaction, False


class PersistentScanner:
    """挂在 ManualObservationService 上的轻量实时扫描器（接入小地图 CNN + 3D 浮标 OCR + 覆盖轨迹 + 可选自动刷新）。"""

    def __init__(self, *, world, units_per_meter: float, data_root: str | Path,
                 assets_root: str | Path, load_active_eggs=None,
                 auto_refresh: bool = False, refresh_interval_s: float = DEFAULT_INTERVAL_S,
                 party_keys: tuple[str, ...] | str = ('1', '2', '3'),
                 coverage_mode: str = '60m'):
        self.root = Path(data_root).resolve()
        self.assets_root = Path(assets_root).resolve()
        self.world = world
        self.map_id = map_identity(world)
        self.units = float(units_per_meter or 3.2768)
        try:
            from src.map.terrain import resolve_map_minimap_radius_m
            self.radius_m = float(resolve_map_minimap_radius_m(self.map_id, units_per_meter=self.units, root=self.root))
        except Exception:
            self.radius_m = float(getattr(getattr(world, 'minimap', None), 'radius_m', 60.0) or 60.0)
        self._load_active_eggs = load_active_eggs
        from src.perception.recall_policy import resolve_recall_priority
        self._recall_priority = resolve_recall_priority(root=self.root)
        self._scan_interval_s = (
            RECALL_SCAN_INTERVAL_SECONDS if self._recall_priority else SCAN_INTERVAL_SECONDS
        )
        self._last_scan = 0.0
        self._last_flush = 0.0
        self._last_visit_pos: tuple[float, float] | None = None
        self._last_visit_radius_m: float | None = None
        self._dirty = False
        self._trail_dirty = False
        self._frame_seq = 0
        self.visited_count = 0
        self.sightings_count = 0
        self.eggs_count = 0
        self._day = kibo_day().isoformat()
        self._coverage_mode = coverage_mode if coverage_mode in ('off', '60m', '90m') else '60m'
        self._coverage_radius_m = 90.0 if self._coverage_mode == '90m' else 60.0
        self._trail_path = self.root / 'special_kibo_outputs' / 'persistent_scan_trail.json'
        self._trail: list[list[float]] = self._load_today_trail()

        # 可选自动刷新（与巡航 1/2/3 切人间隔通用；仅游戏前台生效）
        self._auto_refresh = bool(auto_refresh)
        self._refresh_interval_s = max(MIN_SWITCH_CD_S, float(refresh_interval_s or DEFAULT_INTERVAL_S))
        self._party_keys = parse_party_keys(party_keys)
        self._refresh_idx = 0
        self._last_refresh_at = 0.0
        self._refresh_input = None
        self._closed = threading.Event()

        self._catalog = load_patrol_points(world)
        self._patrol_stores: dict[int, DailyPatrolStore] = {}
        self._patrol_store = self._get_patrol_store(self._coverage_radius_m)
        self._vanish = LiveEggVanishTracker(self.root, self.map_id, self.units, radius_m=self._coverage_radius_m)

        # 复用巡航同款 DiscoveryJournal，每次会话使用独立时间戳目录，避免二次启动触发“已有发现记录不能覆盖”导致检测与叠加层整体跳过
        self._run_id = f'persistent_scan_{self.map_id}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        self._out_dir = self.root / 'checkpoints' / 'short_full_patrol' / self._run_id
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._report: dict = {'run_id': self._run_id, 'map_id': self.map_id, 'special_discoveries': []}
        self._discoveries = None
        self._world_range = None
        self._init_discoveries()

    def _get_patrol_store(self, radius_m: float) -> DailyPatrolStore:
        key = int(round(float(radius_m)))
        store = self._patrol_stores.get(key)
        if store is None:
            store = DailyPatrolStore(
                self.root / 'special_kibo_outputs' / 'daily_patrol.json',
                radius_units=float(key) * self.units,
                route_config_version=f'daily-scan{key}-v3-units-{self.units:g}',
            )
            self._patrol_stores[key] = store
        return store

    def _load_today_trail(self) -> list[list[float]]:
        try:
            if not self._trail_path.is_file():
                return []
            data = json.loads(self._trail_path.read_text(encoding='utf-8'))
            if not isinstance(data, dict) or data.get('day') != self._day:
                return []
            raw = (data.get('maps') or {}).get(self.map_id, [])
            if not isinstance(raw, list):
                return []
            out: list[list[float]] = []
            for pt in raw[-MAX_TRAIL_POINTS:]:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    x, y = float(pt[0]), float(pt[1])
                    r = float(pt[2]) if len(pt) >= 3 else 60.0
                    if math.isfinite(x) and math.isfinite(y) and math.isfinite(r):
                        out.append([round(x, 1), round(y, 1), round(r, 1)])
            return out
        except Exception:
            return []

    def _save_today_trail(self) -> None:
        try:
            doc = {'day': self._day, 'maps': {}}
            if self._trail_path.is_file():
                try:
                    existing = json.loads(self._trail_path.read_text(encoding='utf-8'))
                    if isinstance(existing, dict) and existing.get('day') == self._day and isinstance(existing.get('maps'), dict):
                        doc['maps'] = dict(existing['maps'])
                except Exception:
                    pass
            doc['maps'][self.map_id] = list(self._trail[-MAX_TRAIL_POINTS:])
            self._trail_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix='.persistent-trail-', suffix='.tmp', dir=self._trail_path.parent)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                    json.dump(doc, handle, ensure_ascii=False, allow_nan=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, self._trail_path)
            finally:
                if os.path.exists(tmp):
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
            self._trail_dirty = False
        except Exception as exc:
            logger.debug('PersistentScanner trail save failed: %s', exc)

    def _ensure_today(self) -> None:
        today = kibo_day().isoformat()
        if today != self._day:
            self._day = today
            self._trail = []
            self._last_visit_pos = None
            self._last_visit_radius_m = None
            self.visited_count = 0
            self._trail_dirty = True
            self._save_today_trail()

    def set_auto_refresh(self, enabled: bool, *, interval_s: float | None = None,
                         party_keys: tuple[str, ...] | str | None = None) -> None:
        self._auto_refresh = bool(enabled)
        if interval_s is not None and math.isfinite(float(interval_s)):
            self._refresh_interval_s = max(MIN_SWITCH_CD_S, float(interval_s))
        if party_keys is not None:
            self._party_keys = parse_party_keys(party_keys)

    def set_coverage_mode(self, mode: str) -> None:
        normalized = mode if mode in ('off', '60m', '90m') else '60m'
        self._coverage_mode = normalized
        self._coverage_radius_m = 90.0 if normalized == '90m' else 60.0
        self._patrol_store = self._get_patrol_store(self._coverage_radius_m)
        self._vanish.check_r = float(self._coverage_radius_m) * self.units

    def trail(self) -> list[list[float]]:
        self._ensure_today()
        return list(self._trail)

    @property
    def discovery_snapshot(self):
        return getattr(self._discoveries, 'live_snapshot', None)

    def _init_discoveries(self) -> None:
        try:
            from src.image.actual_special_kibo import ActualSpecialKiboDetector
            from src.map.boss_sites import boss_sites
            from src.map.discovery_journal import DiscoveryJournal
            from src.map.fixed_sites import load_fixed_sites, merge_boss_sites
            from src.map.special_kibo_sightings import SpecialKiboSightings

            core8 = self.assets_root / 'special_kibo_core8_source.png'
            if not core8.is_file():
                core8 = self.root / 'assets' / 'map' / 'special_kibo_core8_source.png'
            fixed_catalog = load_fixed_sites(self.root, self.map_id)
            bosses = merge_boss_sites(boss_sites(self.map_id, self.world), fixed_catalog)
            # 保留 Boss 点位在特殊奇波查询库中（Boss 本身也可能刷新为特殊奇波），裸 Boss 头像由 CNN 排除
            sightings = SpecialKiboSightings(
                self._out_dir / 'special_icons',
                map_id=self.map_id,
                units_per_meter=self.units,
                radius_m=self.radius_m,
                candidates=list(self._catalog.points),
            )
            self._discoveries = DiscoveryJournal(
                detector=ActualSpecialKiboDetector(core8),
                sightings=sightings,
                egg_path=self._out_dir / 'eggs.json',
                boss_sites=bosses,
                fixed_catalog=fixed_catalog,
                map_id=self.map_id,
                units_per_meter=self.units,
                radius_m=self.radius_m,
                report=self._report,
                log=lambda msg: logger.debug('[PersistentScanner] %s', msg),
                ocr=None,
                discover_m=getattr(self.world.minimap, 'discover_m', None),
                max_range_m=getattr(self.world.minimap, 'forget_m', None),
                show_count=lambda count, _path: setattr(self, 'sightings_count', int(count)),
            )
            # 与巡航完全统一：启用同一套共享连续跟踪 + 固定点位/多帧2D+3D联合打分与区域合并管线，彻底消除分叉
            self._discoveries.configure_shared_icon_tracking(True, variant='tracked')
            self._discoveries.configure_site_binding(True, variant='catalog_site')
            # 接入与巡航同款的 3D 浮标 + 2x 紧裁距离 OCR 探针（复用全局共享 OCR 单例，不另起进程）
            try:
                from src.core.ocr import get_ocr_engine
                from src.perception.world_range import WorldRangeProbe
                engine = get_ocr_engine()
                if engine is not None:
                    self._world_range = WorldRangeProbe(
                        lambda frame=None, box=None, threshold=0.0, log=False: engine.ocr(
                            frame=frame, box=box, threshold=threshold
                        )
                    )
            except Exception as exc:
                logger.debug('PersistentScanner WorldRangeProbe skipped: %s', exc)
                self._world_range = None
        except Exception as exc:
            logger.warning('PersistentScanner discovery init skipped: %s', exc)
            try:
                from src.diagnostics.health_bus import get_health_bus
                get_health_bus().error('persistent_init', 'persistent_scanner', '常驻扫描发现模块初始化失败', exc=exc)
            except Exception:
                pass
            self._discoveries = None

    def observe(self, frame, stamp: float, position: tuple[float, float]) -> None:
        now = time.monotonic()
        # 0. 若开启自动刷新且处于游戏前台，按通用间隔切人刷新扫描
        if (self._auto_refresh and not self._closed.is_set()
                and (now - self._last_refresh_at) >= self._refresh_interval_s):
            try:
                hwnd = find_game_hwnd(timeout=0.)
                key = self._party_keys[self._refresh_idx % len(self._party_keys)]
                self._refresh_input, submitted = _tap_foreground_digit(
                    self._refresh_input, hwnd, key,
                    lambda: self._auto_refresh and not self._closed.is_set(), self._closed)
                if submitted:
                    self._refresh_idx = (self._refresh_idx + 1) % len(self._party_keys)
                    self._last_refresh_at = now
            except Exception:
                logger.debug('Persistent scan refresh input unavailable', exc_info=True)

        if now - self._last_scan < self._scan_interval_s:
            return
        self._last_scan = now
        self._ensure_today()
        px, py = float(position[0]), float(position[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            return
        self._frame_seq += 1

        # 0b. 记录常驻扫描轨迹点用于地图绘制 60m / 90m 半透明实际覆盖（随北京时间 04:00 自动清空）
        if (not self._trail
                or math.hypot(px - self._trail[-1][0], py - self._trail[-1][1]) >= TRAIL_STEP_METERS * self.units
                or (len(self._trail[-1]) >= 3 and self._trail[-1][2] != self._coverage_radius_m)):
            self._trail.append([round(px, 1), round(py, 1), float(self._coverage_radius_m)])
            if len(self._trail) > MAX_TRAIL_POINTS:
                self._trail = self._trail[-MAX_TRAIL_POINTS:]
            self._trail_dirty = True
            self._dirty = True

        # 1. 范围内奇波刷新点按当前所选 60m/90m 扫描圈标绿（与自动巡航共用 daily_patrol.json 及 04:00 分日）
        moved_enough = (self._last_visit_pos is None
                        or self._last_visit_radius_m != self._coverage_radius_m
                        or math.hypot(px - self._last_visit_pos[0], py - self._last_visit_pos[1]) >= 8.0 * self.units)
        if moved_enough:
            try:
                store = self._get_patrol_store(self._coverage_radius_m)
                store.record_verified_position(
                    self.map_id,
                    self._catalog.points,
                    (px, py),
                    verified=True,
                    uncertainty_units=DEFAULT_POSE_ERROR_M * self.units,
                    evidence_id=f'persistent_scan:{int(time.time())}:{self._frame_seq}',
                )
                self._last_visit_pos = (px, py)
                self._last_visit_radius_m = self._coverage_radius_m
                snap = store.snapshot(self.map_id)
                self.visited_count = len(snap.get('confirmed', {}))
            except Exception as exc:
                logger.debug('PersistentScanner visit record failed: %s', exc)

        # 2. 特殊奇波 & 奇波蛋实时检测（小地图 CNN + 3D 浮标距离 OCR）
        detected_eggs: list[tuple[float, float]] = []
        if self._discoveries is not None and frame is not None:
            # 消费上一帧异步 3D 浮标 OCR 结果，并同步推给识别框叠加层（供实机直测 3D 浮标 CNN 准确度）
            if self._world_range is not None:
                try:
                    wr = self._world_range.take()
                    if wr is not None:
                        accept = getattr(self._discoveries, 'accept_world_range', None)
                        if callable(accept):
                            accept(wr)
                except Exception as exc:
                    logger.debug('PersistentScanner world_range take failed: %s', exc)
            prev_egg_len = len(self._discoveries.eggs)
            try:
                from types import SimpleNamespace
                src_ctx = dict(
                    captured_at=stamp,
                    frame_id=self._frame_seq,
                    run_id=self._run_id,
                    route_id='persistent_scan',
                    map_id=self.map_id,
                    icon_epoch=self._discoveries.shared_icon_epoch,
                )
                self._discoveries.register_icon_source(src_ctx)
                self._discoveries.accept_binding_fix(SimpleNamespace(
                    accepted=True,
                    position=(px, py),
                    sigma=DEFAULT_POSE_ERROR_M * self.units / 3.0,
                    captured_at=stamp,
                    reason='persistent_scan',
                ))
                self._discoveries.drain_binding_fixes()
                self._discoveries.capture(
                    frame,
                    force=True,
                    pose=(px, py),
                    pose_error=DEFAULT_POSE_ERROR_M * self.units,
                    pose_verified=True,
                    frame_stamp=stamp,
                    run_id=self._run_id,
                    route_id='persistent_scan',
                    frame_id=self._frame_seq,
                )
                self._dirty = True
                self.eggs_count = len(self._discoveries.eggs)
                for rec in self._discoveries.eggs[prev_egg_len:]:
                    est = rec.get('world_estimate') or rec.get('position')
                    if isinstance(est, (list, tuple)) and len(est) == 2:
                        detected_eggs.append((float(est[0]), float(est[1])))
            except Exception as exc:
                logger.debug('PersistentScanner capture failed: %s', exc)
                try:
                    from src.diagnostics.health_bus import get_health_bus
                    get_health_bus().error('persistent_capture', 'persistent_scanner', '常驻扫描识别帧异常', exc=exc)
                except Exception:
                    pass
            if self._world_range is not None:
                try:
                    self._world_range.submit(frame, dict(
                        captured_at=stamp,
                        frame_id=self._frame_seq,
                        run_id=self._run_id,
                        route_id='persistent_scan',
                        map_id=self.map_id,
                        icon_epoch=self._discoveries.shared_icon_epoch,
                    ))
                except Exception as exc:
                    logger.debug('PersistentScanner world_range submit failed: %s', exc)

        # 3. 40m 范围内未扫到已知奇波蛋 -> 标记“已消失”
        if callable(self._load_active_eggs) and self._vanish.needs_reload():
            try:
                self._vanish.reload(self._load_active_eggs(self.map_id))
            except Exception as exc:
                logger.debug('PersistentScanner egg reload failed: %s', exc)
        try:
            self._vanish.observe((px, py), detected_eggs)
        except Exception as exc:
            logger.debug('PersistentScanner vanish check failed: %s', exc)

        # 4. 节流落盘（避免频繁写磁盘）
        if self._dirty and (now - self._last_flush) >= FLUSH_INTERVAL_SECONDS:
            self.flush()

    def stats(self) -> dict:
        return {
            'visited': self.visited_count,
            'sightings': self.sightings_count,
            'eggs': self.eggs_count,
            'vanished_eggs': self._vanish.marked_count,
        }

    def flush(self) -> None:
        self._last_flush = time.monotonic()
        self._dirty = False
        if self._trail_dirty:
            self._save_today_trail()
        if self._discoveries is not None:
            try:
                self._discoveries.flush()
            except Exception as exc:
                logger.debug('PersistentScanner flush failed: %s', exc)

    def close(self) -> None:
        self._closed.set()
        if self._refresh_input is not None:
            try:
                self._refresh_input.close()
            except Exception:
                logger.debug('Persistent scan refresh input cleanup failed', exc_info=True)
            self._refresh_input = None
        if self._world_range is not None:
            try:
                self._world_range.close()
            except Exception:
                pass
            self._world_range = None
        self.flush()
