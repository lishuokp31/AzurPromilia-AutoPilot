"""巡航发现记录：特殊奇波与奇波蛋的感知、去重、通知和落盘。

从 ``SpecialKiboScanTask`` 拆出。本类只管“看到了什么、记在哪”；玩家位姿由调用方
传入（位姿怎么估、是否可作坐标锚点归巡航控制），不读任务内部状态。

落盘时机由调用方决定：``flush`` 只能在没有按住移动键时调用（磁盘 IO 不能挤占
飞行中的控制环，也不能和按键释放清理竞争）。
"""
from __future__ import annotations

import json
import queue
import threading
import heapq
import math
import time
import threading
from collections import deque, OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2

from src.image.detection_assets import write_image

#: 两次小地图识别的最短间隔（非 force 调用）。
CAPTURE_INTERVAL_SECONDS = .35
#: 不漏报优先模式下的小地图识别最短间隔（高配机高频采样）。
RECALL_CAPTURE_INTERVAL_SECONDS = .20
#: 帧时间戳距今不超过该值，位姿才可作坐标锚点。
VERIFIED_FRAME_AGE_SECONDS = .75
#: 世界 3D 浮标复核的最短间隔。
WORLD_MARKER_INTERVAL_SECONDS = 1.
#: OCR 距离复核的最短间隔（单次约 150ms）。
OCR_CONFIRM_INTERVAL_SECONDS = 1.2
#: 奇波蛋通知的最短间隔。
EGG_NOTIFY_INTERVAL_SECONDS = 10.
#: 每类只发布最近256条、至多2MiB JSON；索引保留原始文件位置，截断不伪装完整历史。
LIVE_RECORD_LIMIT = 256
LIVE_KIND_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class DiscoverySnapshot:
    """一次原子发布；只有标量、bytes和tuple，不向读线程暴露原始可变记录。"""
    run_id: str
    map_id: str
    route_id: str | None
    published_at: float
    sightings_path: str | None
    eggs_path: str | None
    sightings: tuple[tuple[int, bytes], ...]
    eggs: tuple[tuple[int, bytes], ...]
    sightings_total: int
    eggs_total: int
    units_per_meter: float
    record_limit: int = LIVE_RECORD_LIMIT
    kind_byte_limit: int = LIVE_KIND_BYTES


_BUOY_WRITE_QUEUE: queue.Queue = queue.Queue(maxsize=24)
_BUOY_WRITER_LOCK = threading.Lock()
_BUOY_WRITER_STARTED = False


def _buoy_writer_loop():
    from src.image.detection_assets import write_image
    while True:
        path, crop = _BUOY_WRITE_QUEUE.get()
        try:
            write_image(path, crop)
        except Exception:
            pass
        finally:
            _BUOY_WRITE_QUEUE.task_done()


def _enqueue_buoy_crop_write(path: Path, crop_bgr) -> bool:
    """将浮标证据图编码与写盘移出识别热路径和锁外；队列满时仅丢弃额外截图，绝不阻塞小地图识别。"""
    global _BUOY_WRITER_STARTED
    if not _BUOY_WRITER_STARTED:
        with _BUOY_WRITER_LOCK:
            if not _BUOY_WRITER_STARTED:
                t = threading.Thread(target=_buoy_writer_loop, name='buoy-crop-writer', daemon=True)
                t.start()
                _BUOY_WRITER_STARTED = True
    try:
        _BUOY_WRITE_QUEUE.put_nowait((path, crop_bgr.copy()))
        return True
    except queue.Full:
        return False


def _buoy_crop_filename(frame_id, idx_r: int) -> str:
    raw = str(frame_id)
    if ':' in raw:
        head, tail = raw.rsplit(':', 1)
        s_head = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in head)[:12]
        s_tail = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in tail)[:16]
        safe_fid = f'{s_head}_{s_tail}'
    else:
        safe_fid = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in raw)[-28:]
    return f'world_buoy_{safe_fid}_{idx_r}.jpg'


class DiscoveryJournal:
    """一次巡航运行的发现记录。

    ``sightings``：``SpecialKiboSightings``（特殊奇波，自管落盘）；奇波蛋存在
    ``egg_path``（``eggs.json`` + 证据截图）。``report`` 是本次运行的报告 dict，
    会写入 ``recognition_timing`` / ``world_marker_confirmed`` / ``special_discoveries``。
    """

    def __init__(self, *, detector, sightings, egg_path, map_id, units_per_meter, radius_m,
                 report, log, ocr, show_count, clock=time, snapshot_dir=None, boss_sites=None,
                 fixed_catalog=None, live_snapshot_enabled=True, discover_m=None, max_range_m=None,
                 recall_priority=None):
        from src.map.map_data import DEFAULT_DISCOVER_M, DEFAULT_FORGET_M
        from src.map.boss_sites import boss_sites as known_boss_sites
        from src.perception.recall_policy import resolve_recall_priority
        self.recall_priority = resolve_recall_priority(recall_priority)
        self.detector = detector
        # 固定 boss 点位黑名单：默认只有用户给的小 boss；任务会把可 TP 的 boss 一起传进来。
        self.boss_sites = list(boss_sites) if boss_sites is not None else known_boss_sites(map_id)
        self.fixed_catalog = fixed_catalog
        self.sightings = sightings
        # 提取所有已知 3D 刷新点（含 Boss 刷新点）用于 3D 浮标距离投影
        pts_3d = []
        for cand in (getattr(sightings, 'candidates', None) or ()):
            cz = getattr(cand, 'z', None)
            cpos = getattr(cand, 'position', None)
            if cz is not None and cpos is not None and len(cpos) == 2:
                try:
                    pts_3d.append((float(cpos[0]), float(cpos[1]), float(cz)))
                except (TypeError, ValueError):
                    pass
        self._spawn_points_3d = tuple(pts_3d)
        self.egg_path = egg_path
        self.map_id = map_id
        self.units = units_per_meter
        self.radius_m = radius_m
        self.discover_m = DEFAULT_DISCOVER_M if discover_m is None else discover_m
        self.max_range_m = DEFAULT_FORGET_M if max_range_m is None else max_range_m
        self.report = report
        self._log = log
        self._ocr = ocr
        self._show_count = show_count
        self._clock = clock
        self.eggs = []
        self._egg_dirty = False
        self._weak_signals = []
        self._weak_signals_dirty = False
        self._egg_pending_evidence = []
        self._egg_notify_last = 0.
        self._egg_notified_ids = set()
        self._pending = []           # 仅保留最近一帧，供延迟 OCR 复核
        self._unnotified_ids = []
        self._displayed_count = None
        self._last_capture = 0.
        self._world_marker_seen = 0.
        self._world_marker_logged = False
        self._ocr_confirm_last = 0.
        # 多帧跟踪：occluded 候选需连续命中才进 sightings；按帧尺寸懒建。
        self._tracker = None
        self._tracker_height = None
        self._track_snapshots = {}   # track_id -> 首帧快照文件名
        # 本帧识别阶段落在 boss 屏蔽区、但旁边普通刷新点也说得通的图标：center -> 命中详情。
        self._boss_suspect_hits = {}
        self._plain_spawn_cache = (None, [])
        from src.map.candidate_snapshots import CandidateSnapshots
        if snapshot_dir is None and sightings is not None and getattr(sightings, 'path', None) is not None:
            snapshot_dir = sightings.path.parent / 'candidates'
        self.snapshots = CandidateSnapshots(snapshot_dir)
        self.shared_icon_tracking_enabled = False
        self._shared_runtime = SimpleNamespace(lock=threading.RLock(), source_lock=threading.Lock(), tracker=None, epoch=0,
            after=-math.inf, context=None, seen=deque(maxlen=128), last_stamp=-math.inf,
            bearings={}, next_id=1, binder=None, binding_context=None,
            sources=OrderedDict(), fixes=OrderedDict(), pending=deque(maxlen=8), incoming=deque(maxlen=8),
            rejected_fixes=OrderedDict(), range_results=OrderedDict(), seed_bindings=OrderedDict())
        self.site_binding_enabled = False
        self.live_snapshot_enabled = bool(live_snapshot_enabled)
        self._live_snapshot = None
        self._live_context = None

    @property
    def live_snapshot(self):
        """读线程只取一次引用；不取识别锁、不序列化、不落盘。"""
        return self._live_snapshot

    @staticmethod
    def _snapshot_rows(records):
        # 最近更新的记录优先；输出恢复原索引顺序，ref/sidecar指针不随窗口移动。
        recent = heapq.nlargest(LIVE_RECORD_LIMIT, enumerate(records), key=lambda pair: (
            pair[1].get('last_seen', 0) or 0, pair[0]))
        rows, size = [], 0
        for index, record in recent:
            chunks, row_size = [], 0
            for chunk in json.JSONEncoder(ensure_ascii=False, separators=(',', ':'), allow_nan=False).iterencode(record):
                encoded = chunk.encode('utf-8')
                row_size += len(encoded)
                if size + row_size > LIVE_KIND_BYTES:
                    break
                chunks.append(encoded)
            else:
                rows.append((index, b''.join(chunks)))
                size += row_size
        return tuple(sorted(rows))

    def _publish_live_snapshot(self):
        """仅内存owner在完整capture/同帧绑定后调用；不增加线程或磁盘IO。"""
        if not self.live_snapshot_enabled or self._live_context is None:
            self._live_snapshot = None
            return
        run_id, route_id = self._live_context
        store = self.sightings
        records = getattr(store, 'records', ())
        special_path = getattr(store, 'path', None)
        try:
            snapshot = DiscoverySnapshot(run_id=str(run_id), map_id=str(self.map_id),
                route_id=str(route_id) if route_id is not None else None,
                published_at=self._clock.time(),
                sightings_path=str(Path(special_path).absolute()) if special_path is not None else None,
                eggs_path=str(Path(self.egg_path).absolute()) if self.egg_path is not None else None,
                sightings=self._snapshot_rows(records), eggs=self._snapshot_rows(self.eggs),
                sightings_total=len(records), eggs_total=len(self.eggs), units_per_meter=self.units)
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            # 非JSON证据不影响巡航；不能继续把上一版伪装为最新。
            self._live_snapshot = None
            self.report['live_discovery_snapshot'] = dict(status='unavailable',
                reason=type(exc).__name__, run_id=str(run_id))
            return
        self._live_snapshot = snapshot
        self.report['live_discovery_snapshot'] = dict(status='ready', run_id=snapshot.run_id,
            sightings=len(snapshot.sightings), eggs=len(snapshot.eggs),
            omitted_sightings=snapshot.sightings_total-len(snapshot.sightings),
            omitted_eggs=snapshot.eggs_total-len(snapshot.eggs))

    def configure_site_binding(self, enabled, *, variant='catalog'):
        from src.map.site_binding import SiteBinder, VERSION
        if variant not in ('legacy', 'catalog', 'catalog_site'):
            raise ValueError('未知固定站点绑定变体')
        self.site_binding_enabled = bool(enabled)
        self.site_binding_variant = variant
        if enabled:
            self._shared_runtime.binder = SiteBinder(self.fixed_catalog, self._plain_spawns(),
                map_id=str(self.map_id), units_per_meter=self.units, radius_m=self.radius_m,
                pool_egg_sites=variant == 'catalog_site', max_range_m=self.max_range_m,
                discover_m=self.discover_m)
        self.report['fixed_site_binding'] = dict(enabled=bool(enabled), version=VERSION, variant=variant,
            diagnostics={'status': 'ready' if enabled else 'legacy'}, evidence=[])

    def register_icon_source(self, source):
        """复制前冻结的原帧上下文；不给 ndarray 副本生成新身份。"""
        state = self._shared_runtime
        with state.source_lock:
            if source.get('icon_epoch') != state.epoch:
                return
            state.sources[source['captured_at']] = dict(source)
            while len(state.sources) > 8:
                state.sources.popitem(last=False)

    def accept_binding_fix(self, fix, *, report_lock=None):
        """控制线程只投递原始测量；绝不等待识别锁或在这里计算目录。"""
        if self.site_binding_enabled:
            self._shared_runtime.incoming.append(fix)

    def drain_binding_fixes(self, *, report_lock=None):
        """慢线程或停键刷盘领取；繁忙 owner 保留最多8份原测量。"""
        state = self._shared_runtime
        if not state.lock.acquire(blocking=False):
            return
        try:
            drained = 0
            for _ in range(len(state.incoming)):
                try:
                    fix = state.incoming.popleft()
                except IndexError:
                    break
                self._accept_binding_fix(fix)
                drained += 1
            if drained > 0:
                self._publish_live_snapshot()
        finally:
            state.lock.release()

    def _accept_binding_fix(self, fix):
        state = self._shared_runtime
        with state.lock:
            source = state.sources.get(fix.captured_at)
            if source is None or not self._binding_source_valid(source):
                return
            if not fix.accepted:
                diagnostic = dict(status='same_frame_fix_rejected', reason=str(fix.reason or 'rejected')[:100],
                    frame_id=source['frame_id'], captured_at=source['captured_at'])
                state.rejected_fixes[fix.captured_at] = diagnostic
                while len(state.rejected_fixes) > 8:
                    state.rejected_fixes.popitem(last=False)
                for item in list(state.pending):
                    if item['source'] == source:
                        state.pending.remove(item)
                        record = item['record']
                        if (record.get('frame_id') == source['frame_id']
                                and record.get('capture_timestamp') == source['captured_at']):
                            record['fixed_site_binding_diagnostics'] = dict(diagnostic)
                self.report['fixed_site_binding']['diagnostics'] = diagnostic
                return
            state.rejected_fixes.pop(fix.captured_at, None)
            sigma = float(fix.sigma)
            position = list(map(float, fix.position))
            if (not math.isfinite(sigma) or sigma < 0 or len(position) != 2
                    or not all(map(math.isfinite, position))):
                return
            evidence = dict(position=position, captured_at=fix.captured_at, stamp=fix.captured_at,
                frame_id=source['frame_id'], source='minimap_sift', uncertainty_units=3*sigma,
                uncertainty_basis='native_sift_sigma_3x_uncalibrated',
                absolute_verified=False, north_up=True)
            state.fixes[fix.captured_at] = evidence
            while len(state.fixes) > 8:
                state.fixes.popitem(last=False)
            for item in list(state.pending):
                if item['source'] == source:
                    state.pending.remove(item)
                    self._bind_record(**item, pose_evidence=evidence)

    def _binding_source_valid(self, source):
        state = self._shared_runtime
        return (bool(source.get('frame_id')) and source.get('icon_epoch') == state.epoch
                and source['captured_at'] > state.after
                and 0 <= self._clock.perf_counter()-source['captured_at'] <= VERIFIED_FRAME_AGE_SECONDS
                and source.get('map_id') == str(self.map_id))

    def _queue_binding(self, label, record, *, frame_id, captured_at, run_id, route_id,
                       frame_size, center, observation_time, track_id=None):
        if not self.site_binding_enabled:
            return
        state = self._shared_runtime
        with state.lock:
            source = state.sources.get(captured_at)
            if (source is None or source.get('frame_id') != frame_id
                    or source.get('run_id') != run_id or source.get('route_id') != route_id
                    or not self._binding_source_valid(source)):
                self.report['fixed_site_binding']['diagnostics'] = {'status': 'missing_or_stale_source'}
                return
            record.update(source='minimap', run_id=str(run_id), route_id=str(route_id),
                map_id=str(self.map_id), capture_timestamp=captured_at, frame_id=frame_id,
                frame_size=list(frame_size))
            item = dict(label=label, record=record, source=dict(source), frame_size=list(frame_size),
                center=list(center), observation_time=observation_time, track_id=track_id)
            evidence = state.fixes.get(captured_at)
            rejected = state.rejected_fixes.get(captured_at)
            if rejected is not None:
                record['fixed_site_binding_diagnostics'] = dict(rejected)
                self.report['fixed_site_binding']['diagnostics'] = dict(rejected)
            elif evidence is None:
                state.pending.append(item)
                record['fixed_site_binding_diagnostics'] = dict(status='awaiting_same_frame_fix',
                    frame_id=frame_id, captured_at=captured_at)
                self.report['fixed_site_binding']['diagnostics'] = {'status': 'awaiting_same_frame_fix'}
            else:
                self._bind_record(**item, pose_evidence=evidence)

    def accept_world_range(self, result, *, terrain_alt=None):
        """只接受仍在当前帧上下文内的可选距离，结合玩家 Z 轴与高程场将 60~100m 贴边目标投影为精确坐标。"""
        if result is None:
            return
        state = self._shared_runtime
        with state.lock:
            source = state.sources.get(result.captured_at)
            if (source is None or source.get('frame_id') != result.frame_id
                    or source.get('icon_epoch') != result.epoch
                    or tuple(str(source.get(k)) for k in ('run_id','route_id','map_id')) != result.context
                    or not self._binding_source_valid(source)):
                return
            state.range_results[result.captured_at] = result
            while len(state.range_results) > 4:
                state.range_results.popitem(last=False)
            reading_dicts = []
            saved_buoy_fids = getattr(self, '_saved_buoy_crop_fids', None)
            if saved_buoy_fids is None:
                saved_buoy_fids = self._saved_buoy_crop_fids = set()
            buoy_dir = getattr(self.sightings, 'directory', None) if self.sightings is not None else None
            egg_buoy_dir = (self.egg_path.parent / 'egg_evidence') if self.egg_path is not None else None
            for idx_r, r in enumerate(result.readings or ()):
                rd_dict = dict(
                    category=r.category,
                    icon_center=[round(float(r.icon_center[0]), 1), round(float(r.icon_center[1]), 1)],
                    text_box=[round(float(v), 1) for v in r.text_box],
                    text=r.text,
                    distance_m=int(r.distance_m),
                    confidence=round(float(r.confidence), 4),
                )
                crop_bgr = getattr(r, 'crop_bgr', None)
                crop_key = (str(result.frame_id), idx_r)
                target_buoy_dir = egg_buoy_dir  if r.category == 'egg' else buoy_dir
                if crop_bgr is not None and target_buoy_dir is not None and crop_key not in saved_buoy_fids:
                    try:
                        fname = _buoy_crop_filename(result.frame_id, idx_r)
                        if _enqueue_buoy_crop_write(target_buoy_dir / fname, crop_bgr):
                            saved_buoy_fids.add(crop_key)
                            if len(saved_buoy_fids) > 256:
                                saved_buoy_fids.clear()
                            rd_dict['crop'] = fname
                    except Exception:
                        pass
                reading_dicts.append(rd_dict)
            probe_snapshot = dict(
                frame_id=result.frame_id,
                captured_at=result.captured_at,
                status=result.status,
                icon_counts=dict(getattr(result, 'icon_counts', None) or {}),
                readings=reading_dicts,
            )
            try:
                from src.perception.debug_overlay import COLOR_CYAN, COLOR_RED, COLOR_YELLOW, OverlayBox, get_debug_overlay
                ov = get_debug_overlay()
                if ov.is_enabled():
                    ov_boxes = []
                    covered_centers = []
                    for r in (result.readings or ()):
                        cx, cy = float(r.icon_center[0]), float(r.icon_center[1])
                        covered_centers.append((r.category, cx, cy))
                        tx, ty, tw, th = (float(v) for v in r.text_box)
                        bx1 = min(cx - 24.0, tx - 4.0)
                        by1 = min(cy - 24.0, ty - 4.0)
                        bx2 = max(cx + 24.0, tx + tw + 4.0)
                        by2 = max(cy + 24.0, ty + th + 4.0)
                        is_sp = (r.category == 'special')
                        lbl = f"3D特殊浮标 {r.confidence:.2f} · {int(r.distance_m)}m" if is_sp else f"3D奇波蛋 {r.confidence:.2f} · {int(r.distance_m)}m"
                        ov_boxes.append(OverlayBox(bx1, by1, bx2 - bx1, by2 - by1, lbl, COLOR_RED if is_sp else COLOR_YELLOW))
                    # Only draw world buoys with valid OCR distance (raw_icons never enter 3D ray/binding)
                    ov.update_layer("world_buoy", ov_boxes)
            except Exception:
                pass
            prev_recent = list((self.report.get('world_range_enhancement') or {}).get('recent') or [])
            if probe_snapshot['readings'] or any(probe_snapshot['icon_counts'].values()):
                prev_recent.append(probe_snapshot)
                del prev_recent[:-64]
            self.report['world_range_enhancement'] = dict(status=result.status,
                readings=len(result.readings), frame_id=result.frame_id, captured_at=result.captured_at,
                optional=True, distance_semantics='3d_sphere_z_corrected_horizontal',
                icon_counts=probe_snapshot['icon_counts'], recent=prev_recent)
            # OCR迟到可重放当前同帧记录；绝不把旧距离贴到更新后的目标上。
            records = [('egg', row) for row in self.eggs]
            records += [('special', row) for row in getattr(self.sightings, 'records', ())]
            from src.perception.world_range import unique_range_evidence
            from src.autopilot.scan_pulse import project_3d_distance_to_horizontal
            for label, row in records:
                if row.get('frame_id') != result.frame_id or row.get('capture_timestamp') != result.captured_at:
                    continue
                # 纯文本记录同帧 3D 浮标详细观测（屏幕坐标、OCR 原文、距离、置信度、图标计数），便于与同帧小地图 JPG 对照
                row['world_3d_range_probe'] = probe_snapshot
                if label == 'egg':
                    self._egg_dirty = True
                pose = state.fixes.get(result.captured_at)
                if pose is not None:
                    self._bind_record(label=label, record=row, source=source, frame_size=row['frame_size'],
                        center=(row.get('icon') or {}).get('center'), observation_time=row['last_seen'],
                        track_id=None, pose_evidence=pose, range_recheck=True)
                # v77：若为 60~100m 贴边目标且拿到唯一 3D 浮标距离，结合玩家高度 Z 与地形高程场单帧反算精确 2D 坐标
                if row.get('edge_clamped') and pose is not None:
                    same_cnt = sum(1 for lb, rr in records if lb == label
                                   and rr.get('frame_id') == result.frame_id
                                   and rr.get('capture_timestamp') == result.captured_at)
                    ev = unique_range_evidence(result, label=label, frame_id=result.frame_id,
                                               captured_at=result.captured_at, context=result.context,
                                               same_category_count=same_cnt)
                    proof = ev.get('proof') if isinstance(ev, dict) else None
                    d3 = (proof.get('distance_m') if isinstance(proof, dict) else None)
                    if d3 is None and isinstance(ev, dict):
                        d3 = ev.get('distance_m')
                    pxy = pose.get('position') if isinstance(pose, dict) else getattr(pose, 'position', None)
                    off = ((row.get('icon') or {}).get('pixel_offset')
                           or (row.get('icon') or {}).get('offset_px')
                           or row.get('pixel_offset'))
                    if d3 is not None and pxy is not None and off is not None and len(off) == 2:
                        dx_px, dy_px = float(off[0]), float(off[1])
                        if math.hypot(dx_px, dy_px) > 1.0:
                            # 小地图 +x=东, -y=北 -> APAP 世界航向 0°=东, 90°=北
                            brg = math.degrees(math.atan2(-dy_px, dx_px)) % 360.0
                            obs_t = float(row.get('capture_timestamp') or row.get('last_seen') or self._clock.time())
                            est_z = (terrain_alt.live_est_z(obs_t) if hasattr(terrain_alt, 'live_est_z')
                                     else getattr(terrain_alt, 'est_z', None)) if terrain_alt is not None else None
                            gfn = getattr(terrain_alt, 'ground_z', None) if terrain_alt is not None else None
                            if est_z is None and callable(gfn):
                                gz0 = gfn((float(pxy[0]), float(pxy[1])))
                                est_z = (gz0 + 35.0) if gz0 is not None else 0.0
                            dh, (tx, ty) = project_3d_distance_to_horizontal(
                                float(d3), float(est_z or 0.0), gfn,
                                (float(pxy[0]), float(pxy[1])), brg, upm=self.units,
                                candidate_points_3d=self._spawn_points_3d if label == 'special' else None,
                            )
                            proj_xy = [round(tx, 1), round(ty, 1)]
                            if label == 'special':
                                row['position'] = proj_xy
                                row['estimated_world'] = proj_xy
                                row['edge_clamped'] = False
                                row['world_buoy_confirmed'] = True
                                row['suspected'] = False
                                row['classification'] = 'special_kibo'
                            w3_entry = dict(
                                t=round(float(row.get('last_seen') or self._clock.time()), 3),
                                d_3d_m=int(d3), d_horiz_m=round(dh, 1),
                                bearing_deg=round(brg, 1),
                                player_pose=[round(float(pxy[0]), 1), round(float(pxy[1]), 1)],
                                player_z=round(float(est_z), 1) if est_z is not None else None,
                                target_xy=proj_xy,
                            )
                            row['world_3d_range'] = w3_entry
                            hist = row.setdefault('world_3d_history', [])
                            if isinstance(hist, list) and len(hist) < 48:
                                hist.append(w3_entry)
                            if label == 'egg':
                                self._egg_dirty = True
            # v78：3D 浮标双轨兜底（小地图疑似转正 + 小地图完全漏检时在玩家当前位置建档显示半透明虚线问号）
            if result.status == 'ok' and result.readings:
                pose_ev = state.fixes.get(result.captured_at)
                if pose_ev is None and state.fixes:
                    pose_ev = next(reversed(state.fixes.values()))
                pxy = (pose_ev.get('position') if isinstance(pose_ev, dict)
                       else getattr(pose_ev, 'position', None)) if pose_ev is not None else None
                now_ts = float(result.captured_at)
                fbuf = getattr(self, '_world_buoy_fallback_buf', None)
                if fbuf is None:
                    fbuf = self._world_buoy_fallback_buf = []
                fbuf[:] = [b for b in fbuf if now_ts - b['last_t'] <= 3.5]
                # 同帧多浮标互斥分配（双通道 special/egg 通用）：
                # 1) 同帧每个浮标最多只能匹配一条未占用的同类记录，绝不允许同一帧两个浮标重复写入同一条目标；
                # 2) 多读数对多候选时按距离物理一致性做 1 对 1 贪心最优匹配，剩余浮标进入独立兜底建档。
                claimed_row_keys: set[tuple[str, int]] = set()
                claimed_fbuf_ids: set[int] = set()
                valid_readings = [
                    (idx_rd, rd) for idx_rd, rd in enumerate(result.readings)
                    if rd.category in ('special', 'egg') and 1 <= int(rd.distance_m) <= 200
                ]
                cat_counts = {}
                for _i_rd, _rd in valid_readings:
                    cat_counts[_rd.category] = cat_counts.get(_rd.category, 0) + 1

                def _buoy_row_compatible(rr, dm_val):
                    if abs(float(rr.get('capture_timestamp') or rr.get('last_seen') or 0.0) - now_ts) > 4.0:
                        return False
                    bt = rr.get('bearing_track') or ()
                    last_bt = bt[-1] if bt and isinstance(bt[-1], dict) else {}
                    edge = bool(rr.get('edge_clamped') or last_bt.get('edge_clamped'))
                    app_m = last_bt.get('apparent_m')
                    if (not edge and isinstance(app_m, (int, float))
                            and float(app_m) < 42.0 and dm_val > float(app_m) + 38.0):
                        return False
                    return True

                # 按类别预执行 1 对 1 贪心最优匹配
                matched_row_by_idx: dict[int, dict] = {}
                for cat_k in ('special', 'egg'):
                    cat_items = [(i_rd, rd_obj) for i_rd, rd_obj in valid_readings if rd_obj.category == cat_k]
                    if not cat_items:
                        continue
                    t_rows = list(self.eggs if cat_k == 'egg' else getattr(self.sightings, 'records', ()))
                    pairs = []
                    for i_rd, rd_obj in cat_items:
                        dm_v = int(rd_obj.distance_m)
                        for rr in reversed(t_rows):
                            if not _buoy_row_compatible(rr, dm_v):
                                continue
                            bt = rr.get('bearing_track') or ()
                            last_bt = bt[-1] if bt and isinstance(bt[-1], dict) else {}
                            app_m = last_bt.get('apparent_m')
                            edge_match = 1 if (bool(rr.get('edge_clamped')) if dm_v >= 48 else (not bool(rr.get('edge_clamped')))) else 0
                            dist_gap = abs(float(dm_v) - float(app_m)) if isinstance(app_m, (int, float)) else 25.0
                            score = (edge_match, -round(dist_gap, 1), int(rr.get('observations') or 1))
                            pairs.append((score, i_rd, rr))
                    pairs.sort(key=lambda item: item[0], reverse=True)
                    used_rd_idx: set[int] = set()
                    for _sc, i_rd, rr in pairs:
                        if i_rd in used_rd_idx or (cat_k, id(rr)) in claimed_row_keys:
                            continue
                        used_rd_idx.add(i_rd)
                        claimed_row_keys.add((cat_k, id(rr)))
                        matched_row_by_idx[i_rd] = rr

                for idx_rd, rd in valid_readings:
                    cat = rd.category
                    dm = int(rd.distance_m)
                    same_cat_cnt = int(cat_counts.get(cat, 1))
                    rd_center = [round(float(rd.icon_center[0]), 1), round(float(rd.icon_center[1]), 1)]
                    rd_crop_fname = reading_dicts[idx_rd].get('crop') if idx_rd < len(reading_dicts) else None
                    rd_crop_bgr = getattr(rd, 'crop_bgr', None)
                    target_rows = self.eggs if cat == 'egg' else getattr(self.sightings, 'records', ())
                    recent_row = matched_row_by_idx.get(idx_rd)
                    if recent_row is not None:
                        recent_row['ocr_distance_m'] = dm
                        if cat == 'special':
                            recent_row['world_buoy_confirmed'] = True
                        recent_row['buoy_icon_center'] = rd_center
                        if same_cat_cnt >= 2:
                            co_ids = recent_row.setdefault('co_frame_buoy_ids', [])
                            if isinstance(co_ids, list) and result.frame_id not in co_ids:
                                co_ids.append(result.frame_id)
                                del co_ids[:-16]
                        if rd_crop_fname and cat == 'special':
                            recent_row.setdefault('images', {})['world_buoy'] = rd_crop_fname
                        if cat == 'special' and dm <= 120 and (
                            recent_row.get('suspected')
                            or recent_row.get('classification') in ('special_kibo_candidate', 'special_kibo_suspected', 'unknown_flashing')
                        ):
                            recent_row['suspected'] = False
                            recent_row['classification'] = 'special_kibo'
                            self._log(f"3D 浮标复核通过（约 {dm}m），已将疑似特殊奇波转正确认", notify=True)
                        # 仅当小地图方位角新鲜（<=1.2s）时才做 3D 浮标方位投影，避免飞行中复用过期方位角导致平行漂移射线
                        off2 = ((recent_row.get('icon') or {}).get('pixel_offset')
                                or (recent_row.get('icon') or {}).get('offset_px')
                                or recent_row.get('pixel_offset'))
                        row_ts = float(recent_row.get('capture_timestamp') or recent_row.get('last_seen') or 0.0)
                        bearing_fresh = (row_ts > 0.0 and abs(now_ts - row_ts) <= 1.2)
                        if bearing_fresh and pxy is not None and off2 is not None and len(off2) == 2 and math.hypot(float(off2[0]), float(off2[1])) > 1.0:
                            brg2 = math.degrees(math.atan2(-float(off2[1]), float(off2[0]))) % 360.0
                            est_z2 = (terrain_alt.live_est_z(now_ts) if hasattr(terrain_alt, 'live_est_z')
                                      else getattr(terrain_alt, 'est_z', None)) if terrain_alt is not None else None
                            gfn2 = getattr(terrain_alt, 'ground_z', None) if terrain_alt is not None else None
                            if est_z2 is None and callable(gfn2):
                                gz2 = gfn2((float(pxy[0]), float(pxy[1])))
                                est_z2 = (gz2 + 35.0) if gz2 is not None else 0.0
                            dh2, (tx2, ty2) = project_3d_distance_to_horizontal(
                                float(dm), float(est_z2 or 0.0), gfn2,
                                (float(pxy[0]), float(pxy[1])), brg2, upm=self.units,
                                candidate_points_3d=self._spawn_points_3d if cat == 'special' else None,
                            )
                            proj2 = [round(tx2, 1), round(ty2, 1)]
                            w3_entry2 = dict(
                                t=round(now_ts, 3),
                                d_3d_m=int(dm), d_horiz_m=round(dh2, 1),
                                bearing_deg=round(brg2, 1),
                                player_pose=[round(float(pxy[0]), 1), round(float(pxy[1]), 1)],
                                player_z=round(float(est_z2), 1) if est_z2 is not None else None,
                                target_xy=proj2,
                            )
                            hist2 = recent_row.setdefault('world_3d_history', [])
                            if isinstance(hist2, list) and len(hist2) < 48:
                                hist2.append(w3_entry2)
                            if recent_row.get('edge_clamped') and not recent_row.get('world_3d_range'):
                                if cat == 'special':
                                    recent_row['position'] = proj2
                                    recent_row['estimated_world'] = proj2
                                    recent_row['edge_clamped'] = False
                                recent_row['world_3d_range'] = w3_entry2
                            # 2D多帧方位 + 3D多帧球面距离联合打分：奇波蛋与特殊奇波统一执行，近距竞争点自动转区域合并
                            try:
                                from src.map.fixed_sites import score_catalog_sites_joint
                                cur_bind = recent_row.get('fixed_site_binding')
                                contra_3d = self._single_frame_bearing_contradicted(
                                    recent_row, cur_bind, ground_z_fn=gfn2)
                                if contra_3d is not None:
                                    cur_bind = dict(
                                        cur_bind, status='bearing_candidates', reason=contra_3d,
                                        site_id=None, position=None, position_source=None,
                                    )
                                    recent_row['fixed_site_binding'] = cur_bind
                                    recent_row.pop('fixed_site_id', None)
                                already_locked = (
                                    isinstance(cur_bind, dict)
                                    and cur_bind.get('status') in ('associated', 'catalog_associated', 'region_merged')
                                )
                                if not already_locked:
                                    cand_sites = self._joint_candidate_sites(cat)
                                    if not cand_sites:
                                        from src.diagnostics.health_bus import get_health_bus
                                        get_health_bus().warn('empty_catalog_sites', 'discovery_journal',
                                                              f'{cat} 候选目录点表为空，无法执行 2D+3D 联合打分')
                                    brg_north = math.degrees(math.atan2(float(off2[0]), -float(off2[1]))) % 360.0
                                    joint = score_catalog_sites_joint(
                                        recent_row, cand_sites,
                                        units_per_meter=self.units,
                                        ground_z_fn=gfn2,
                                        current_pose=(float(pxy[0]), float(pxy[1])),
                                        current_bearing_deg=brg_north,
                                        allow_region_merge=(cat != 'egg'),
                                    )
                                    j_status = joint.get('status') if isinstance(joint, dict) else None
                                    if j_status in ('associated', 'region_merged') and joint.get('catalog_position'):
                                        from src.diagnostics.health_bus import get_health_bus
                                        get_health_bus().inc(f'joint_{cat}_{j_status}')
                                        j_pos = list(joint['catalog_position'])
                                        recent_row['position'] = j_pos
                                        recent_row['estimated_world'] = j_pos
                                        recent_row['edge_clamped'] = False
                                        recent_row['fixed_site_binding'] = joint
                                        recent_row['fixed_site_binding_diagnostics'] = dict(
                                            status=j_status, reason=joint.get('reason'),
                                            site_id=joint.get('site_id'),
                                        )
                                        if joint.get('site_id'):
                                            recent_row['fixed_site_id'] = joint['site_id']
                                        if j_status == 'region_merged':
                                            recent_row['region_merged'] = True
                                            recent_row['region_site_count'] = int(joint.get('region_site_count') or 2)
                                            if joint.get('region_site_ids'):
                                                recent_row['region_site_ids'] = list(joint['region_site_ids'])
                                            recent_row['position_source'] = 'region_merged_evidence'
                                            recent_row['coordinate_status'] = 'region_merged_evidence'
                                        if cat == 'egg':
                                            recent_row['unconfirmed'] = False
                                        else:
                                            recent_row['suspected'] = False
                                            recent_row['classification'] = 'special_kibo'
                            except Exception as exc:
                                from src.diagnostics.health_bus import get_health_bus
                                get_health_bus().error('joint_score_world_range', 'discovery_journal',
                                                       f'{cat} 3D浮标联合打分异常', exc=exc)
                        if cat == 'egg':
                            self._egg_dirty = True
                        continue
                    # 小地图完全漏检（或同帧第二个及以上浮标）：首现 <= 110m 直接触发，或 3.5s 内连续 2 帧 <= 200m 触发
                    # 同帧内已占用的 fbuf 槽位不得复用；屏幕位置相距 > 140px 也视为独立目标避免 80m/46m 互相吞并
                    def _fbuf_match(b):
                        if id(b) in claimed_fbuf_ids or b['cat'] != cat or abs(b['dist'] - dm) > 45:
                            return False
                        bc = b.get('center')
                        if bc is not None and math.hypot(bc[0] - rd_center[0], bc[1] - rd_center[1]) > 140.0:
                            return False
                        return True

                    hit = next((b for b in fbuf if _fbuf_match(b)), None)
                    if hit is None:
                        hit = dict(cat=cat, dist=dm, center=rd_center, first_t=now_ts, last_t=now_ts, count=1, emitted=False)
                        fbuf.append(hit)
                    else:
                        hit['dist'] = dm
                        hit['center'] = rd_center
                        hit['last_t'] = now_ts
                        hit['count'] += 1
                    claimed_fbuf_ids.add(id(hit))
                    single_frame_max_m = 160 if self.recall_priority else 110
                    if hit['emitted'] or not (dm <= single_frame_max_m or hit['count'] >= 2):
                        continue
                    hit['emitted'] = True
                    if pxy is None or len(pxy) != 2:
                        continue
                    px, py = float(pxy[0]), float(pxy[1])
                    # 防重复建档（排除本帧已占用记录及同帧冲突记录，确保同帧双浮标各自独立建档）
                    def _is_fallback_dup(rr):
                        if (cat, id(rr)) in claimed_row_keys:
                            return False
                        if rr.get('source') != 'world_marker_fallback':
                            return False
                        if rr.get('frame_id') == result.frame_id:
                            return False
                        if result.frame_id in (rr.get('co_frame_buoy_ids') or ()):
                            return False
                        return (
                            abs(float(rr.get('last_seen') or 0.0) - now_ts) <= 10.0
                            or (isinstance(rr.get('player_pose'), (list, tuple)) and len(rr['player_pose']) == 2
                                and math.hypot(rr['player_pose'][0] - px, rr['player_pose'][1] - py) <= 80.0 * self.units)
                        )

                    dup = next((rr for rr in reversed(target_rows) if _is_fallback_dup(rr)), None)
                    if dup is not None:
                        claimed_row_keys.add((cat, id(dup)))
                        dup['last_seen'] = now_ts
                        dup['observations'] = int(dup.get('observations') or 1) + 1
                        dup['ocr_distance_m'] = dm
                        dup['buoy_icon_center'] = rd_center
                        if same_cat_cnt >= 2:
                            co_ids = dup.setdefault('co_frame_buoy_ids', [])
                            if isinstance(co_ids, list) and result.frame_id not in co_ids:
                                co_ids.append(result.frame_id)
                                del co_ids[:-16]
                        if cat == 'egg':
                            self._egg_dirty = True
                        continue
                    if cat == 'special' and self.sightings is not None:
                        rid = f"world_sp_{len(self.sightings.records) + 1:04d}"
                        rec = dict(
                            id=rid,
                            run_id=source.get('run_id'),
                            route_id=source.get('route_id'),
                            map_id=str(self.map_id),
                            first_seen=now_ts,
                            last_seen=now_ts,
                            capture_timestamp=now_ts,
                            frame_id=result.frame_id,
                            observations=1,
                            source='world_marker_fallback',
                            classification='world_buoy_fallback',
                            suspected=True,
                            suspected_reason='world_buoy_only',
                            ocr_distance_m=dm,
                            screen_xy=rd_center,
                            buoy_icon_center=rd_center,
                            player_pose=[round(px, 1), round(py, 1)],
                            estimated_position=[round(px, 1), round(py, 1)],
                            world_3d_range_probe=probe_snapshot,
                        )
                        if same_cat_cnt >= 2:
                            rec['co_frame_buoy_ids'] = [result.frame_id]
                        if rd_crop_fname:
                            rec['images'] = {'minimap': rd_crop_fname, 'world_buoy': rd_crop_fname}
                            rec['image'] = f"special_icons/{rd_crop_fname}"
                        self.sightings.records.append(rec)
                        claimed_row_keys.add((cat, id(rec)))
                        self._log(f"3D 浮标兜底发现疑似特殊奇波（距约 {dm}m，玩家位置 x {px:.1f} · y {py:.1f}）", notify=True)
                    # 奇波蛋必须绑定已知目录站点；仅见 3D 浮标缺少小地图方位且无法唯一绑定，不再在玩家位置生成未绑定的 world_egg 兜底记录。
            self._publish_live_snapshot()

    def _joint_candidate_sites(self, label):
        """统一提取多帧 2D+3D 联合打分所需的目录点位字典列表（奇波蛋与特殊奇波双通道共用）。"""
        state = getattr(self, '_shared_runtime', None)
        binder = getattr(state, 'binder', None) if state is not None else None
        raw_sites = (binder.sites.get(label) if (binder is not None and isinstance(getattr(binder, 'sites', None), dict)) else None) or ()
        if not raw_sites and label == 'egg' and isinstance(self.fixed_catalog, dict):
            raw_sites = self.fixed_catalog.get('eggs') or ()
        out = []
        # 特殊奇波附加 3D 刷点高程 z，便于直接算真实 3D 球面距
        z_pts = self._spawn_points_3d if label == 'special' else ()
        for s in raw_sites:
            if not isinstance(s, dict):
                continue
            pos = s.get('position')
            if not isinstance(pos, (list, tuple)) or len(pos) < 2:
                continue
            sx, sy = float(pos[0]), float(pos[1])
            sz = float(pos[2]) if len(pos) >= 3 and isinstance(pos[2], (int, float)) else None
            if sz is None and z_pts:
                best_dz = 2.5 * self.units
                for zx, zy, zz in z_pts:
                    d_xy = math.hypot(zx - sx, zy - sy)
                    if d_xy <= best_dz:
                        best_dz = d_xy
                        sz = zz
            item = dict(s)
            item['position'] = [sx, sy, sz] if sz is not None else [sx, sy]
            out.append(item)
        if not out and label == 'special':
            for idx_z, (zx, zy, zz) in enumerate(z_pts):
                out.append(dict(site_id=f'spawn_3d_{idx_z}', kind='special', position=[zx, zy, zz]))
        return out

    def _inherit_seed_binding(self, label, record, track_id):
        """先前原帧位置与当前双帧类别确认分开核验，不借跨轨seed补坐标。"""
        if track_id is None:
            return
        from src.map.site_binding import qualified_site_binding, SUPPORT_MAX_GAP
        seed = self._shared_runtime.seed_bindings.get((label, track_id))
        if not seed or not 0 <= record.get('last_seen', 0)-seed.get('last_seen', 0) <= SUPPORT_MAX_GAP:
            return
        context = [record.get(key) for key in ('run_id','route_id','map_id')]
        if context != [seed.get(key) for key in ('run_id','route_id','map_id')]:
            return
        evidence = record.get('shared_icon_tracking') or {}
        history = evidence.get('source_history') or []
        if not any(row.get('frame_id') == seed.get('frame_id')
                   and row.get('captured_at') == seed.get('capture_timestamp') for row in history):
            return
        previous = qualified_site_binding(seed, self.units)
        if previous is None:
            return
        candidate = dict(record, fixed_site_binding=deepcopy(seed['fixed_site_binding']),
            fixed_site_binding_source=deepcopy(seed['fixed_site_binding']['source_evidence'][-1]))
        if qualified_site_binding(candidate, self.units) is not None:
            record['fixed_site_binding'] = candidate['fixed_site_binding']
            record['fixed_site_binding_source'] = candidate['fixed_site_binding_source']

    def _single_frame_bearing_contradicted(self, record, result, *, ground_z_fn=None):
        """单帧 2D 射线缺少距离约束；巡航绑定前用同目标已积累的多帧 2D/3D 证据核验，阻止误绑空巢/错点。"""
        if (not isinstance(result, dict) or result.get('method') != 'same_frame_bearing_catalog'
                or result.get('status') != 'catalog_associated'):
            return None
        spos = result.get('position')
        units = float(getattr(self, 'units', 0.0) or 0.0)
        if (not isinstance(spos, (list, tuple)) or len(spos) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in spos)
                or not (math.isfinite(units) and units > 0.0)):
            return None
        sx, sy = float(spos[0]), float(spos[1])
        # 查询候选站点地形高程，用于把 3D 浮标斜距精确折算为水平距离
        site_z = None
        site_id = result.get('site_id')
        label = result.get('label')
        if site_id and label in ('egg', 'special') and hasattr(self, '_joint_candidate_sites'):
            try:
                for cs in (self._joint_candidate_sites(label) or ()):
                    if cs.get('site_id') == site_id:
                        cpos = cs.get('position')
                        if (isinstance(cpos, (list, tuple)) and len(cpos) == 3
                                and isinstance(cpos[2], (int, float)) and math.isfinite(cpos[2])):
                            site_z = float(cpos[2])
                        break
            except Exception:
                site_z = None
        if site_z is None and callable(ground_z_fn):
            try:
                gz = ground_z_fn((sx, sy))
                if isinstance(gz, (int, float)) and math.isfinite(gz):
                    site_z = float(gz)
            except Exception:
                site_z = None
        # 1. 多帧小地图方位与非贴边距离一致性
        bearing_mismatches = 0
        for obs in (record.get('bearing_track') or ()):
            if not isinstance(obs, dict):
                continue
            pose = obs.get('player_pose')
            brg = obs.get('bearing_deg')
            if (not isinstance(pose, (list, tuple)) or len(pose) != 2
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose)):
                continue
            dx, dy = sx - float(pose[0]), sy - float(pose[1])
            dist_m = math.hypot(dx, dy) / units
            app_m = obs.get('apparent_m')
            if (obs.get('edge_clamped') is False and isinstance(app_m, (int, float))
                    and math.isfinite(app_m) and abs(dist_m - float(app_m)) > 30.0):
                return 'contradicted_by_unclamped_distance'
            if isinstance(brg, (int, float)) and math.isfinite(brg) and dist_m >= 15.0:
                exp_brg = math.degrees(math.atan2(dx, dy)) % 360.0
                err = abs((exp_brg - float(brg) + 180.0) % 360.0 - 180.0)
                gate = max(28.0, math.degrees(math.atan2(20.0, dist_m)))
                if err > 45.0:
                    return 'contradicted_by_bearing_track'
                if err > gate:
                    bearing_mismatches += 1
        if bearing_mismatches >= 2:
            return 'contradicted_by_bearing_track'
        # 2. 3D 浮标折算水平距物理上界与多帧实测位置一致性
        target_dists = []
        horiz_mismatches = 0
        for w in (record.get('world_3d_history') or ()):
            if not isinstance(w, dict):
                continue
            pose = w.get('player_pose')
            d3d = w.get('d_3d_m')
            if (isinstance(pose, (list, tuple)) and len(pose) == 2
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose)
                    and isinstance(d3d, (int, float)) and math.isfinite(d3d) and float(d3d) > 0.0):
                d3d_f = float(d3d)
                hdist = math.hypot(sx - float(pose[0]), sy - float(pose[1])) / units
                pz = w.get('player_z')
                d_horiz_logged = w.get('d_horiz_m')
                if (isinstance(pz, (int, float)) and math.isfinite(pz) and site_z is not None):
                    dz = float(pz) - site_z
                    if abs(dz) > d3d_f + max(15.0, d3d_f * 0.2):
                        return 'contradicted_by_3d_horizontal_range'
                    d_horiz_expected = math.sqrt(max(0.0, d3d_f * d3d_f - dz * dz))
                    tol = max(20.0, d_horiz_expected * 0.25)
                    if hdist > d_horiz_expected + tol:
                        return 'contradicted_by_3d_horizontal_range'
                    if abs(hdist - d_horiz_expected) > max(28.0, d_horiz_expected * 0.30):
                        horiz_mismatches += 1
                elif (isinstance(d_horiz_logged, (int, float)) and math.isfinite(d_horiz_logged)
                        and float(d_horiz_logged) > 0.0):
                    d_horiz_eff = min(float(d_horiz_logged), d3d_f)
                    if hdist > d_horiz_eff + max(20.0, d_horiz_eff * 0.25):
                        return 'contradicted_by_3d_horizontal_range'
                else:
                    if hdist > d3d_f + max(20.0, d3d_f * 0.25):
                        return 'contradicted_by_3d_horizontal_range'
            txy = w.get('target_xy')
            if (isinstance(txy, (list, tuple)) and len(txy) == 2
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in txy)):
                target_dists.append(math.hypot(sx - float(txy[0]), sy - float(txy[1])) / units)
        if horiz_mismatches >= 2:
            return 'contradicted_by_3d_horizontal_range'
        if len(target_dists) >= 2:
            target_dists.sort()
            if target_dists[len(target_dists) // 2] > 35.0:
                return 'contradicted_by_3d_position'
        return None

    def _bind_record(self, *, label, record, source, frame_size, center, observation_time,
                     track_id, pose_evidence, range_recheck=False):
        state = self._shared_runtime
        if not self._binding_source_valid(source):
            return
        # 记录已经被新帧更新时，不把旧 pose 与新 icon 拼接。旧帧快照只在 binder 内支持同址确认。
        context = (str(source['run_id']), str(source['route_id']), str(self.map_id))
        if context != state.binding_context:
            state.binder.reset()
            state.binding_context = context
        from src.perception.world_range import unique_range_evidence
        rows = self.eggs if label == 'egg' else getattr(self.sightings, 'records', ())
        count = sum(row.get('frame_id') == source['frame_id']
                    and row.get('capture_timestamp') == source['captured_at'] for row in rows)
        range_evidence = unique_range_evidence(state.range_results.get(source['captured_at']),
            label=label, frame_id=source['frame_id'], captured_at=source['captured_at'],
            context=context, same_category_count=count)
        if range_recheck:
            from src.map.site_binding import _snapshot
            from src.map.bearing_catalog import associate_bearing
            snapshot = _snapshot(center=center, frame_size=frame_size, frame_id=source['frame_id'],
                captured_at=source['captured_at'], observation_time=observation_time, context=context,
                pose_evidence=pose_evidence, now=self._clock.perf_counter(), map_id=str(self.map_id))
            from src.map.site_binding import _project
            if _project(snapshot, self.units, self.radius_m)['mode'] != 'bearing':
                return
            result = associate_bearing(snapshot, state.binder.sites[label], label=label, units=self.units,
                radius_m=self.radius_m, max_range_m=self.max_range_m, discover_m=self.discover_m,
                catalog_fingerprint=state.binder.fingerprint, range_evidence=range_evidence)
        else:
            result = state.binder.observe(label, center=center, frame_size=frame_size,
                frame_id=source['frame_id'], captured_at=source['captured_at'],
                observation_time=observation_time, context=context, pose_evidence=pose_evidence,
                now=self._clock.perf_counter(), track_id=track_id, range_evidence=range_evidence)
        contra = self._single_frame_bearing_contradicted(record, result)
        if contra is not None:
            result = dict(result, status='bearing_candidates', reason=contra,
                          site_id=None, position=None, position_source=None)
        if record.get('frame_id') == source['frame_id'] and record.get('capture_timestamp') == source['captured_at']:
            record['fixed_site_binding_diagnostics'] = dict(status=result['status'],
                reason=result.get('reason'), frame_id=source['frame_id'], captured_at=source['captured_at'])
            previous = record.get('fixed_site_binding') or {}
            retain = (contra is None
                      and getattr(self, 'site_binding_variant', 'catalog') == 'catalog_site'
                      and previous.get('status') == 'catalog_associated'
                      and previous.get('context') == list(context)
                      and (result.get('projection') or {}).get('mode') == 'bearing'
                      and any(row.get('site_id') == previous.get('site_id')
                              for row in result.get('candidates', [])))
            if not retain:
                record['fixed_site_binding'] = result
                if result.get('source_evidence'):
                    record['fixed_site_binding_source'] = deepcopy(result['source_evidence'][-1])
            # 多帧 2D 射线 + 3D 球面距联合补强：当单帧绑定仍停留在 bearing/ambiguous 时，
            # 统一对奇波蛋与特殊奇波运行多帧联合打分，支持近距竞争点自动区域合并
            if (result.get('status') not in ('catalog_associated', 'associated', 'region_merged')
                    and not retain):
                try:
                    from src.map.fixed_sites import score_catalog_sites_joint
                    cand_sites = self._joint_candidate_sites(label)
                    if not cand_sites:
                        from src.diagnostics.health_bus import get_health_bus
                        get_health_bus().warn('empty_catalog_sites', 'discovery_journal',
                                              f'{label} 候选目录点表为空，无法执行 2D+3D 联合打分')
                    pxy_b = (pose_evidence.get('position') if isinstance(pose_evidence, dict)
                             else getattr(pose_evidence, 'position', None))
                    off_b = ((record.get('icon') or {}).get('pixel_offset')
                             or (record.get('icon') or {}).get('offset_px')
                             or record.get('pixel_offset'))
                    brg_b = (math.degrees(math.atan2(float(off_b[0]), -float(off_b[1]))) % 360.0
                             if (isinstance(off_b, (list, tuple)) and len(off_b) == 2
                                 and math.hypot(float(off_b[0]), float(off_b[1])) > 1.0) else None)
                    joint_b = score_catalog_sites_joint(
                        record, cand_sites,
                        units_per_meter=self.units,
                        current_pose=pxy_b,
                        current_bearing_deg=brg_b,
                        allow_region_merge=(label != 'egg'),
                    )
                    jb_status = joint_b.get('status') if isinstance(joint_b, dict) else None
                    if jb_status in ('associated', 'region_merged') and joint_b.get('catalog_position'):
                        from src.diagnostics.health_bus import get_health_bus
                        get_health_bus().inc(f'joint_{label}_{jb_status}')
                        jpos_b = list(joint_b['catalog_position'])
                        record['position'] = jpos_b
                        record['estimated_world'] = jpos_b
                        record['edge_clamped'] = False
                        record['fixed_site_binding'] = joint_b
                        record['fixed_site_binding_diagnostics'] = dict(
                            status=jb_status, reason=joint_b.get('reason'),
                            site_id=joint_b.get('site_id'),
                            frame_id=source['frame_id'], captured_at=source['captured_at'],
                        )
                        if joint_b.get('site_id'):
                            record['fixed_site_id'] = joint_b['site_id']
                        if jb_status == 'region_merged':
                            record['region_merged'] = True
                            record['region_site_count'] = int(joint_b.get('region_site_count') or 2)
                            if joint_b.get('region_site_ids'):
                                record['region_site_ids'] = list(joint_b['region_site_ids'])
                            record['position_source'] = 'region_merged_evidence'
                            record['coordinate_status'] = 'region_merged_evidence'
                        if label == 'egg':
                            record['unconfirmed'] = False
                        else:
                            record['suspected'] = False
                            record['classification'] = 'special_kibo'
                except Exception as exc:
                    from src.diagnostics.health_bus import get_health_bus
                    get_health_bus().error('joint_score_bind', 'discovery_journal',
                                           f'{label} 实时联合打分异常', exc=exc)
            self._egg_dirty = self._egg_dirty or label == 'egg'
        elif (result.get('status') == 'catalog_associated'
                and [record.get(key) for key in ('run_id', 'route_id', 'map_id')] == list(context)):
            # 原帧定位迟到时保留独立的近心证据，不把旧pose贴到当前图标上。
            from src.map.site_binding import qualified_site_binding
            candidate = dict(record, fixed_site_binding=result,
                fixed_site_binding_source=deepcopy(result['source_evidence'][-1]))
            if qualified_site_binding(candidate, self.units) is not None:
                record['fixed_site_binding'] = result
                record['fixed_site_binding_source'] = candidate['fixed_site_binding_source']
                self._egg_dirty = self._egg_dirty or label == 'egg'
        report = self.report['fixed_site_binding']
        report['diagnostics'] = dict(status=result['status'], reason=result.get('reason'))
        report['evidence'].append(dict(label=label, frame_id=source['frame_id'],
            captured_at=source['captured_at'], status=result['status'], site_id=result.get('site_id')))
        del report['evidence'][:-32]

    def configure_shared_icon_tracking(self, enabled, *, variant='tracked'):
        """仅由运行开始时冻结的 AA 模块选择启用；不改变旧 _track。"""
        if variant not in ('legacy', 'tracked', 'multitracked'):
            raise ValueError('未知连续识别变体')
        self.shared_icon_tracking_variant = variant
        self.shared_icon_tracking_enabled = bool(enabled)
        self.report['shared_icon_tracking'] = dict(enabled=bool(enabled),
            version=None, diagnostics={'status': 'ready' if enabled else 'legacy'}, evidence=[])

    def reset_shared_icon_tracking(self, reason='context_changed'):
        state = self._shared_runtime
        with state.lock:
            state.epoch += 1
            self._live_snapshot = None
            self._live_context = None
            state.after = self._clock.perf_counter()
            if state.tracker is not None:
                state.tracker.reset()
            state.context = None
            state.seen.clear()
            state.last_stamp = -math.inf
            state.bearings.clear()
            with state.source_lock:
                state.sources.clear()
            state.fixes.clear()
            state.rejected_fixes.clear()
            state.range_results.clear()
            state.seed_bindings.clear()
            state.pending.clear()
            state.incoming.clear()
            state.binding_context = None
            if state.binder is not None:
                state.binder.reset()
            if self.shared_icon_tracking_enabled:
                self.report['shared_icon_tracking'].update(
                    diagnostics=dict(status='reset', reason=str(reason)[:160], epoch=state.epoch), evidence=[])

    @property
    def shared_icon_epoch(self):
        return self._shared_runtime.epoch

    # ── 感知 ────────────────────────────────────────────────

    def capture(self, frame, *, force=False, pose=None, pose_error=0., pose_verified=False,
                frame_stamp=None, run_id=None, route_id=None, frame_id=None,
                trial_sink=None, minimap_eggs_enabled=True, cnn_eggs=()):
        if self.shared_icon_tracking_enabled or self.site_binding_enabled:
            with self._shared_runtime.lock:
                return self._capture(frame, force=force, pose=pose, pose_error=pose_error,
                    pose_verified=pose_verified, frame_stamp=frame_stamp, run_id=run_id,
                    route_id=route_id, frame_id=frame_id, trial_sink=trial_sink,
                    minimap_eggs_enabled=minimap_eggs_enabled, cnn_eggs=cnn_eggs)
        return self._capture(frame, force=force, pose=pose, pose_error=pose_error,
            pose_verified=pose_verified, frame_stamp=frame_stamp, run_id=run_id,
            route_id=route_id, frame_id=frame_id, trial_sink=trial_sink,
            minimap_eggs_enabled=minimap_eggs_enabled, cnn_eggs=cnn_eggs)

    def _capture(self, frame, *, force=False, pose=None, pose_error=0., pose_verified=False,
                 frame_stamp=None, run_id=None, route_id=None, frame_id=None,
                 trial_sink=None, minimap_eggs_enabled=True, cnn_eggs=()):
        """识别一帧世界画面里的特殊奇波和奇波蛋，只记内存，不落盘。

        ``pose_verified``：调用方认定该位姿可作坐标锚点；本方法再要求帧足够新鲜。
        """
        now = self._clock.perf_counter()
        min_interval = RECALL_CAPTURE_INTERVAL_SECONDS if self.recall_priority else CAPTURE_INTERVAL_SECONDS
        if not force and now-self._last_capture < min_interval:
            return
        if frame is None or getattr(frame, 'ndim', 0) != 3:
            return
        if self.shared_icon_tracking_enabled and not self._shared_source(
                frame, frame_id=frame_id, captured_at=frame_stamp, run_id=run_id, route_id=route_id):
            return
        self._last_capture = now
        path = self.egg_path or getattr(self.sightings, 'path', None)
        inferred_run = (Path(path).parent.name if self.egg_path is not None else
                        Path(path).parent.parent.name) if path is not None else None
        self._live_context = (run_id or self.report.get('run_id') or inferred_run, route_id)
        if not self._live_context[0]:
            self._live_context = None
        verified = (pose is not None and pose_verified and frame_stamp is not None
                    and 0 <= now-frame_stamp <= VERIFIED_FRAME_AGE_SECONDS)
        stamp = (self._clock.time() - max(0., now-frame_stamp) if frame_stamp is not None
                 else self._clock.time())
        from src.image.minimap_special_icon import (detect_special_minimap, minimap_icon_rejection,
                                                    detect_egg_minimap, can_exclude_special_minimap,
                                                    minimap_icon_edge_clamped, minimap_icon_geometry)
        from src.map.boss_sites import boss_rejection
        candidates, rejected = [], []
        self._boss_suspect_hits = {}
        scale = frame.shape[0] / 1080.
        map_center, pixel_radius = minimap_icon_geometry(frame.shape[1], frame.shape[0])
        cnn_selected = (getattr(self.detector, 'cnn_enabled', False) is True
                        or getattr(self.detector, 'cnn_selected', False) is True)
        if cnn_selected:
            special_icons = self.detector.detect(frame, world_visible=True)
            rejected.extend(getattr(self.detector, 'cnn_rejected', ()))
        else:
            special_icons = [*detect_special_minimap(frame, world_visible=True, rejected=rejected),
                             *self.detector.detect(frame, world_visible=True)]
        detector_status = getattr(self.detector, 'cnn_status', None)
        if isinstance(detector_status, dict):
            self.report['special_icon_detector'] = dict(detector_status,
                last_frame=dict(getattr(self.detector, 'cnn_diagnostics', {})),
                frame_id=frame_id, captured_at=frame_stamp)
        # 记录低置信度候选弱信号（>= 0.45 但未通过正式确认阈值），供地图「候选弱信号」可选图层排查漏检
        if cnn_selected and pose is not None and len(pose) == 2:
            raw_props = (getattr(self.detector, 'cnn_diagnostics', {}) or {}).get('proposals') or ()
            for prop in raw_props:
                if not isinstance(prop, dict) or prop.get('special_qualified'):
                    continue
                lbl = prop.get('central_label')
                prob = prop.get('central_probability')
                ctr = prop.get('center')
                if (lbl in ('special_kibo', 'egg') and isinstance(prob, (int, float))
                        and 0.45 <= float(prob) < 0.90 and isinstance(ctr, (list, tuple)) and len(ctr) == 2):
                    dx_px = float(ctr[0]) - float(map_center[0])
                    dy_px = float(ctr[1]) - float(map_center[1])
                    dist_px = math.hypot(dx_px, dy_px)
                    if dist_px > 1.0 and pixel_radius > 0:
                        est_m = min(float(self.radius_m), dist_px / float(pixel_radius) * float(self.radius_m))
                        est_x = float(pose[0]) + (dx_px / dist_px) * est_m * float(self.units)
                        est_y = float(pose[1]) + (-dy_px / dist_px) * est_m * float(self.units)
                        self._record_weak_signal(
                            label=lbl, confidence=float(prob),
                            position=(round(est_x, 1), round(est_y, 1)),
                            timestamp=float(self._clock.time()),
                            run_id=run_id, proposal=str(prop.get('proposal') or ''),
                        )
        for icon in special_icons:
            reason = minimap_icon_rejection(icon.center, frame.shape)
            if reason is None and not cnn_selected and can_exclude_special_minimap(frame, icon.center, world_visible=True):
                reason = 'excluded'
            if reason is None and not cnn_selected and self.boss_sites:
                # 仅旧规则检测器保留 boss 位置屏蔽；新版 CNN 已按 Boss 框样本视觉区分，
                # 且 Boss 本身也是奇波有概率刷成特殊奇波，不再按位置屏蔽或降级。
                offset = (icon.center[0] - map_center[0], icon.center[1] - map_center[1])
                # 位姿可以是未验证估计（屏蔽只会少报，不会造坐标），但误差必须 <=15m。
                boss = boss_rejection(offset, pixel_radius=pixel_radius, radius_m=self.radius_m,
                    edge_clamped=minimap_icon_edge_clamped(offset, scale=scale),
                    units_per_meter=self.units, pose=pose, pose_error=pose_error, sites=self.boss_sites,
                    spawns=self._plain_spawns())
                if boss is not None and boss.get('spawns'):
                    # boss 旁边的普通刷新点也说得通：不丢弃，按疑似保留（地图标“疑似”，不弹通知）。
                    self._boss_suspect_hits[tuple(map(float, icon.center))] = boss
                    suspects = self.report.setdefault('boss_site_suspects', {})
                    suspects[boss['name']] = suspects.get(boss['name'], 0) + 1
                elif boss is not None:
                    reason = 'known_boss'
                    blocks = self.report.setdefault('boss_site_blocks', {})
                    blocks[boss['name']] = blocks.get(boss['name'], 0) + 1
            if reason is not None:
                rejected.append((icon.center, getattr(icon, 'mode', None), reason))
                continue
            if any(math.dist(icon.center, previous.center) <= 6*scale for previous in candidates):
                continue
            candidates.append(icon)
        eggs = detect_egg_minimap(frame, world_visible=True)
        self._v2_egg_high_conf_centers = set()
        if self.recall_priority and cnn_selected:
            v2_eggs = list(getattr(self.detector, 'cnn_eggs', ()) or ())
            if v2_eggs:
                eggs = list(eggs)
                for item in v2_eggs:
                    ec = tuple(map(float, item[0]))
                    prob = float(item[1]) if len(item) > 1 else 0.0
                    obj = float(item[2]) if len(item) > 2 else 0.0
                    if prob >= 0.72:
                        self._v2_egg_high_conf_centers.add(ec)
                    if not any(math.dist(ec, self._shared_center(old)) <= 6*scale for old in eggs):
                        eggs.append((ec, prob, obj))
        # 启用小地图模型（老 CNN / 新-fp32 / 新-int8）时，旧蛋模板/轮廓只作初筛提案，
        # 统一交由当前选中的模型批量复核（低置信进入候选弱信号，其余否决）。
        classify_fn = getattr(self.detector, 'classify_icon_centers', None) if cnn_selected else None
        clf = getattr(self.detector, 'classifier', None) if cnn_selected else None
        is_v2_model = str(getattr(self.detector, '_effective', '') or '').startswith('minimap_icon_v2')
        egg_min_conf = 0.80 if is_v2_model else 0.85
        egg_min_margin = 0.35 if is_v2_model else 0.40
        if (callable(classify_fn) or clf is not None) and eggs:
            verified_eggs = []
            pending_eggs = []
            pending_centers = []
            for egg in eggs:
                ec = self._shared_center(egg)
                if any(math.dist(ec, self._shared_center(ce)) <= 6*scale for ce in cnn_eggs):
                    verified_eggs.append(egg)
                    continue
                pending_eggs.append((egg, ec))
                pending_centers.append(ec)
            if pending_centers:
                if callable(classify_fn):
                    egg_preds = classify_fn(frame, pending_centers, scales=(128, 96))
                else:
                    egg_preds = []
                    for ec in pending_centers:
                        p = clf.predict_frame_icon(frame, ec)
                        egg_preds.append(
                            None if p is None else dict(
                                label=str(p.label), confidence=float(p.confidence),
                                margin=float(p.margin), objectness=1.0,
                            )
                        )
                for (egg, ec), pred in zip(pending_eggs, egg_preds):
                    if (isinstance(pred, dict) and pred.get('label') == 'egg'
                            and float(pred.get('objectness', 1.0)) >= 0.50
                            and float(pred.get('confidence', 0.0)) >= egg_min_conf
                            and float(pred.get('margin', 0.0)) >= egg_min_margin):
                        verified_eggs.append(egg)
                    else:
                        p_conf = float(pred.get('confidence', 0.0)) if isinstance(pred, dict) else 0.0
                        if (isinstance(pred, dict) and pred.get('label') == 'egg'
                                and 0.45 <= p_conf < egg_min_conf
                                and pose is not None and len(pose) == 2 and pixel_radius > 0):
                            dx_px, dy_px = float(ec[0]) - float(map_center[0]), float(ec[1]) - float(map_center[1])
                            dist_px = math.hypot(dx_px, dy_px)
                            if dist_px > 1.0:
                                est_m = min(float(self.radius_m), dist_px / float(pixel_radius) * float(self.radius_m))
                                self._record_weak_signal(
                                    label='egg', confidence=p_conf,
                                    position=(round(float(pose[0]) + (dx_px / dist_px) * est_m * float(self.units), 1),
                                              round(float(pose[1]) + (-dy_px / dist_px) * est_m * float(self.units), 1)),
                                    timestamp=float(self._clock.time()), run_id=run_id, proposal='egg_minimap_proposal')
                        rejected.append((ec, 'cnn', 'cnn_egg_veto'))
            eggs = verified_eggs
        if cnn_selected:
            candidates, eggs, cnn_eggs = self._arbitrate_special_cnn(
                candidates, eggs, cnn_eggs, rejected, scale=scale)
        strict_eggs = eggs
        strict_special_count = len(candidates)
        strict_egg_count = len(eggs)
        # CNN 只提供蛋 witness；规则与模型同中心只保留一次，不能给同源帧加票。
        # 输入已由 session 核验来源和结构；other_icon 从不转成 special。
        if cnn_eggs:
            eggs = list(eggs)
            for egg in cnn_eggs:
                center = self._shared_center(egg)
                if not any(math.dist(center, self._shared_center(old)) <= 6*scale for old in eggs):
                    eggs.append((tuple(center), 0., 0.) if self.shared_icon_tracking_enabled else egg)
        self._low_flicker_special_centers = set()
        self._low_flicker_egg_centers = set()
        self._single_frame_egg_centers = set()
        shared_tracks = None
        if self.shared_icon_tracking_enabled:
            candidates, eggs, shared_tracks = self._shared_track(candidates, eggs, rejected, frame,
                frame_id=frame_id, captured_at=frame_stamp, pose=pose, pose_error=pose_error,
                verified=verified, stamp=stamp)
        if eggs and minimap_eggs_enabled:
            self.record_eggs(eggs, frame, pose=pose, pose_error=pose_error,
                             pose_verified=verified, timestamp=stamp, capture_timestamp=frame_stamp,
                             run_id=run_id, route_id=route_id)
            if self._low_flicker_egg_centers or self._single_frame_egg_centers:
                for rec in reversed(self.eggs):
                    if rec.get('last_seen') != stamp:
                        continue
                    rc = tuple(map(float, (rec.get('icon') or {}).get('center', ())))
                    if len(rc) != 2:
                        continue
                    if any(math.dist(rc, pt) <= 4.0 * scale for pt in self._low_flicker_egg_centers):
                        if not rec.get('world_buoy_confirmed'):
                            rec['suspected'] = True
                            rec['suspected_reason'] = 'low_flicker'
                            self._egg_dirty = True
                    elif any(math.dist(rc, pt) <= 4.0 * scale for pt in self._single_frame_egg_centers):
                        if int(rec.get('observations') or 1) <= 1 and not rec.get('world_buoy_confirmed'):
                            rec['suspected'] = True
                            rec['suspected_reason'] = 'single_frame_egg_candidate'
                            self._egg_dirty = True
        confirmed = False
        world_checked = False
        # 大世界浮标识别暂停使用；不为小地图类别背书，也不新增世界来源碎片。
        # 原检测函数与历史记录读取保留，后续开发可独立恢复。
        if self.shared_icon_tracking_enabled:
            icons, tracks = candidates, shared_tracks
        else:
            icons, tracks = self._track(candidates, rejected, frame, pose=pose, pose_error=pose_error,
                                        verified=verified, stamp=stamp, confirmed=confirmed)
            # 常驻扫描等非 shared_icon_tracking 模式同样实时推送小地图特殊奇波与奇波蛋识别框叠加
            try:
                from src.perception.debug_overlay import COLOR_ORANGE, COLOR_RED, COLOR_YELLOW, OverlayBox, get_debug_overlay
                ov = get_debug_overlay()
                if ov.is_enabled():
                    half_ov = 16.0 * scale
                    mm_boxes = []
                    for sp_item in (icons or candidates or ()):
                        sc_pt = self._shared_center(sp_item)
                        conf = float(getattr(sp_item, 'confidence', 0.0) or 0.0)
                        mm_boxes.append(OverlayBox(sc_pt[0] - half_ov, sc_pt[1] - half_ov, 2 * half_ov, 2 * half_ov, f"特殊奇波 {conf:.2f}", COLOR_RED))
                    # Legacy mode does not feed suspected_specials into ray/sightings tracking
                    for eg_item in (eggs if minimap_eggs_enabled else ()):
                        ec_pt = self._shared_center(eg_item)
                        conf = float(getattr(eg_item, 'confidence', 0.0) or 0.0)
                        mm_boxes.append(OverlayBox(ec_pt[0] - half_ov, ec_pt[1] - half_ov, 2 * half_ov, 2 * half_ov, f"奇波蛋 {conf:.2f}", COLOR_YELLOW))
                    ov.update_layer("minimap", mm_boxes, frame_size=(frame.shape[1], frame.shape[0]))
            except Exception as exc:
                from src.diagnostics.health_bus import get_health_bus
                get_health_bus().error('minimap_overlay_legacy', 'discovery_journal', '常驻扫描小地图识别框推送异常', exc=exc)
        if icons and self.sightings is not None:
            new_ids = self.sightings.observe(icons, frame, pose=pose, pose_error=pose_error,
                                             pose_verified=verified, timestamp=stamp, world_visible=True,
                                             confirmed=confirmed, persist=False)
            self._unnotified_ids.extend(new_ids)
            self._attach_bearing_tracks(icons, tracks, stamp)
            for icon, track in zip(icons, tracks):
                record = next((r for r in reversed(self.sightings.records)
                    if r.get('last_seen') == stamp and tuple((r.get('icon') or {}).get('center', ()))
                    == tuple(icon.center)), None)
                if record is not None:
                    if (self._low_flicker_special_centers
                            and not record.get('world_buoy_confirmed')
                            and any(math.dist(tuple(icon.center), pt) <= 4.0 * scale
                                    for pt in self._low_flicker_special_centers)):
                        record['suspected'] = True
                        record['suspected_reason'] = 'low_flicker'
                        if record.get('classification') in (None, 'special_kibo'):
                            record['classification'] = 'special_kibo_suspected'
                    self._queue_binding('special', record, frame_id=frame_id, captured_at=frame_stamp,
                        run_id=run_id, route_id=route_id, frame_size=[frame.shape[1], frame.shape[0]],
                        center=icon.center, observation_time=stamp,
                        track_id=(getattr(icon, 'tracking_evidence', None) or {}).get('track_id'))
                    if not record.get('fixed_site_binding'):
                        self._inherit_seed_binding('special', record,
                            (getattr(icon, 'tracking_evidence', None) or {}).get('track_id'))
            # 延迟 OCR 只需最新一帧；每条记录各自保留锚点。
            self._pending = [(icons, frame.copy(), pose, pose_error, verified, stamp, confirmed)]
        stats = self.report.setdefault('recognition_timing',
            {'frames': 0, 'total_seconds': 0., 'max_seconds': 0.})
        duration = self._clock.perf_counter()-now
        stats['frames'] += 1
        stats['total_seconds'] += duration
        stats['max_seconds'] = max(stats['max_seconds'], duration)
        counts = dict(strict_special_candidates=strict_special_count, strict_egg_candidates=strict_egg_count,
                      confirmed_special=len(icons), confirmed_egg=len(eggs) if minimap_eggs_enabled else 0)
        for key, count in counts.items():
            stats[key] = stats.get(key, 0) + count
        stats['last_source'] = dict(frame_id=frame_id, captured_at=frame_stamp,
            run_id=run_id, route_id=route_id, map_id=str(self.map_id), **counts)
        self._publish_live_snapshot()
        if trial_sink is not None:
            # 只提交同帧上下文；模型在独立有界工作器计算，不在识别锁内推理。
            trial_sink(frame, frame_id=frame_id, captured_at=frame_stamp,
                       observation_time=stamp, pose=pose, pose_error=pose_error,
                       pose_verified=verified, run_id=run_id, route_id=route_id,
                       legacy_eggs=strict_eggs, world_checked=world_checked)

    def _shared_source(self, frame, *, frame_id, captured_at, run_id, route_id):
        """来源身份由 task/FrameRegistry 校验；本层拒绝缺失、重复和倒序来源。"""
        state = self._shared_runtime
        report = self.report['shared_icon_tracking']
        if (not frame_id or not run_id or type(captured_at) not in (int, float)
                or not math.isfinite(captured_at)):
            report['diagnostics'] = dict(status='missing_source_identity', epoch=state.epoch)
            return False
        if not 0 <= self._clock.perf_counter()-captured_at <= VERIFIED_FRAME_AGE_SECONDS:
            report['diagnostics'] = dict(status='stale_source', epoch=state.epoch)
            return False
        if captured_at <= state.after:
            report['diagnostics'] = dict(status='source_before_reset', epoch=state.epoch)
            return False
        context = (str(run_id), str(self.map_id), route_id, state.epoch, tuple(frame.shape))
        if context != state.context:
            if state.tracker is not None:
                state.tracker.reset()
            state.context = context
            state.bearings.clear()
        if frame_id in state.seen or captured_at <= state.last_stamp:
            report['diagnostics'] = dict(status='duplicate_or_old_source', frame_id=str(frame_id), epoch=state.epoch)
            return False
        state.seen.append(frame_id)
        state.last_stamp = captured_at
        return True

    def _arbitrate_special_cnn(self, candidates, eggs, cnn_eggs, rejected, *, scale):
        """局部裁片重叠且双向唯一才比较来源；未知光斑不能给任何类别刷新票。"""
        neutral = getattr(self.detector, 'cnn_diagnostics', {}).get('neutral_candidates', ())
        gate = 18*scale  # 沿用共享跟踪的异类唯一性范围，补偿裁片中心在呼吸期的偏移。

        def unique_pairs(left, right):
            links = [[j for j, other in enumerate(right) if math.dist(center, other) <= gate]
                     for center in left]
            return [(i, match[0]) for i, match in enumerate(links)
                    if len(match) == 1 and sum(match[0] in other for other in links) == 1]

        neutral_centers = [tuple(row['center']) for row in neutral]
        raw_centers = [self._shared_center(egg) for egg in eggs]
        model_centers = [self._shared_center(egg) for egg in cnn_eggs]
        deferred_raw = {i for i, _ in unique_pairs(raw_centers, neutral_centers)}
        deferred_model = {i for i, _ in unique_pairs(model_centers, neutral_centers)}
        for i in deferred_raw:
            rejected.append((raw_centers[i], 'neutral', 'ambiguous_glare'))
        for i in deferred_model:
            rejected.append((model_centers[i], 'neutral', 'ambiguous_glare'))
        eggs = [egg for i, egg in enumerate(eggs) if i not in deferred_raw]
        cnn_eggs = [egg for i, egg in enumerate(cnn_eggs) if i not in deferred_model]
        centers = [icon.center for icon in candidates]
        model_pairs = unique_pairs(centers, [self._shared_center(egg) for egg in cnn_eggs])
        conflicts = {i for i, _ in model_pairs}
        model_conflicts = {j for _, j in model_pairs}
        raw_pairs = unique_pairs(centers, [self._shared_center(egg) for egg in eggs])
        removed_raw = {j for _, j in raw_pairs}
        superseded = [self._shared_center(eggs[j]) for i, j in raw_pairs if i not in conflicts]
        for i in conflicts:
            rejected.append((centers[i], 'cnn', 'cnn_model_class_conflict'))
        kept = [icon for i, icon in enumerate(candidates) if i not in conflicts]
        eggs = [egg for i, egg in enumerate(eggs) if i not in removed_raw]
        cnn_eggs = [egg for i, egg in enumerate(cnn_eggs) if i not in model_conflicts]
        self.report.setdefault('special_icon_detector', {})['class_arbitration'] = dict(
            overlap_gate_px=gate, legacy_egg_superseded=[list(xy) for xy in superseded],
            legacy_egg_glare_deferred=[list(raw_centers[i]) for i in sorted(deferred_raw)],
            model_egg_glare_deferred=[list(model_centers[i]) for i in sorted(deferred_model)],
            model_conflicts=[list(centers[i]) for i in sorted(conflicts)],
            policy='bidirectional_unique_patch_overlap; neutral_never_refreshes_class; distinct_targets_unchanged')
        return kept, eggs, cnn_eggs

    def _cnn_track_veto(self, label, center, rejected, *, scale=1.):
        """明确反类别只撤销同中心轨迹；背景/低置信失读不清空旧 witness。"""
        if not (getattr(self.detector, 'cnn_enabled', False) is True
                or getattr(self.detector, 'cnn_selected', False) is True):
            return False
        neutral = getattr(self.detector, 'cnn_diagnostics', {}).get('neutral_candidates', ())
        for xy, _, reason in rejected:
            gate = (18 if reason == 'cnn_model_class_conflict' else 6)*scale
            if math.dist(center, xy) > gate:
                continue
            if reason.startswith('cnn_'):
                nearby = [row for row in neutral if math.dist(center, row['center']) <= 18*scale
                          and math.dist(xy, row['center']) <= 18*scale]
                if len(nearby) == 1:
                    continue  # 同一未知光斑的偏心类别结果不能推翻已确认 witness。
            if (reason == 'cnn_model_class_conflict' or label == 'special'
                    and reason in ('cnn_egg', 'cnn_other_icon', 'known_boss')):
                return True
        return False

    def _shared_track(self, candidates, eggs, rejected, frame, *, frame_id, captured_at,
                      pose, pose_error, verified, stamp):
        from src.perception import icon_tracking
        from src.map.minimap_icon_tracker import IconTrack, MinimapIconTracker
        from src.image.minimap_special_icon import minimap_icon_geometry
        state = self._shared_runtime
        if state.tracker is None:
            if getattr(self, 'shared_icon_tracking_variant', 'tracked') == 'multitracked':
                from src.perception.icon_multitrack import MultiIconTracker
                state.tracker = MultiIconTracker()
            else:
                state.tracker = icon_tracking.SharedIconTracker()
        # 跟踪器没有反证参数；在入口及当前测量出口撤销同中心明确类别冲突。
        # 不 reset 全部轨迹，不清除相邻蛋，也不刷新来源或 witness 时效。
        vetoed = []
        for track in list(getattr(state.tracker, '_tracks', ())):
            if self._cnn_track_veto(track.label, track.center, rejected):
                state.tracker._tracks.remove(track)
                state.bearings.pop(track.track_id, None)
                vetoed.append(track.track_id)
        neutral = ()
        if (getattr(self.detector, 'cnn_enabled', False) is True
                or getattr(self.detector, 'cnn_selected', False) is True):
            neutral = [dict(row, frame_id=frame_id, captured_at=captured_at) for row in
                       getattr(self.detector, 'cnn_diagnostics', {}).get('neutral_candidates', ())]
        result = state.tracker.update(frame, frame_id=frame_id, captured_at=captured_at,
            context=state.context, specials=candidates, eggs=eggs, **({'neutral': neutral} if neutral else {}))
        for label, values in (('special', result.specials), ('egg', result.eggs)):
            entries = result.evidence.get(label, [])
            blocked = {i for i, item in enumerate(values)
                       if self._cnn_track_veto(label, self._shared_center(item), rejected)}
            for i in blocked:
                if i < len(entries):
                    vetoed.append(entries[i].get('track_id'))
            values[:] = [item for i, item in enumerate(values) if i not in blocked]
            entries[:] = [entry for i, entry in enumerate(entries) if i not in blocked]
        if vetoed:
            state.tracker._tracks[:] = [track for track in state.tracker._tracks if track.track_id not in vetoed]
            for track_id in vetoed:
                state.bearings.pop(track_id, None)
            result.diagnostics['special_cnn_vetoed_tracks'] = vetoed
            result.diagnostics['active_tracks'] = len(state.tracker._tracks)
        report = self.report['shared_icon_tracking']
        report['version'] = getattr(state.tracker, 'VERSION', icon_tracking.VERSION)
        report['diagnostics'] = result.diagnostics
        rows = [dict(entry, label=label) for label, entries in result.evidence.items()
                for entry in entries]
        report['evidence'] = rows[-32:]
        common = dict(timestamp=stamp, pose=pose, pose_verified=verified)
        for center, mode, reason in rejected:
            self.snapshots.add(frame, center, status='rejected', reason=reason, mode=mode, **common)
        # 即使首帧尚未确认，也排队真实图像裁片；CandidateSnapshots 自带数量和频率上限。
        for label, strict, output in (('special', candidates, result.specials), ('egg', eggs, result.eggs)):
            accepted = {tuple(map(float, self._shared_center(item))) for item in output}
            for item in strict:
                center = self._shared_center(item)
                confirmed = tuple(map(float, center)) in accepted
                self.snapshots.add(frame, center, status='accepted' if confirmed else 'pending',
                    reason='shared_'+label+('_confirmed' if confirmed else '_pending'),
                    mode=getattr(item, 'mode', None),
                    track=dict(frame_id=str(frame_id), captured_at=captured_at, epoch=state.epoch), **common)
        # 仅借用旧轨迹的几何记录，不调用 update（其非occluded单帧捷径不适用）。
        map_center, radius = minimap_icon_geometry(frame.shape[1], frame.shape[0])
        recorder = MinimapIconTracker(map_center=map_center, pixel_radius=radius,
            radius_m=self.radius_m, units_per_meter=self.units)
        recorder._scale = frame.shape[0] / 1080.
        evidence = result.evidence.get('special', result.evidence.get('specials', []))
        for entry in result.diagnostics.get('pending', []):
            self.snapshots.add(frame, entry['center'], status='pending', reason='shared_pending_source',
                track=entry, **common)
            seed_label = entry.get('label')
            if (seed_label in ('egg', 'special') and self.site_binding_enabled
                    and getattr(self, 'site_binding_variant', 'catalog') == 'catalog_site'
                    and (seed_label == 'egg' or entry.get('witness_strength') == 'strong')):
                # 只保存清晰类别首帧的原始内区证据，不创建发现/通知；特殊不跨轨合票。
                source = state.sources.get(captured_at) or {}
                seed = dict(source='minimap', frame_id=frame_id, capture_timestamp=captured_at,
                    classification='egg' if seed_label == 'egg' else 'special_kibo_candidate',
                    icon=dict(center=list(entry['center'])), last_seen=stamp)
                state.seed_bindings[(seed_label, entry['track_id'])] = seed
                while len(state.seed_bindings) > 16:
                    state.seed_bindings.popitem(last=False)
                self._queue_binding(seed_label, seed, frame_id=frame_id, captured_at=captured_at,
                    run_id=source.get('run_id'), route_id=source.get('route_id'),
                    frame_size=[frame.shape[1], frame.shape[0]], center=entry['center'],
                    observation_time=stamp, track_id=entry['track_id'])
            if entry.get('label') != 'special':
                continue
            key = entry['track_id']
            track = state.bearings.get(key)
            if track is None:
                track = IconTrack(state.next_id, stamp, stamp)
                state.next_id += 1
                state.bearings[key] = track
            icon = next((item for item in candidates if tuple(item.center) == tuple(entry['center'])), None)
            if icon is not None:
                recorder._record(track, icon, pose, stamp, pose_error, verified)
        tracks = []
        kept_specials = []
        for index, icon in enumerate(result.specials):
            entry = evidence[index] if index < len(evidence) else {}
            if (entry.get('flicker_evidence') or {}).get('static_no_flicker'):
                if self.recall_priority:
                    self.report.setdefault('shared_icon_tracking', {})['static_no_flicker_downgraded'] = (
                        int(self.report.get('shared_icon_tracking', {}).get('static_no_flicker_downgraded', 0)) + 1
                    )
                    self._low_flicker_special_centers.add(tuple(map(float, icon.center)))
                else:
                    self.report.setdefault('shared_icon_tracking', {})['static_no_flicker_suppressed'] = (
                        int(self.report.get('shared_icon_tracking', {}).get('static_no_flicker_suppressed', 0)) + 1
                    )
                    continue
            key = entry.get('track_id')
            track = state.bearings.get(key) if key is not None else None
            if track is None:
                track = IconTrack(state.next_id, stamp, stamp, confirmed=True)
                state.next_id += 1
                if key is not None:
                    state.bearings[key] = track
            track.confirmed = True
            recorder._record(track, icon, pose, stamp, pose_error, verified)
            tracks.append(track)
            kept_specials.append(icon)
        egg_evidence = result.evidence.get('egg', [])
        kept_eggs = []
        for index, egg_item in enumerate(result.eggs):
            e_entry = egg_evidence[index] if index < len(egg_evidence) else {}
            if (e_entry.get('flicker_evidence') or {}).get('static_no_flicker'):
                if self.recall_priority:
                    self.report.setdefault('shared_icon_tracking', {})['static_no_flicker_egg_downgraded'] = (
                        int(self.report.get('shared_icon_tracking', {}).get('static_no_flicker_egg_downgraded', 0)) + 1
                    )
                    self._low_flicker_egg_centers.add(tuple(map(float, self._shared_center(egg_item))))
                else:
                    self.report.setdefault('shared_icon_tracking', {})['static_no_flicker_egg_suppressed'] = (
                        int(self.report.get('shared_icon_tracking', {}).get('static_no_flicker_egg_suppressed', 0)) + 1
                    )
                    continue
            kept_eggs.append(egg_item)
        # 不漏报优先：单帧高置信度目标或落入已知固定蛋池容差的单帧蛋不再静默丢在 pending 里，
        # 直接以疑似/单帧条目保留并带截图，后续帧确认后自然合并升级。
        if self.recall_priority:
            sf_buf = getattr(self, '_single_frame_recall_buf', None)
            if sf_buf is None:
                sf_buf = self._single_frame_recall_buf = []
            sf_buf[:] = [b for b in sf_buf if stamp - b['t'] <= 2.5]
            egg_catalog_sites = (self.fixed_catalog.get('eggs') or ()) if isinstance(self.fixed_catalog, dict) else ()
            for entry in result.diagnostics.get('pending', []):
                p_label = entry.get('label')
                p_center = tuple(map(float, entry['center']))
                if any(b['label'] == p_label and math.dist(p_center, b['center']) <= 22.0 for b in sf_buf):
                    continue
                if p_label == 'special' and self.sightings is not None:
                    icon = next((item for item in candidates if tuple(item.center) == p_center), None)
                    if icon is not None and float(getattr(icon, 'confidence', 0.0) or 0.0) >= 0.72:
                        sf_buf.append(dict(label='special', center=p_center, t=stamp))
                        try:
                            self.sightings.observe([icon], frame, pose=pose, pose_error=pose_error,
                                                   pose_verified=verified, timestamp=stamp,
                                                   world_visible=True, confirmed=False, persist=False)
                            for rec in reversed(getattr(self.sightings, 'records', ())):
                                if (rec.get('last_seen') == stamp
                                        and tuple((rec.get('icon') or {}).get('center', ())) == tuple(icon.center)):
                                    rec['classification'] = 'special_kibo_suspected'
                                    rec['suspected'] = True
                                    rec['suspected_reason'] = 'single_frame_high_conf'
                                    break
                        except Exception:
                            pass
                elif p_label == 'egg':
                    egg_item = next((item for item in eggs if tuple(map(float, self._shared_center(item))) == p_center), None)
                    if egg_item is None:
                        continue
                    is_v2_high = any(math.dist(p_center, pt) <= 6.0 for pt in getattr(self, '_v2_egg_high_conf_centers', ()))
                    near_fixed_egg = False
                    if not is_v2_high and pose is not None and len(pose) == 2 and egg_catalog_sites and radius > 0:
                        dx_px, dy_px = p_center[0] - map_center[0], p_center[1] - map_center[1]
                        dist_px = math.hypot(dx_px, dy_px)
                        if dist_px > 1.0:
                            est_m = min(float(self.radius_m), dist_px / float(radius) * float(self.radius_m))
                            est_x = float(pose[0]) + (dx_px / dist_px) * est_m * float(self.units)
                            est_y = float(pose[1]) + (-dy_px / dist_px) * est_m * float(self.units)
                            for site in egg_catalog_sites:
                                spos = site.get('position') if isinstance(site, dict) else None
                                if isinstance(spos, (list, tuple)) and len(spos) == 2:
                                    if math.hypot(est_x - float(spos[0]), est_y - float(spos[1])) <= 35.0 * float(self.units):
                                        near_fixed_egg = True
                                        break
                    if is_v2_high or near_fixed_egg:
                        sf_buf.append(dict(label='egg', center=p_center, t=stamp))
                        self._single_frame_egg_centers.add(p_center)
                        kept_eggs.append(egg_item)
        # 低置信度特殊奇波候选（CNN 处于疑似区间）：
        # 必须满足：同位置 >=2 次观测（0.3s~4.0s）、局部确有紫色图标像素（过滤纯金白奇波蛋闪光）、
        # 且当前帧及近 4s 内同方位/同位置无已识别奇波蛋，才记为疑似特殊奇波。
        unmatched_glares = [
            row for row in (result.diagnostics.get('neutral_pending') or ())
            if isinstance(row, dict) and row.get('status') != 'existing_identity_supported'
            and isinstance(row.get('center'), (list, tuple)) and len(row['center']) == 2
        ]
        near_confirmed = (
            [self._shared_center(x) for x in kept_specials]
            + [self._shared_center(x) for x in kept_eggs]
            + [self._shared_center(x) for x in eggs]
        )
        recent_egg_bearings = [
            float((e.get('icon') or {}).get('bearing_deg'))
            for e in self.eggs[-16:]
            if abs(stamp - float(e.get('last_seen') or 0.0)) <= 4.5
            and (e.get('icon') or {}).get('bearing_deg') is not None
        ]
        recent_egg_centers = [
            tuple(map(float, (e.get('icon') or {}).get('center')))
            for e in self.eggs[-16:]
            if abs(stamp - float(e.get('last_seen') or 0.0)) <= 4.5
            and isinstance((e.get('icon') or {}).get('center'), (list, tuple))
            and len((e.get('icon') or {}).get('center')) == 2
        ]
        def _near_recent_egg(pt):
            if any(math.dist(pt, oc) <= 28.0 for oc in near_confirmed) or any(math.dist(pt, ec) <= 28.0 for ec in recent_egg_centers):
                return True
            if recent_egg_bearings:
                from src.image.minimap_special_icon import minimap_icon_geometry
                mc0, _ = minimap_icon_geometry(frame.shape[1], frame.shape[0])
                brg0 = math.degrees(math.atan2(pt[0] - mc0[0], -(pt[1] - mc0[1]))) % 360.0
                if any(abs((brg0 - eb + 180.0) % 360.0 - 180.0) <= 22.0 for eb in recent_egg_bearings):
                    return True
            return False
        def _has_purple_core(pt):
            try:
                import cv2 as _cv2
                from src.image.minimap_special_icon import _purple_mask
                cx0, cy0 = int(round(pt[0])), int(round(pt[1]))
                r0 = max(8, int(round(12 * frame.shape[0] / 1080.0)))
                y0, y1 = max(0, cy0 - r0), min(frame.shape[0], cy0 + r0)
                x0, x1 = max(0, cx0 - r0), min(frame.shape[1], cx0 + r0)
                roi0 = frame[y0:y1, x0:x1, :3]
                if roi0.size == 0:
                    return False
                hsv0 = _cv2.cvtColor(roi0, _cv2.COLOR_BGR2HSV)
                min_purple = 6 if self.recall_priority else 12
                return int(_purple_mask(roi0, hsv0).sum()) >= min_purple
            except Exception:
                return False
        suspected_cnn = (getattr(self.detector, 'cnn_diagnostics', None) or {}).get('suspected_specials') or ()
        try:
            from src.perception.debug_overlay import COLOR_ORANGE, COLOR_RED, COLOR_YELLOW, OverlayBox, get_debug_overlay
            ov = get_debug_overlay()
            if ov.is_enabled():
                scale_ov = frame.shape[0] / 1080.0
                half_ov = 16.0 * scale_ov
                mm_boxes = []
                for sp_item in kept_specials:
                    sc_pt = self._shared_center(sp_item)
                    conf = float(getattr(sp_item, 'confidence', 0.0) or 0.0)
                    mm_boxes.append(OverlayBox(sc_pt[0] - half_ov, sc_pt[1] - half_ov, 2 * half_ov, 2 * half_ov, f"特殊奇波 {conf:.2f}", COLOR_RED))
                for cand in suspected_cnn:
                    if isinstance(cand, dict) and isinstance(cand.get('center'), (list, tuple)) and len(cand['center']) == 2:
                        sc_pt = (float(cand['center'][0]), float(cand['center'][1]))
                        if _near_recent_egg(sc_pt) or not _has_purple_core(sc_pt):
                            continue
                        conf = float(cand.get('confidence', 0.0) or 0.0)
                        mm_boxes.append(OverlayBox(sc_pt[0] - half_ov, sc_pt[1] - half_ov, 2 * half_ov, 2 * half_ov, f"疑似奇波 {conf:.2f}", COLOR_ORANGE))
                for eg_item in kept_eggs:
                    ec_pt = self._shared_center(eg_item)
                    conf = float(getattr(eg_item, 'confidence', 0.0) or 0.0)
                    mm_boxes.append(OverlayBox(ec_pt[0] - half_ov, ec_pt[1] - half_ov, 2 * half_ov, 2 * half_ov, f"奇波蛋 {conf:.2f}", COLOR_YELLOW))
                ov.update_layer("minimap", mm_boxes, frame_size=(frame.shape[1], frame.shape[0]))
        except Exception:
            pass
        emitted_suspected_centers = []
        if suspected_cnn and self.sightings is not None:
            sbuf = getattr(self, '_suspected_special_buf', None)
            if sbuf is None:
                sbuf = self._suspected_special_buf = []
            sbuf[:] = [b for b in sbuf if stamp - b['last_t'] <= 4.0]
            for cand in suspected_cnn:
                if not isinstance(cand, dict) or not isinstance(cand.get('center'), (list, tuple)) or len(cand['center']) != 2:
                    continue
                sc = (float(cand['center'][0]), float(cand['center'][1]))
                if _near_recent_egg(sc) or not _has_purple_core(sc):
                    continue
                hit = next((b for b in sbuf if math.dist(sc, b['center']) <= 22.0), None)
                if hit is None:
                    hit = dict(center=sc, first_t=stamp, last_t=stamp, count=1,
                               max_conf=float(cand.get('confidence', 0.0)), emitted=False)
                    sbuf.append(hit)
                else:
                    hit['center'] = sc
                    hit['last_t'] = stamp
                    hit['count'] += 1
                    hit['max_conf'] = max(hit['max_conf'], float(cand.get('confidence', 0.0)))
                should_emit_suspected = (
                    (hit['max_conf'] >= 0.48 or (hit['count'] >= 2 and (stamp - hit['first_t']) >= 0.25))
                    if self.recall_priority
                    else (hit['count'] >= 3 and (stamp - hit['first_t']) >= 0.55)
                )
                if not hit['emitted'] and should_emit_suspected:
                    hit['emitted'] = True
                    emitted_suspected_centers.append(sc)
                    try:
                        from src.image.actual_special_kibo import IconObservation
                        from src.image.minimap_special_icon import minimap_icon_edge_clamped, minimap_icon_geometry
                        mc, _ = minimap_icon_geometry(frame.shape[1], frame.shape[0])
                        ox, oy = sc[0] - mc[0], sc[1] - mc[1]
                        bearing = math.degrees(math.atan2(ox, -oy)) % 360.0
                        obs = IconObservation(
                            center=sc,
                            bbox=(int(round(sc[0] - 16)), int(round(sc[1] - 16)), 32, 32),
                            confidence=float(hit['max_conf']),
                            edge_clamped=bool(minimap_icon_edge_clamped(sc, frame.shape)),
                            pixel_offset=(ox, oy),
                            bearing_deg=bearing,
                        )
                        # 复用已有的 observe 通道以便复用刷新门控与截图流程；
                        # 之前调用的 record() 在本类不存在，异常被吞导致疑似记录从未落盘。
                        self.sightings.observe([obs], frame, pose=pose, pose_error=pose_error,
                                               pose_verified=verified, timestamp=stamp,
                                               world_visible=True, confirmed=False, persist=False)
                        for rec in reversed(getattr(self.sightings, 'records', ())):
                            if (rec.get('last_seen') == stamp
                                    and tuple((rec.get('icon') or {}).get('center', ())) == tuple(obs.center)):
                                rec['classification'] = 'special_kibo_suspected'
                                rec['suspected'] = True
                                rec['suspected_reason'] = 'cnn_borderline'
                                break
                    except Exception:
                        pass
        # 闪烁但未被 CNN 归类为蛋/特殊的中性光斑：同位置出现 >=2 次（0.3s~3.5s）且附近无已确认/疑似/近期蛋目标时，记为 unknown_flashing（地图显示圈+问号）
        if unmatched_glares and self.sightings is not None:
            buf = getattr(self, '_unknown_flash_buf', None)
            if buf is None:
                buf = self._unknown_flash_buf = []
            buf[:] = [b for b in buf if stamp - b['last_t'] <= 3.5]
            near_any = near_confirmed + emitted_suspected_centers
            for g in unmatched_glares:
                gc = (float(g['center'][0]), float(g['center'][1]))
                if _near_recent_egg(gc) or any(math.dist(gc, oc) <= 24.0 for oc in near_any):
                    continue
                hit = next((b for b in buf if math.dist(gc, b['center']) <= 22.0), None)
                if hit is None:
                    buf.append(dict(center=gc, first_t=stamp, last_t=stamp, count=1, emitted=False))
                else:
                    hit['center'] = gc
                    hit['last_t'] = stamp
                    hit['count'] += 1
                    if not hit['emitted'] and hit['count'] >= 2 and (stamp - hit['first_t']) >= 0.3:
                        hit['emitted'] = True
                        try:
                            from src.image.actual_special_kibo import IconObservation
                            from src.image.minimap_special_icon import minimap_icon_edge_clamped, minimap_icon_geometry
                            mc, _ = minimap_icon_geometry(frame.shape[1], frame.shape[0])
                            ox, oy = gc[0] - mc[0], gc[1] - mc[1]
                            bearing = math.degrees(math.atan2(ox, -oy)) % 360.0
                            obs = IconObservation(
                                center=gc,
                                bbox=(int(round(gc[0] - 16)), int(round(gc[1] - 16)), 32, 32),
                                confidence=0.0,
                                edge_clamped=bool(minimap_icon_edge_clamped(gc, frame.shape)),
                                pixel_offset=(ox, oy),
                                bearing_deg=bearing,
                            )
                            self.sightings.observe([obs], frame, pose=pose, pose_error=pose_error,
                                                   pose_verified=verified, timestamp=stamp,
                                                   world_visible=True, confirmed=False, persist=False)
                            for rec in reversed(getattr(self.sightings, 'records', ())):
                                if (rec.get('last_seen') == stamp
                                        and tuple((rec.get('icon') or {}).get('center', ())) == tuple(obs.center)):
                                    rec['classification'] = 'unknown_flashing'
                                    rec['suspected'] = True
                                    break
                        except Exception:
                            pass
        # 共享模块自己保有限轨迹；适配历史也不能无限累计。
        while len(state.bearings) > 64:
            del state.bearings[next(iter(state.bearings))]
        return kept_specials, kept_eggs, tracks

    @staticmethod
    def _shared_center(item):
        return item.center if hasattr(item, 'center') else item[0]

    def _track(self, candidates, rejected, frame, *, pose, pose_error, verified, stamp, confirmed):
        """多帧确认 + 候选快照；返回 (本帧交给 sightings 的图标, 对应轨迹)。"""
        from src.image.minimap_special_icon import minimap_icon_geometry
        from src.map.minimap_icon_tracker import MinimapIconTracker
        height, width = frame.shape[:2]
        if self._tracker is None or self._tracker_height != height:
            map_center, pixel_radius = minimap_icon_geometry(width, height)
            self._tracker = MinimapIconTracker(map_center=map_center, pixel_radius=pixel_radius,
                                               radius_m=self.radius_m,
                                               units_per_meter=self.units)
            self._tracker_height = height
            self._track_snapshots = {}
        self._tracker.tracks[:] = [track for track in self._tracker.tracks
            if not self._cnn_track_veto('special',
                (self._tracker.map_center[0]+track.last_offset[0],
                 self._tracker.map_center[1]+track.last_offset[1]), rejected, scale=height/1080.)]
        update = self._tracker.update(candidates, frame_height=height, pose=pose, timestamp=stamp,
            world_confirmed=confirmed, pose_error=pose_error, pose_verified=verified)
        stats = self.report.setdefault('candidate_tracks', {
            'started': 0, 'confirmed': 0, 'expired_unconfirmed': 0, 'rejected': {}})
        snap = self.snapshots
        common = dict(timestamp=stamp, pose=pose, pose_verified=verified)
        for center, mode, reason in rejected:
            stats['rejected'][reason] = stats['rejected'].get(reason, 0) + 1
            snap.add(frame, center, status='rejected', reason=reason, mode=mode, **common)
        for icon, track in [*update.confirmed, *update.pending]:
            mode = getattr(icon, 'mode', None)
            entry = self._track_snapshots.get(track.track_id)
            if entry is None:
                stats['started'] += 1
                stats['confirmed'] += int(track.confirmed)
                image = snap.add(frame, icon.center, status='accepted' if track.confirmed else 'pending',
                                 reason='new_track', mode=mode, track=track.summary(), **common)
                self._track_snapshots[track.track_id] = {'image': image, 'confirmed': track.confirmed}
            elif track.confirmed and not entry['confirmed']:
                entry['confirmed'] = True
                stats['confirmed'] += 1
                snap.add(frame, icon.center, status='accepted', reason='confirmed', mode=mode,
                         track=track.summary(), **common)
        for track in update.expired:
            stats['expired_unconfirmed'] += 1
            entry = self._track_snapshots.pop(track.track_id, None) or {}
            snap.note({'event': 'track_expired_unconfirmed', 'timestamp': stamp,
                       'image': entry.get('image'), 'track': track.summary(), 'history': track.history})
        live = {track.track_id for track in self._tracker.tracks}
        for track_id in [k for k in self._track_snapshots if k not in live]:
            del self._track_snapshots[track_id]
        return [icon for icon, _ in update.confirmed], [track for _, track in update.confirmed]

    def _attach_bearing_tracks(self, icons, tracks, stamp):
        """把轨迹的方位线历史挂到对应 sightings 记录上，并做多帧交会 + 刷新点吸附。"""
        from src.map.bearing_fix import estimate_bearing_fix
        from src.map.minimap_icon_tracker import HISTORY_LIMIT
        records = getattr(self.sightings, 'records', None) or []
        for icon, track in zip(icons, tracks):
            center = tuple(map(float, icon.center))
            record = next((r for r in reversed(records) if r.get('last_seen') == stamp
                           and isinstance(r.get('icon'), dict)
                           and tuple(map(float, r['icon'].get('center', ()))) == center), None)
            if record is None:
                continue
            merged = {entry['t']: dict(entry) for entry in record.get('bearing_track') or []}
            merged.update({entry['t']: dict(entry) for entry in track.history})
            history = [merged[t] for t in sorted(merged)]
            if len(history) > HISTORY_LIMIT:
                half = HISTORY_LIMIT // 2
                history = history[:half] + history[-half:]
            record['bearing_track'] = history
            record['track_ids'] = sorted({*record.get('track_ids', []), track.track_id})
            spawns = getattr(self.sightings, 'candidates', None) or ()
            cnn_selected = (getattr(self.detector, 'cnn_enabled', False) is True
                            or getattr(self.detector, 'cnn_selected', False) is True)
            fix = estimate_bearing_fix(history, spawns, self.units,
                                       bosses=() if cnn_selected else self.boss_sites)
            record['bearing_fix'] = fix
            if cnn_selected or record.get('world_buoy_confirmed'):
                # 新版 CNN 与 3D 浮标确认不再因附近有 Boss/解密点而排除或降级为疑似
                record.pop('boss_site', None)
                record.pop('boss_suspect', None)
            else:
                verdict = self._boss_verdict(fix, record, self._boss_suspect_hits.get(center))
                if verdict is not None:
                    # 每次有判断依据就以最新结论为准；没有依据（无方位线、无坐标锚）保留上次结论。
                    key, info = verdict
                    record.pop('boss_site', None)
                    record.pop('boss_suspect', None)
                    if key is not None:
                        record[key] = info

    def _plain_spawns(self):
        """特殊奇波候选刷新点 [(id, pos)]，去掉与 boss 同坐标的条目；按候选列表对象缓存。"""
        from src.map.boss_sites import spawns_without_bosses
        source = getattr(self.sightings, 'candidates', None) or []
        if self._plain_spawn_cache[0] is not source:
            self._plain_spawn_cache = (source, spawns_without_bosses(source, self.boss_sites, self.units))
        return self._plain_spawn_cache[1]

    def _boss_verdict(self, fix, record, hit):
        """这条记录和 boss 点位的关系。

        返回 ``('boss_site', 详情)``：确定是 boss；``('boss_suspect', 详情)``：可能是 boss，
        也可能是旁边的普通刷新点（详情里 ``spawns`` 列出这些点）；``(None, None)``：确定不是；
        ``None``：本次没有判断依据。
        """
        from src.map.bearing_fix import SNAP_UNIQUE_MARGIN
        from src.map.boss_sites import near_boss_site

        def spots(items):
            return [{'point_ids': list(c['point_ids']), 'position': list(c['position'])} for c in items]

        snap = fix.get('snap') or {}
        status = snap.get('status')
        if status == 'boss':
            best = snap['best']
            site = {'name': best['name'], 'kind': best['boss_kind'], 'site': best['site'],
                    'how': 'bearing_snap'}
            near = snap.get('near_spawns') or []
            return ('boss_suspect', {**site, 'spawns': spots(near)}) if near else ('boss_site', site)
        if status == 'ambiguous' and snap.get('near_boss') is not None:
            boss, best = snap['near_boss'], snap['best']
            rivals = [c for c in snap.get('alternatives') or [] if c['kind'] == 'spawn'
                      and c['chi2'] - best['chi2'] < SNAP_UNIQUE_MARGIN]
            return 'boss_suspect', {'name': boss['name'], 'kind': boss['boss_kind'], 'site': boss['site'],
                                    'how': 'bearing_snap', 'spawns': spots([best, *rivals])}
        anchor = record.get('coordinate_anchor') or {}
        if anchor.get('position') is not None:
            near = near_boss_site(anchor['position'], self.boss_sites, self.units,
                                  uncertainty_units=anchor.get('uncertainty_units') or 0.,
                                  spawns=self._plain_spawns())
            if near is None:
                return None, None
            return ('boss_suspect', near) if near.get('spawns') else ('boss_site', near)
        if status == 'unique':
            return None, None
        if hit is not None:
            return 'boss_suspect', {**hit, 'stage': 'recognition'}
        return None

    def record_eggs(self, detections, frame, *, world=False, pose=None,
                    pose_error=0., pose_verified=False, timestamp=None, capture_timestamp=None,
                    run_id=None, route_id=None):
        """记录同来源证据，只向本帧命中的蛋发通知。"""
        from src.map.special_kibo_sightings import (observe_egg_sightings, qualified_egg_triangulation,
                                                    egg_category_confirmed)
        now = self._clock.time() if timestamp is None else timestamp
        report = getattr(self, 'report', {})
        egg_path = getattr(self, 'egg_path', None)
        run_id = run_id or report.get('run_id') or (egg_path.parent.name if egg_path is not None else None)
        current_route = report.get('current_route') or {}
        route_id = route_id if route_id is not None else current_route.get('route_id')
        # 蛋没有完整刷新点目录：共用固定Boss核对，但不借特殊奇波点表删蛋。
        boss_checks = {}
        if not world and getattr(self, 'boss_sites', None):
            from src.map.boss_sites import egg_boss_verdict
            from src.image.minimap_special_icon import (classify_minimap_candidate,
                                                        minimap_icon_edge_clamped, minimap_icon_geometry)
            from src.perception.egg_structure import egg_candidate_evidence, has_recent_model_shell
            center, pixel_radius = minimap_icon_geometry(frame.shape[1], frame.shape[0])
            kept = []
            source_fresh = (type(capture_timestamp) in (int, float) and math.isfinite(capture_timestamp)
                            and 0 <= self._clock.perf_counter()-capture_timestamp <= VERIFIED_FRAME_AGE_SECONDS)
            for detection in detections:
                xy = detection[0] if isinstance(detection, (tuple, list)) else detection.center
                offset = (xy[0]-center[0], xy[1]-center[1])
                edge = (getattr(detection, 'edge_clamped', False)
                        or minimap_icon_edge_clamped(offset, scale=frame.shape[0]/1080.))
                options = dict(edge_clamped=edge, pixel_radius=pixel_radius, radius_m=self.radius_m,
                    units_per_meter=self.units, pose=pose, pose_error=pose_error,
                    pose_verified=bool(pose_verified and source_fresh), sites=self.boss_sites)
                verdict = egg_boss_verdict(offset, **options)
                if verdict is not None:
                    kind = classify_minimap_candidate(frame, xy, world_visible=True)
                    shell = egg_candidate_evidence(frame, xy, kind)['shell']
                    shell = shell or has_recent_model_shell(getattr(detection, 'model_evidence', None))
                    if shell:
                        verdict = egg_boss_verdict(offset, shell_evidence=True, **options)
                    stats = report.setdefault('egg_boss_checks', {'excluded': 0, 'suspect': 0, 'recent': []})
                    stats[verdict['status']] += 1
                    stats['recent'].append(dict(center=list(xy), capture_timestamp=capture_timestamp,
                                                route_id=route_id, verdict=verdict))
                    del stats['recent'][:-64]
                    if verdict['status'] == 'excluded':
                        self.snapshots.add(frame, xy, status='rejected', reason='known_boss_egg',
                            timestamp=now, pose=pose, pose_verified=pose_verified)
                        continue
                    boss_checks[tuple(map(float, xy))] = verdict
                kept.append(detection)
            detections = kept
        observed = []
        new_records = observe_egg_sightings(self.eggs, detections, frame,
            units_per_meter=self.units, radius_m=self.radius_m,
            pose=pose, pose_error=pose_error, pose_verified=pose_verified,
            timestamp=now, world=world, observed=observed, capture_timestamp=capture_timestamp,
            run_id=run_id, route_id=route_id, map_id=getattr(self, 'map_id', None))
        if new_records:
            from src.image.minimap_special_icon import minimap_icon_geometry
            h, w = frame.shape[:2]
            scale = h / 1080.0
            (cx, cy), _ = minimap_icon_geometry(w, h)
            radius = 110 * scale
            roi = frame[max(0, int(cy - radius)):int(cy + radius), max(0, int(cx - radius)):int(cx + radius)]
            crop = roi if (roi is not None and roi.size > 0) else frame
            for record in new_records:
                self._egg_pending_evidence.append((record['image'], crop.copy()))

        for record in observed:
            if not world and getattr(self, 'site_binding_enabled', False):
                source = self._shared_runtime.sources.get(capture_timestamp) or {}
                self._queue_binding('egg', record, frame_id=source.get('frame_id'),
                    captured_at=capture_timestamp, run_id=run_id, route_id=route_id,
                    frame_size=[frame.shape[1], frame.shape[0]],
                    center=record.get('screen_xy') or (), observation_time=now,
                    track_id=(record.get('shared_icon_tracking') or {}).get('track_id'))
                if not record.get('fixed_site_binding'):
                    self._inherit_seed_binding('egg', record,
                        (record.get('shared_icon_tracking') or {}).get('track_id'))
            catalog = getattr(self, 'fixed_catalog', None)
            if catalog is not None:
                from src.map.fixed_sites import associate_egg_site
                fresh = (type(capture_timestamp) in (int, float) and math.isfinite(capture_timestamp)
                         and 0 <= self._clock.perf_counter()-capture_timestamp <= VERIFIED_FRAME_AGE_SECONDS)
                record['fixed_site_association'] = associate_egg_site(record, catalog,
                    units_per_meter=self.units, source_fresh=fresh)
            center = tuple(map(float, record.get('screen_xy') or ()))
            if center in boss_checks:
                record['boss_coordinate_check'] = boss_checks[center]
            else:
                record.pop('boss_coordinate_check', None)
            rid = record.get('id')
            if rid in self._egg_notified_ids:
                continue
            if record.get('boss_coordinate_check'):
                continue  # 固定Boss邻近有歧义：保留证据，不用蛋通知冒充已排除Boss。
            is_confirmed = egg_category_confirmed(record)
            if not is_confirmed or now - self._egg_notify_last < EGG_NOTIFY_INTERVAL_SECONDS:
                continue
            anchor_pos = (record.get('coordinate_anchor') or {}).get('position')
            tri_pos = (qualified_egg_triangulation(record, self.units) or {}).get('position')
            if anchor_pos:
                detail = f"实测坐标 x {anchor_pos[0]:.1f} · y {anchor_pos[1]:.1f}"
            elif tri_pos:
                detail = f"多方位射线交会坐标 x {tri_pos[0]:.1f} · y {tri_pos[1]:.1f}"
            else:
                detail = "附近感知，尚无可靠坐标"
            source = '世界浮标' if record.get('source') == 'world_marker' else '小地图'
            self._log(f"奇波蛋发现（{source}）{detail}", notify=True)
            self._egg_notify_last = now
            self._egg_notified_ids.add(rid)
        self._egg_dirty = self._egg_dirty or bool(observed or new_records)
        return len(observed)

    # ── 落盘 ────────────────────────────────────────────────

    def _record_weak_signal(self, *, label, confidence, position, timestamp, run_id=None, proposal=""):
        """空间去重（同类别 15m 内保留最高置信度）记录低置信度弱信号，上限 300 条。"""
        merge_u = 15.0 * float(self.units)
        for existing in self._weak_signals:
            if existing['label'] == label and math.dist(existing['position'], position) <= merge_u:
                existing['observations'] = int(existing.get('observations', 1)) + 1
                existing['last_seen'] = timestamp
                if confidence > existing['confidence']:
                    existing['confidence'] = round(confidence, 3)
                    existing['position'] = [position[0], position[1]]
                self._weak_signals_dirty = True
                return
        if len(self._weak_signals) >= 300:
            return
        self._weak_signals.append({
            'map_id': self.map_id,
            'run_id': run_id,
            'label': label,
            'confidence': round(confidence, 3),
            'position': [position[0], position[1]],
            'first_seen': timestamp,
            'last_seen': timestamp,
            'observations': 1,
            'proposal': proposal,
        })
        self._weak_signals_dirty = True

    def flush_weak_signals(self):
        if not self._weak_signals_dirty or self.egg_path is None:
            return
        path = Path(self.egg_path).parent / 'weak_signals.json'
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps({
                'schema': 1,
                'map_id': self.map_id,
                'units_per_meter': self.units,
                'weak_signals': self._weak_signals,
            }, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(path)
            self._weak_signals_dirty = False
        except OSError:
            pass

    def flush(self):
        """通知新发现、做一次 OCR 距离复核，并把特殊奇波、奇波蛋和候选快照写盘。"""
        self.flush_eggs()
        self.flush_weak_signals()
        if not self.snapshots.flush():
            self._log(f"candidate snapshot write deferred: {self.snapshots.write_error}")
        store = self.sightings
        if store is None:
            return
        for identity in self._unnotified_ids:
            record = next((r for r in store.records if r["id"] == identity), None)
            if record is None:
                continue
            boss = record.get('boss_site')
            if boss is not None:
                # 固定 boss 点位（黑名单）：照常记录原始证据，不弹通知。
                self._log(f"特殊奇波候选 [{identity}] 落在已知 boss 点位 {boss['name']} "
                          f"{boss['site']}，不通知")
                continue
            suspect = record.get('boss_suspect')
            if suspect is not None:
                spots = ' / '.join(f"x {s['position'][0]:.1f} · y {s['position'][1]:.1f}"
                                   for s in suspect.get('spawns', [])[:3]) or '未定'
                self._log(f"疑似特殊奇波 [{identity}] 靠近 boss {suspect['name']}，"
                          f"可能是旁边刷新点 {spots}；地图标为疑似，不通知")
                continue

            # 刷新点约束检查：若有候选刷新点列表，且本记录无任何匹配刷新点，判定为误报噪点不通知
            cand_spawns = record.get('candidate_spawns') or []
            snap = (record.get('bearing_fix') or {}).get('snap') or {}
            if getattr(store, 'candidates', None) and not cand_spawns and snap.get('status') not in ('unique', 'ambiguous'):
                self._log(f"忽略无匹配刷新点的特殊奇波候选 [{identity}]，不通知")
                continue

            estimate = (record.get('coordinate_anchor') or {}).get('position')
            coords = (f"x {estimate[0]:.1f} · y {estimate[1]:.1f}" if estimate is not None
                      else "附近感知，尚无可靠坐标")
            if estimate is None and snap.get('status') == 'unique':
                spot = snap['best']['position']
                coords = f"方位交会推测刷新点 x {spot[0]:.1f} · y {spot[1]:.1f}"
            self._log(f"特殊奇波图标发现 [{identity}] {coords}（未确认物种）", notify=True)
        self._unnotified_ids = []
        self._pending.clear()
        # 大世界浮标及其OCR复核暂停；只保存小地图本身的确认与关联证据。
        store.flush()
        self.report["special_discoveries"] = store.records
        self.report["special_sightings_file"] = str(store.path)
        count = len(store.records)
        if count != self._displayed_count:
            self._show_count(count, store.path)
            self._displayed_count = count

    def _confirm_distance(self, record, frame):
        from src.image.minimap_special_icon import find_distance_labels, verify_marker_above
        labels = find_distance_labels(frame, self._ocr(
            x=0.02, y=0.15, to_x=0.98, to_y=0.95, frame=frame, log=False))
        for label_center, distance_m in labels:
            if verify_marker_above(frame, label_center, distance_m) is None:
                continue
            record["ocr_distance_m"] = distance_m
            record['distance_confirmed'] = True
            record['suspected'] = False
            self._log(f"特殊奇波 double-check：3D 浮标 OCR 距离 {distance_m}m（记录 {record['id']}）",
                      notify=True)
            return

    def flush_eggs(self):
        if not self._egg_dirty or self.egg_path is None:
            return
        path = self.egg_path
        try:
            for relative, frame in self._egg_pending_evidence:
                image_path = path.parent / relative
                image_path.parent.mkdir(parents=True, exist_ok=True)
                if not write_image(image_path, frame):
                    raise OSError('彩蛋证据截图写入失败')
            from src.map.special_kibo_sightings import egg_category_confirmed
            for egg in self.eggs:
                # 确认状态单调不可逆：一旦确认过（unconfirmed=False）或满足确认条件，绝不再回退为疑似
                if egg.get('unconfirmed') is False or egg_category_confirmed(egg):
                    egg['unconfirmed'] = False
                else:
                    egg['unconfirmed'] = True
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps({'schema': 1, 'map_id': self.map_id,
                'units_per_meter': self.units, 'eggs': self.eggs},
                ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(path)
        except OSError as exc:
            self._log(f"egg store write deferred: {exc}")
            return
        self._egg_pending_evidence = []
        self._egg_dirty = False
