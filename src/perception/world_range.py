"""可选3D浮标距离证据；游离屏幕位置不参与世界坐标投影。"""
from dataclasses import dataclass, field
import math
import re
import threading
import time


_DISTANCE = re.compile(r'^([1-9]\d{0,2})\s*[mM]$')
_PATROL_YOLO_LOCK = threading.Lock()
_PATROL_YOLO_ENHANCER = None


def _get_patrol_yolo_enhancer():
    global _PATROL_YOLO_ENHANCER
    if _PATROL_YOLO_ENHANCER is not None:
        return _PATROL_YOLO_ENHANCER
    with _PATROL_YOLO_LOCK:
        if _PATROL_YOLO_ENHANCER is None:
            from src.perception.yolo_special_buoy import YoloSpecialBuoyAsyncEnhancer
            _PATROL_YOLO_ENHANCER = YoloSpecialBuoyAsyncEnhancer(
                base_interval_s=0.80,
                burst_interval_s=0.35,
                purple_burst_threshold=40,
            )
    return _PATROL_YOLO_ENHANCER


@dataclass(frozen=True)
class WorldRangeReading:
    category: str
    icon_center: tuple[float, float]
    text_box: tuple[float, float, float, float]
    text: str
    distance_m: int
    confidence: float
    # 轻量 160x120 局部裁剪图（浮标图标 + 下方距离数字），仅用于落盘复盘，不参与相等比较
    crop_bgr: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class WorldRangeResult:
    frame_id: str
    captured_at: float
    context: tuple[str, str, str]
    epoch: int
    readings: tuple[WorldRangeReading, ...]
    status: str
    # 记录OCR/冲突过滤前的全部同类图标；旧构造缺失计数时只走方位路径。
    icon_counts: dict[str, int] = field(default_factory=dict)
    # 图标命中中心点（含 OCR 未读出距离的帧），仅供调试叠加层稳定画框
    raw_icons: tuple[tuple[str, tuple[float, float]], ...] = ()


def read_world_ranges(frame, ocr, *, max_candidates=4, budget_seconds=.8, clock=time,
                      icon_counts=None, raw_icons_out=None):
    """图标下方局部OCR；可选输出原始图标计数，保持二元返回值兼容。"""
    from src.image.minimap_special_icon import detect_egg_world, detect_world_marker, world_buoy_matches_kind
    started = clock.perf_counter()
    if icon_counts is not None:
        icon_counts.clear()
    if raw_icons_out is not None:
        raw_icons_out.clear()
    try:
        if frame is None or getattr(frame, 'ndim', 0) != 3:
            return (), 'invalid_frame'
        height, width = frame.shape[:2]
        scale = height / 1080.
        raw_egg = [('egg', tuple(hit[0])) for hit in detect_egg_world(frame, world_visible=True)]
        raw_sp = [('special', tuple(hit[0])) for hit in detect_world_marker(frame, world_visible=True)]
        # 巡航特殊奇波增强（独立 YOLO 后台异步兜底，默认关闭；仅增强特殊奇波 3D 浮标）
        try:
            from src.image.actual_special_kibo import is_patrol_yolo_special_buoy_enabled
            if is_patrol_yolo_special_buoy_enabled():
                from src.image.minimap_special_icon import get_last_world_marker_diag
                enhancer = _get_patrol_yolo_enhancer()
                y_polled = enhancer.poll(max_age_s=0.85)
                if y_polled is not None:
                    y_hits, _y_ts, _y_frame = y_polled
                    for y_xy, _y_sc in y_hits:
                        if all(math.hypot(y_xy[0] - c[0], y_xy[1] - c[1]) > 24.0 * scale for _, c in raw_sp):
                            raw_sp.append(('special', (float(y_xy[0]), float(y_xy[1]))))
                if not raw_sp:
                    diag = get_last_world_marker_diag()
                    enhancer.submit_if_due(
                        frame,
                        purple_cand_count=int(diag.get("purple_count", 0) or 0),
                        borderline_or_hit=bool(diag.get("borderline", False)),
                        min_confidence=0.80,
                        min_margin=0.40,
                    )
        except Exception:
            pass
        # 3D 浮标双模板互斥：防止奇波蛋浮标与特殊奇波浮标互相误认。
        icons = [(kind, c) for kind, c in (raw_egg + raw_sp) if world_buoy_matches_kind(frame, c, kind)]
        if icon_counts is not None:
            icon_counts.update({kind: sum(category == kind for category, _ in icons)
                                for kind in ('egg', 'special')})
        if raw_icons_out is not None:
            raw_icons_out.extend((kind, (float(c[0]), float(c[1]))) for kind, c in icons[:8])
        # 仅抑制同一浮标重叠冲突（22px 内），保留相邻共存的真实奇波蛋与特殊奇波浮标。
        icons = [(kind, center) for kind, center in icons if all(
            other_kind == kind or math.dist(center, other) > 22*scale
            for other_kind, other in icons)]
        # 总候选预算只限OCR工作，不因其他类别杂点挤掉唯一蛋；同类仍多目标保留歧义。
        if len(icons) > max_candidates:
            unique = [(kind, center) for kind, center in icons
                      if sum(category == kind for category, _ in icons) == 1]
            rest = [(kind, center) for kind, center in icons if (kind, center) not in unique]
            icons = (unique + rest)[:max_candidates]
            if not unique:
                return (), 'candidate_budget'
        candidates = []
        import cv2
        import numpy as np
        # 主裁区：84x42 (+11px) 紧裁去背景并 2x 放大，解决远距三位数丢首位（如 113m->13m）；
        # 若原色图漏读（例如 9m 等短数字在复杂背景上），自动补跑「白字反色黑底白边」高对比度增强 OCR。
        ocr_calls = 0
        max_ocr_calls = max(max_candidates * 2, 6)
        for kind, center in icons:
            if clock.perf_counter()-started > budget_seconds:
                return (), 'processing_budget'
            cx, cy = center
            roi_specs = [(42.0, 11.0, 84.0, 42.0)]
            if len(icons) <= 2:
                roi_specs.append((54.0, 8.0, 108.0, 56.0))
            labels = []
            for half_w, y_off, box_w, box_h in roi_specs:
                if ocr_calls >= max_ocr_calls or clock.perf_counter()-started > budget_seconds:
                    break
                x, y = max(0, int(round(cx - half_w * scale))), max(0, int(round(cy + y_off * scale)))
                w, h = min(width - x, round(box_w * scale)), min(height - y, round(box_h * scale))
                if w <= 0 or h <= 0:
                    continue
                roi_img = frame[y:y + h, x:x + w]
                if roi_img.size == 0:
                    continue
                up = 2.0
                uw, uh = max(1, int(round(w * up))), max(1, int(round(h * up)))
                up_img = cv2.resize(roi_img, (uw, uh), interpolation=cv2.INTER_CUBIC)
                # 依次尝试：1) 原图 2x 放大；2) 仅在前者无结果时，提取高白字反色为白底黑字+16px白边（专治 9m 等短距/花背景漏检）
                def _parse_ocr_boxes(raw_boxes, pad_px: float = 0.0):
                    parsed = []
                    for box in raw_boxes or ():
                        text = str(getattr(box, 'name', '')).strip()
                        match = _DISTANCE.fullmatch(text)
                        confidence = float(getattr(box, 'confidence', 0.))
                        values = tuple(float(getattr(box, key, 0.)) for key in ('x','y','width','height'))
                        if (match is None or not math.isfinite(confidence) or not .70 <= confidence <= 1
                                or not all(math.isfinite(v) for v in values)):
                            continue
                        dm = int(match[1])
                        if not 1 <= dm <= 250:
                            continue
                        rbx, rby, rbw, rbh = values
                        # 兼容真实局部 2x 坐标与单测 Mock 直接返回的原图绝对坐标
                        in_abs_roi = (pad_px == 0.0 and x <= rbx < rbx + rbw <= x + w and y <= rby < rby + rbh <= y + h)
                        in_local_up = (0 <= rbx < rbx + rbw <= uw + 2 * pad_px + 1.5 and 0 <= rby < rby + rbh <= uh + 2 * pad_px + 1.5)
                        if in_local_up and not in_abs_roi:
                            bx = x + (rbx - pad_px) / up
                            by = y + (rby - pad_px) / up
                            bw, bh = rbw / up, rbh / up
                        else:
                            bx, by, bw, bh = rbx, rby, rbw, rbh
                        if (not 6*scale <= bh <= 42*scale or not 0 < bw <= 112*scale
                                or not y - 2*scale <= by < by+bh <= y + h + 2*scale
                                or not x - 2*scale <= bx < bx+bw <= x + w + 2*scale
                                or abs(bx+bw/2-cx) > 46*scale):
                            continue
                        crop_bgr = None
                        try:
                            cy_mid = cy + 22.0 * scale
                            rx0 = max(0, int(round(cx - 80.0 * scale)))
                            ry0 = max(0, int(round(cy_mid - 60.0 * scale)))
                            rx1 = min(width, int(round(cx + 80.0 * scale)))
                            ry1 = min(height, int(round(cy_mid + 60.0 * scale)))
                            raw_c = frame[ry0:ry1, rx0:rx1, :3]
                            if raw_c.size > 0:
                                crop_bgr = cv2.resize(raw_c, (160, 120), interpolation=cv2.INTER_AREA) if raw_c.shape[:2] != (120, 160) else raw_c.copy()
                        except Exception:
                            crop_bgr = None
                        parsed.append(WorldRangeReading(kind, center, (bx, by, bw, bh), text, dm, confidence, crop_bgr=crop_bgr))
                    return parsed

                ocr_calls += 1
                pass_labels = _parse_ocr_boxes(ocr(frame=up_img, box=None, threshold=.70, log=False), pad_px=0.0)
                if not pass_labels and ocr_calls < max_ocr_calls and clock.perf_counter()-started <= budget_seconds:
                    hsv_u = cv2.cvtColor(up_img, cv2.COLOR_BGR2HSV)
                    wmask = ((hsv_u[:, :, 2] >= 195) & (hsv_u[:, :, 1] <= 75)).astype(np.uint8) * 255
                    if int(np.count_nonzero(wmask)) >= 18:
                        pad = 16
                        bw_img = cv2.cvtColor(255 - wmask, cv2.COLOR_GRAY2BGR)
                        bw_pad = cv2.copyMakeBorder(bw_img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                        ocr_calls += 1
                        pass_labels = _parse_ocr_boxes(ocr(frame=bw_pad, box=None, threshold=.70, log=False), pad_px=float(pad))
                if len(pass_labels) == 1:
                    labels = pass_labels
                    break
                if len(pass_labels) > 1:
                    # 明确歧义，不继续放宽裁区
                    labels = pass_labels
                    break
            if len(labels) == 1:
                candidates.append(labels[0])
        # 一个文字框不得被多个图标借用。
        unique = tuple(row for row in candidates if sum(
            math.dist((row.text_box[0],row.text_box[1]), (other.text_box[0],other.text_box[1])) <= 4*scale
            for other in candidates) == 1)
        if clock.perf_counter()-started > budget_seconds:
            return (), 'processing_budget'
        return unique, 'ok' if unique else 'not_found_or_ambiguous'
    except Exception as exc:
        return (), 'enhancement_error:' + type(exc).__name__


def unique_range_evidence(result, *, label, frame_id, captured_at, context, same_category_count):
    """先只采用同帧同类唯一对唯一；多浮标不猜配对，不影响无OCR方位关联。"""
    if (result is None or result.status != 'ok' or result.frame_id != frame_id
            or result.captured_at != captured_at or result.context != tuple(context)
            or type(same_category_count) is not int or same_category_count != 1):
        return None
    counts = getattr(result, 'icon_counts', None)
    if (not isinstance(counts, dict) or type(counts.get(label)) is not int
            or counts[label] != 1):
        return None
    rows = [row for row in result.readings if row.category == label]
    if len(rows) != 1:
        return None
    row = rows[0]
    return dict(schema=1, version='same-frame-3d-upper-bound-v1', frame_id=frame_id,
        captured_at=captured_at, context=list(context), source='same_frame_3d_range',
        association='unique_category', category=label,
        horizontal_upper_bound_m=float(row.distance_m+max(3.,row.distance_m*.05)),
        proof=dict(icon_center=list(row.icon_center), text_box=list(row.text_box), text=row.text,
                   distance_m=row.distance_m, confidence=row.confidence, distance_semantics='3d_straight_line',
                   pairing='same_frame_single_category', tolerance='max(3m,5%)'))


class WorldRangeProbe:
    """一在途、无等待队列；用已有帧，只读局部OCR，不触发截图或输入。"""
    INTERVAL = 0.5
    RECALL_INTERVAL = 0.30
    MAX_AGE = .75

    def __init__(self, ocr, *, clock=time, recall_priority=None):
        from src.autopilot.pipeline import LatestWorker
        from src.perception.recall_policy import resolve_recall_priority
        self.ocr, self.clock = ocr, clock
        self.recall_priority = resolve_recall_priority(recall_priority)
        self.interval = self.RECALL_INTERVAL if self.recall_priority else self.INTERVAL
        self.worker = LatestWorker('optional-world-range')
        self.next_at = -math.inf
        self.closed = False
        self.stats = dict(submitted=0, skipped_busy=0, failed=0)
        self._generation = 0

    def submit(self, frame, source):
        now = self.clock.perf_counter()
        if self.closed or now < self.next_at:
            return False
        if not self.worker.idle:
            self.stats['skipped_busy'] += 1
            return False
        stamp, identity = source.get('captured_at'), source.get('frame_id')
        if (not identity or type(stamp) not in (int, float) or not math.isfinite(stamp)
                or not 0 <= now-stamp <= self.MAX_AGE):
            return False
        context = tuple(str(source.get(key,'')) for key in ('run_id','route_id','map_id'))
        epoch = source.get('icon_epoch')
        self.next_at = now+self.interval
        if self.worker.submit(self._run, frame, identity, stamp, context, epoch, self._generation):
            self.stats['submitted'] += 1
            return True
        return False

    def _run(self, frame, identity, stamp, context, epoch, generation):
        if self.closed or generation != self._generation or self.clock.perf_counter()-stamp > self.MAX_AGE:
            return None
        initialize = getattr(self.ocr, 'initialize', None)
        if callable(initialize) and not initialize():
            return WorldRangeResult(identity, stamp, context, epoch, (), 'ocr_unavailable')
        if self.clock.perf_counter()-stamp > self.MAX_AGE:
            return None  # 初次模型载入不把旧帧结果伪装成新鲜证据。
        icon_counts = {}
        raw_icons = []
        readings, status = read_world_ranges(frame, self.ocr, clock=self.clock,
                                             icon_counts=icon_counts, raw_icons_out=raw_icons)
        if self.closed or generation != self._generation:
            return None
        return WorldRangeResult(identity, stamp, context, epoch, readings, status,
                                icon_counts=icon_counts, raw_icons=tuple(raw_icons))

    def take(self):
        try:
            result = self.worker.take()
            if result is not None and not result.status.startswith('ok'):
                self.stats['failed'] += 1
            return result
        except Exception:
            self.stats['failed'] += 1
            return None

    def reset(self):
        self._generation += 1
        self.next_at = -math.inf
        self.take()

    def close(self, timeout=3.0):
        self.closed = True
        self._generation += 1
        return self.worker.stop(timeout)
