"""Input-free arrival evidence and conservative, run-local motion learning.

Speed gain cannot establish camera direction. Valid recorded TP landings may seed
navigation after an actual teleport, but are not fresh visual measurements.
Pulse startup is provisional; unknown release coasting remains model error.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from src.image.arrow_heading import match_arrow_sprite
from src.image.bigmap_marker import SOUTH_MASK, SOUTH_REFERENCE, DEFAULT_SCALES, find_bigmap_marker
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError, continuous_effective_seconds


def fast_bigmap(frame):
    """大地图快速判据：两个稳定的 1080p 羊皮纸采样点，RGB +/-15。

    只保留 (1860,625) 与 (1850,723)。原第三点 (1841,814) 已移除（2026-10）：
    该位置在游戏里会随版本/交互状态被右侧栏的其他按钮（实测是一个 65x70 的
    金色高亮图标，面积 2291px）覆盖，命中率从 100% 掉到 1.75%，导致
    "已在大地图" 被持续误判为 world，201 航线开局定位 8.9s 即整轮中止。

    本函数只是**加速判据**，权威判据是左上角 OCR（见 ``src.tasks.screen_state``）。
    两个采样点在实机 400 帧与 25 个历史大图帧上均 100% 命中羊皮纸色，
    从未被遮挡；世界帧则恒不命中。支持 1080p / 1440p / 4K 等 16:9 分辨率按比例采样。
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return False
    h, w = frame.shape[:2]
    if w < 640 or h < 360:
        return False
    return all(
        np.all(np.abs(
            frame[min(h - 1, int(round(y * h / 1080.0))),
                  min(w - 1, int(round(x * w / 1920.0)))].astype(np.int16)
            - np.array(rgb[::-1])
        ) <= 15)
        for x, y, rgb in ((1860, 625, (239, 227, 198)),
                          (1850, 723, (242, 228, 195)))
    )


def arrival_heading(frame, center):
    """Bounded same-frame crop at verified marker center; known N/S references.

    Cross-template disagreement rejects direction. Neither map center nor the
    brightest pixel can establish heading. No input or additional screenshot.
    """
    if center is None:
        return None, {"reason": "missing verified arrow center", "accepted": False}
    x, y = map(lambda v: int(round(v)), center)
    radius = 48
    if x < radius or y < radius or x+radius >= frame.shape[1] or y+radius >= frame.shape[0]:
        return None, {"reason": "clipped arrow crop", "accepted": False}
    crop = frame[y-radius:y+radius+1, x-radius:x+radius+1]
    candidates = [match_arrow_sprite(crop, scales=DEFAULT_SCALES, center_tolerance=2)]
    south = cv2.imread(str(SOUTH_REFERENCE), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(SOUTH_MASK), cv2.IMREAD_GRAYSCALE)
    if south is not None and mask is not None and south.shape[:2] == mask.shape:
        candidates.append(match_arrow_sprite(crop, scales=DEFAULT_SCALES,
            center_tolerance=2, template_rgba=np.dstack((south, mask)), source_heading=270))
    accepted = [c for c in candidates if c.heading is not None]
    quality = {"candidates": [asdict(c) for c in candidates], "pixel": list(center),
               "source": "same_arrival_snapshot_actual_arrow", "accepted": False}
    # The saved real SOUTH sprite has background-dependent RGB contrast. Keep
    # the existing shape/chroma direction gates, within this bounded SAME crop,
    # rather than lowering correlation thresholds or acquiring another frame.
    shape = find_bigmap_marker(crop, scales=DEFAULT_SCALES,
                              _position_gate=(radius, radius, 2.0))
    quality['shape_candidate'] = asdict(shape)
    shape_best = shape.candidates[0] if shape.accepted and shape.heading_accepted else None
    if shape_best is not None and math.dist(shape_best.center, (radius,radius)) > 2:
        shape_best = None
    headings = [c.heading for c in accepted]
    if shape_best is not None:
        headings.append(shape_best.heading)
    if not headings or any(abs((h-headings[0]+180)%360-180) > 20 for h in headings):
        quality["reason"] = "unresolved or conflicting known arrow templates"
        return None, quality
    if accepted:
        best = max(accepted, key=lambda c: c.score)
        heading, score, margin = best.heading, best.score, best.runner_up_margin
    else:
        heading, score, margin = shape_best.heading, shape_best.score, shape_best.direction_margin
    quality.update(accepted=True, score=score, runner_up_margin=margin)
    return heading, quality


def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=path.name, suffix='.tmp', delete=False) as f:
            name = f.name
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


class TPObservationStore:
    def __init__(self, path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {
            'schema_version': 1, 'maps': {}}
        if (not isinstance(self.data, dict) or self.data.get('schema_version') != 1
                or not isinstance(self.data.get('maps'), dict)):
            raise ValueError('不支持的 TP 观测数据结构')

    def lookup(self, map_id, tp, *, camera_id, max_landing_distance):
        """Return the latest usable measured landing, never a cached inference."""
        def finite(value):
            return (not isinstance(value, bool) and isinstance(value, (int, float))
                    and math.isfinite(value))

        try:
            xy = [float(tp['x']), float(tp['y'])]
            identity = ','.join(format(v, '.9g') for v in xy)
            invalid = self.data.get('baseline_invalidations', {}).get(map_id, {}).get(identity)
            from src.map.tp_baseline import VERSION, sample
            baseline = sample(map_id, identity, camera_id=camera_id)
            if baseline is not None and invalid != VERSION:
                item = dict(tp_id=identity, tp_xy=xy, samples=[baseline])
            else:
                item = self.data['maps'].get(map_id, {}).get('teleporters', {}).get(identity)
            if (not isinstance(item, dict) or item.get('tp_id') != identity
                    or item.get('tp_xy') != xy or not finite(max_landing_distance)
                    or max_landing_distance <= 0):
                return None
            samples = item.get('samples', [])
            if not isinstance(samples, list):
                return None
            valid = []
            for sample in samples:
                if not isinstance(sample, dict):
                    continue
                context = sample.get('context')
                quality = sample.get('heading_quality')
                point = sample.get('actual_player_xy')
                heading = sample.get('heading_deg')
                timestamp = sample.get('timestamp')
                if (not isinstance(context, dict) or not isinstance(quality, dict)
                        or context.get('actual_teleport') is not True
                        or context.get('camera_id') != camera_id
                        # 朝向只需要"当时量到过"，不要求 quality.accepted。
                        # 2026-10 实机：一次方向识别失败（accepted=False）会
                        # 让这条 TP 永远无法复用，于是每次都重新开图求朝向，
                        # 一旦再次失败整轮报废。朝向是否可用由 heading 值本身
                        # 决定；quality 只作为诊断信息保留。
                        or not isinstance(point, (list, tuple)) or len(point) != 2
                        or not all(finite(v) for v in point)
                        or not finite(heading) or not 0 <= heading < 360
                        or not finite(timestamp) or timestamp <= 0):
                    continue
                uncertainty = context.get('uncertainty_world')
                if (not finite(uncertainty) or uncertainty < 0
                        or math.dist(point, xy) + uncertainty > max_landing_distance):
                    continue
                valid.append(sample)
            return max(valid, key=lambda s: s['timestamp']) if valid else None
        except (TypeError, ValueError, KeyError, AttributeError):
            return None

    def invalidate(self, map_id, tp):
        """作废一个 TP 的全部历史样本（交叉验证判定缓存失效时调用）。

        2026-10-27 实机 206：低辨识度地图配准偏移写进缓存，此后每次 TP
        都复用坏坐标。lookup 只认实测样本，作废后下次自然走现场重测。
        """
        xy = [float(tp['x']), float(tp['y'])] if isinstance(tp, dict) else list(map(float, tp))
        if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
            raise ValueError('TP坐标无效')
        identity = ','.join(format(v, '.9g') for v in xy)
        from src.map.tp_baseline import VERSION
        self.data.setdefault('baseline_invalidations', {}).setdefault(map_id, {})[identity] = VERSION
        item = self.data.get('maps', {}).get(map_id, {}).get('teleporters', {}).get(identity)
        if isinstance(item, dict):
            item['samples'] = []
            item['session_count'] = 0
            item['consistent'] = False
            item['verification_required'] = True
        _atomic_json(self.path, self.data)

    def record(self, map_id, tp, *, session_id, timestamp, actual_player_xy,
               heading_deg, heading_quality, context):
        xy = [float(tp['x']), float(tp['y'])]
        # Stable coordinate identity, independent of display name/list ordering.
        identity = ','.join(format(v, '.9g') for v in xy)
        map_data = self.data['maps'].setdefault(map_id, {'map_id': map_id, 'teleporters': {}})
        item = map_data['teleporters'].setdefault(identity, {'tp_id': identity, 'tp_xy': xy, 'samples': []})
        sample = dict(session_id=session_id, timestamp=timestamp, actual_player_xy=list(actual_player_xy),
                      heading_deg=heading_deg, heading_quality=heading_quality, context=context)
        item['samples'] = [s for s in item['samples'] if s['session_id'] != session_id][-31:] + [sample]
        samples = item['samples']
        item['session_count'] = len({s['session_id'] for s in samples})
        distance = max(math.dist(a['actual_player_xy'], b['actual_player_xy']) for a in samples for b in samples)
        headings = [s['heading_deg'] for s in samples if s['heading_deg'] is not None
                    and s['heading_quality'].get('accepted')]
        spread = max((abs((a-b+180)%360-180) for a in headings for b in headings), default=None)
        item['dispersion'] = {'position_max_distance': distance, 'heading_max_deviation_deg': spread}
        item['consistent'] = (len(headings) == len(samples) and len(samples) >= 3 and distance <= 5
                              and spread is not None and spread <= 10)
        item['verification_required'] = not (heading_deg is not None
            and heading_quality.get('accepted') is True and context.get('actual_teleport') is True)
        item['reuse_policy'] = 'validate map, TP, camera and landing; cache is not fresh evidence'
        _atomic_json(self.path, self.data)
        return item


class MotionLearning:
    """Independent verified endpoints against summed nominal pulse vectors.

    At least three disjoint, same-context segments are needed for a bounded
    median speed gain. Cross-track error rejects wrong-direction evidence. The
    persisted history is diagnostic only: each new run starts with gain=1.
    """
    def __init__(self, *, speed, context, session_id):
        self.speed, self.context, self.session_id = speed, context, session_id
        self.gain = 1.0
        self.evidence = []
        self._used_frames = set()
        self._last_end = None
        self.reset()

    def reset(self):
        self.vector = Point(0, 0)
        self.held_seconds = 0.
        self.pulses = []
        self.valid = True

    @staticmethod
    def effective_seconds(held, transition):
        # Linear acceleration ramp, not a claim of a measured velocity curve.
        return held*held/(2*transition) if held < transition else held-transition/2

    def pulse(self, key, axis, held, transition, *, completed=True):
        if (not completed or axis is None or not all(math.isfinite(v) for v in
                (held, transition, axis.x, axis.y)) or held <= 0 or transition <= 0
                or abs(math.hypot(axis.x, axis.y)-1) > .001):
            self.valid = False
            return Point(0, 0)
        seconds = self.effective_seconds(held, transition)
        delta = Point(axis.x*self.speed*seconds, axis.y*self.speed*seconds)
        self.vector = Point(self.vector.x+delta.x, self.vector.y+delta.y)
        self.held_seconds += held
        self.pulses.append({'key': key, 'axis': [axis.x, axis.y], 'held_seconds': held,
                            'transition_seconds': transition, 'effective_seconds': seconds})
        return Point(delta.x*self.gain, delta.y*self.gain)

    def continuous(self, key, axis, elapsed_before, elapsed_after, transition, *, completed=True):
        """Record a consumed physical interval without inventing a key release.

        ``completed`` means the interval is known, not that its key was released.
        Drain FlightController once per window and after stopping; cumulative
        epoch ages include capture/recognition time between correction windows.
        Pulse calibration remains on ``pulse`` with its independent startup.
        """
        try:
            seconds = continuous_effective_seconds(elapsed_before, elapsed_after, transition)
        except (NavigationError, TypeError, ValueError):
            self.valid = False
            return Point(0, 0)
        if (not completed or key not in ('W', 'A', 'S', 'D', 'WA', 'WD', 'SA', 'SD')
                or axis is None or not all(math.isfinite(v) for v in (axis.x, axis.y))
                or abs(math.hypot(axis.x, axis.y) - 1) > .001):
            self.valid = False
            return Point(0, 0)
        held = elapsed_after - elapsed_before
        if held == 0:
            return Point(0, 0)
        delta = Point(axis.x * self.speed * seconds, axis.y * self.speed * seconds)
        self.vector = Point(self.vector.x + delta.x, self.vector.y + delta.y)
        self.held_seconds += held
        self.pulses.append({'key': key, 'axis': [axis.x, axis.y], 'held_seconds': held,
                            'transition_seconds': transition, 'effective_seconds': seconds,
                            'continuous': True, 'elapsed_before': elapsed_before,
                            'elapsed_after': elapsed_after})
        return Point(delta.x * self.gain, delta.y * self.gain)

    def observe(self, before, after, predicted, *, heading_known, interrupted=False, uncertainty=0):
        residual = Point(after.position.x-predicted.x, after.position.y-predicted.y)
        actual = Point(after.position.x-before.position.x, after.position.y-before.position.y)
        length = math.hypot(self.vector.x, self.vector.y)
        elapsed = after.captured_at-before.captured_at
        reason = None
        if (not self.valid or interrupted or not heading_known or not before.verified or not after.verified
                or before.context != after.context or before.context != self.context
                or before.frame_id == after.frame_id or after.frame_id in self._used_frames
                or (self._last_end is not None and before.captured_at < self._last_end)
                or not self.held_seconds <= elapsed <= 180 or self.held_seconds <= 0):
            reason = '样本被中断、过旧、重叠、朝向未知或上下文已变'
        elif not math.isfinite(uncertainty) or uncertainty < 0:
            reason = '定位误差无效'
        elif length < max(10, 3*uncertainty):
            reason = '独立位移不足'
        ratio = (actual.x*self.vector.x+actual.y*self.vector.y)/(length*length) if length else None
        cross = abs(actual.x*self.vector.y-actual.y*self.vector.x)/length if length else 0
        if reason is None and (not .5 <= ratio <= 1.5 or cross > max(uncertainty, length*.15)):
            reason = '方向不一致或速度异常；不用速度拟合镜头'
        item = {'session_id': self.session_id, 'predicted_xy': [predicted.x, predicted.y],
                'measured_xy': [after.position.x, after.position.y],
                'start_xy': [before.position.x, before.position.y],
                'start_frame_id': before.frame_id, 'end_frame_id': after.frame_id,
                'residual_xy': [residual.x, residual.y], 'distance_error': math.hypot(residual.x, residual.y),
                'elapsed_seconds': elapsed, 'held_seconds': self.held_seconds,
                'nominal_displacement_xy': [self.vector.x, self.vector.y],
                'pulses': list(self.pulses), 'context': asdict(self.context),
                'gain_used': self.gain, 'candidate_gain': ratio, 'accepted': reason is None, 'rejection': reason,
                'model': 'normalized axes; startup linear ramp .9s / reversal .95s; release coast unknown'}
        self.evidence.append(item)
        self._used_frames.add(after.frame_id)
        self._last_end = after.captured_at
        good = [e['candidate_gain'] for e in self.evidence if e['accepted']]
        if len(good) >= 3:
            median = statistics.median(good)
            consistent = [r for r in good if abs(r-median) <= .1*median]
            if len(consistent) >= 3:
                self.gain = min(1.2, max(.8, statistics.median(consistent)))
        item['calibrated_gain'] = self.gain
        self.reset()
        return item

    def save(self, path):
        _atomic_json(path, {'schema_version': 1, 'session_id': self.session_id,
                          'gain': self.gain, 'evidence': self.evidence,
                          'reuse_policy': 'diagnostic only; new runs require independent fresh evidence'})
