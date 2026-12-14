"""OpenVINO 小地图图标 v2 检测器（roi128_resnet34_v1）。

与 ``special_icon_cnn.SpecialIconCnnDetector`` 的对外接口对齐：
``detect(frame, *, world_visible=False)`` 返回 ``SpecialCnnObservation`` 列表，
并维护 ``rejected`` / ``last_diagnostics``。

流程：
1. 复用现有颜色/眩光提案（propose_special_centers）与中性眩光判定；
2. 对提案按紫/金/白掩膜面积与圆度做证据排序，只取 Top-8（默认）；
3. 对每个保留候选以候选中心按尺度 (128, 96, 80) 裁正方形 ROI，越界
   BORDER_REPLICATE，再 resize 到 128x128（较小尺度可容忍中心偏移）；
4. 若整帧没有明确 special 且 Top-2 候选的 p_special 接近阈值，围绕这些
   候选中心做 ±6px 八方向微移，再用同尺度集合复核一次（压提案中心偏移）；
5. 用训练时同源的 roi_channels.to_channels / roi_features.describe_roi 生成
   10 通道与 16 维描述子，把候选×尺度拼成一次 OpenVINO batch 推理；
6. objectness >= .5 且 argmax == special_kibo 的任一尺度产出 observation；
   所有基础尺度都 objectness >= .5 且 argmax 为 egg/other_icon（p >= .5）
   作为反证写入 ``rejected``；objectness/p_special 都在 .35 以上的 proposal
   只记入 ``diagnostics['suspected']``，不产出 observation（压误报优先）。

默认尺度 (128, 96, 80) 来自运行时验证：三尺度 + Top-2 ±6px 复核在 22 张
验证小地图上取得 19/19 召回、0/3 误报；验证集单独 (128) 为 17/19、
(96) 为 18/19、(96,80) 为 19/19，因此保留三尺度以覆盖提案中心偏移。

每帧 10 通道逐 crop 计算（与训练完全同源），实测约 1.0-1.2ms/crop；
Top-8×3=24 个基础 crop 通常低于 100ms，Top-2 复核另加最多 48 crop，
仅在接近阈值且整帧无明确 special 时触发；超过 200ms 自动启用 0.5s 推理节流。

OpenVINO 编译精度：``precision='f32'``（默认）必须显式
``INFERENCE_PRECISION_HINT='f32'``：本机 CPU 默认 bf16/f16 时 max abs error
约 5e-2，f32 约 3e-6。INT8 量化 IR 使用 ``precision='int8'``，此时不再设置
f32 hint（对 INT8 模型无意义，部分插件会报错），只保留
``PERFORMANCE_HINT='LATENCY'``。模型只在构造时加载一次。
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from src.perception.recall_policy import resolve_recall_priority
from src.perception.roi_channels import (
    ROI_SIZE, gold_mask, purple_mask, to_channels, white_mask,
)
from src.perception.roi_features import describe_roi
from src.perception.special_icon_cnn import (
    MAX_CANDIDATES, NMS_RADIUS_PX, SpecialCnnObservation, ambiguous_glare_evidence,
    minimap_icon_edge_clamped, minimap_icon_geometry, minimap_icon_rejection,
    propose_special_centers,
)

VERSION = "minimap-icon-v2"
CLASSES = ("egg", "special_kibo", "other_icon", "background")
EGG_INDEX = 0
SPECIAL_INDEX = 1
# 三尺度兜住提案中心偏移：验证集 (128) 17/19、(96) 18/19、(96,80) 19/19；
# 运行时提案可能偏移，128 可覆盖偏心裁切，最终 (128,96,80) 作为默认。
SCALES = (128, 96, 80)
TOP_CANDIDATES = 8
REFINE_CANDIDATES = 2
REFINE_TRIGGER_SPECIAL = .20
RECALL_TOP_CANDIDATES = 16
RECALL_REFINE_CANDIDATES = 4
RECALL_REFINE_TRIGGER_SPECIAL = .15
# 提案中心可能偏移；只对最可能的 Top 候选做 ±6px 微移复核。
REFINEMENT_OFFSETS_PX = ((-6, -6), (-6, 0), (-6, 6), (0, -6),
                         (0, 6), (6, -6), (6, 0), (6, 6))

OBJECTNESS_THRESHOLD = .5
NEGATIVE_PROBABILITY_THRESHOLD = .5
SUSPECT_OBJECTNESS_THRESHOLD = .35
SUSPECT_SPECIAL_THRESHOLD = .35
RECALL_SUSPECT_OBJECTNESS_THRESHOLD = .25
RECALL_SUSPECT_SPECIAL_THRESHOLD = .25
RECALL_EGG_PROBABILITY_THRESHOLD = .55
SLOW_FRAME_SECONDS = .2
DEFAULT_MIN_INTERVAL_SECONDS = .5
RECALL_SLOW_FRAME_SECONDS = .60
RECALL_MIN_INTERVAL_SECONDS = .25
THROTTLE_SLOW_STREAK = 3
THROTTLE_RECOVERY_STREAK = 3

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple, tuple] = {}


def _cpu_compile_options(device: str, precision: str) -> dict[str, object]:
    options: dict[str, object] = {"PERFORMANCE_HINT": "LATENCY"}
    if "CPU" in str(device).upper():
        options["INFERENCE_NUM_THREADS"] = min(4, max(1, (os.cpu_count() or 4) // 2))
        options["NUM_STREAMS"] = "1"
    if precision == "f32":
        # 显式 f32：默认 bf16/f16 会让输出偏差达到约 5e-2。
        options["INFERENCE_PRECISION_HINT"] = "f32"
    return options


def _load_shared_compiled_model(xml_path: Path, bin_path: Path, device: str, precision: str):
    xml_stat = xml_path.stat()
    bin_stat = bin_path.stat()
    cache_key = (
        str(xml_path.resolve()),
        xml_stat.st_mtime_ns,
        xml_stat.st_size,
        bin_stat.st_mtime_ns,
        bin_stat.st_size,
        str(device),
        precision,
    )
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
    model_sha256 = hashlib.sha256(xml_path.read_bytes() + bin_path.read_bytes()).hexdigest()
    try:
        import openvino as ov
    except Exception as exc:  # noqa: BLE001 - actionable message below
        raise RuntimeError("v2 模型需要 OpenVINO 运行时，当前环境无法导入 openvino") from exc
    try:
        core = ov.Core()
        model = core.read_model(str(xml_path))
        roi_name, desc_name = _read_model_inputs(model)
        compiled = core.compile_model(model, str(device), _cpu_compile_options(device, precision))
    except Exception as exc:  # noqa: BLE001 - keep path and cause in the error
        raise RuntimeError(
            f"v2 模型加载失败：{xml_path}（{type(exc).__name__}: {exc}）") from exc
    output_names = {output.get_any_name() for output in compiled.outputs}
    if not {"objectness_logit", "class_logits", "offset"} <= output_names:
        raise RuntimeError(f"v2 模型输出不完整：{sorted(output_names)}")
    entry = (compiled, (roi_name, desc_name), model_sha256, threading.Lock())
    with _MODEL_CACHE_LOCK:
        # Keep only the active model variant in RAM so switching FP32/INT8 releases the previous one.
        _MODEL_CACHE.clear()
        _MODEL_CACHE[cache_key] = entry
    return entry


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-values))


def _square_window(frame: np.ndarray, center: tuple[float, float],
                   size: int) -> np.ndarray | None:
    """以 center 裁 size×size 正方形；越界 BORDER_REPLICATE，不缩放。"""
    height, width = frame.shape[:2]
    half = size / 2.0
    x0 = int(round(float(center[0]) - half))
    y0 = int(round(float(center[1]) - half))
    x1, y1 = x0 + size, y0 + size
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - width), max(0, y1 - height)
    crop = frame[max(0, y0):min(height, y1), max(0, x0):min(width, x1), :3]
    if crop.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return crop


def _square_roi(frame: np.ndarray, center: tuple[float, float], size: int) -> np.ndarray | None:
    """以 center 裁 size×size 正方形；越界 BORDER_REPLICATE，再缩放到 128。"""
    crop = _square_window(frame, center, size)
    if crop is None:
        return None
    if crop.shape[0] != ROI_SIZE or crop.shape[1] != ROI_SIZE:
        crop = cv2.resize(crop, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_LINEAR)
    return crop


def _circularity(mask: np.ndarray) -> float:
    mask_u8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if area <= 0.0 or perimeter <= 0.0:
        return 0.0
    return min(1.0, max(0.0, 4.0 * math.pi * area / (perimeter * perimeter)))


def _proposal_evidence(frame: np.ndarray, center: tuple[float, float],
                       scale: float) -> float:
    """紫/金/白掩膜在候选核心与局部的面积，加上并集圆度；只用于排序。"""
    reach = max(10, int(round(22 * scale)))
    window = _square_window(frame, center, 2 * reach)
    if window is None:
        return 0.0
    hsv = cv2.cvtColor(window, cv2.COLOR_BGR2HSV)
    purple = purple_mask(window)
    white = white_mask(hsv)
    gold = gold_mask(hsv)
    core = max(3, int(round(7 * scale)))
    lo, hi = reach - core, reach + core
    union = purple | white | gold
    return float(2.0 * purple[lo:hi, lo:hi].mean()
                 + 0.8 * white[lo:hi, lo:hi].mean()
                 + 0.8 * gold[lo:hi, lo:hi].mean()
                 + 0.5 * purple.mean() + 0.2 * white.mean() + 0.2 * gold.mean()
                 + 0.5 * _circularity(union))


def _rank_proposals(frame: np.ndarray, proposals, limit: int):
    """按证据分排序并截断；返回 (kept, ranking_rows)。"""
    scale = frame.shape[0] / 1080.
    scored = [(_proposal_evidence(frame, proposal["center"], scale), order, proposal)
              for order, proposal in enumerate(proposals)]
    scored.sort(key=lambda item: (-item[0], item[1]))
    kept = [proposal for _, _, proposal in scored[:limit]]
    ranking = [dict(center=[float(proposal["center"][0]), float(proposal["center"][1])],
                    source=proposal["source"], score=round(score, 6))
               for score, _, proposal in scored]
    return kept, ranking


def _read_model_inputs(model) -> tuple[str, str]:
    names = {input_node.get_any_name(): input_node for input_node in model.inputs}
    if not {"roi10", "descriptor16"} <= set(names):
        raise ValueError(f"模型输入必须包含 roi10/descriptor16，实际为 {sorted(names)}")
    roi_shape = list(names["roi10"].get_partial_shape())
    desc_shape = list(names["descriptor16"].get_partial_shape())
    if len(roi_shape) != 4 or list(roi_shape[1:]) != [10, ROI_SIZE, ROI_SIZE]:
        raise ValueError(f"roi10 输入形状必须是 (N,10,{ROI_SIZE},{ROI_SIZE})，实际 {roi_shape}")
    if len(desc_shape) != 2 or list(desc_shape[1:]) != [16]:
        raise ValueError(f"descriptor16 输入形状必须是 (N,16)，实际 {desc_shape}")
    return "roi10", "descriptor16"


class MinimapIconV2Detector:
    """v2 模型只加载一次；每帧最多 24 位置 × 3 尺度，一次批量推理。"""

    VERSION = VERSION
    CLASSES = CLASSES

    def __init__(self, model_path, *, device="CPU", scales=SCALES,
                 max_candidates=None,
                 objectness_threshold=OBJECTNESS_THRESHOLD,
                 negative_probability_threshold=NEGATIVE_PROBABILITY_THRESHOLD,
                 suspect_objectness_threshold=None,
                 suspect_special_threshold=None,
                 min_interval_seconds=None,
                 slow_frame_seconds=None,
                 precision="f32",
                 recall_priority=None):
        self.recall_priority = resolve_recall_priority(recall_priority)
        if max_candidates is None:
            max_candidates = RECALL_TOP_CANDIDATES if self.recall_priority else TOP_CANDIDATES
        if suspect_objectness_threshold is None:
            suspect_objectness_threshold = (
                RECALL_SUSPECT_OBJECTNESS_THRESHOLD if self.recall_priority
                else SUSPECT_OBJECTNESS_THRESHOLD
            )
        if suspect_special_threshold is None:
            suspect_special_threshold = (
                RECALL_SUSPECT_SPECIAL_THRESHOLD if self.recall_priority
                else SUSPECT_SPECIAL_THRESHOLD
            )
        if min_interval_seconds is None:
            min_interval_seconds = (
                RECALL_MIN_INTERVAL_SECONDS if self.recall_priority
                else DEFAULT_MIN_INTERVAL_SECONDS
            )
        if slow_frame_seconds is None:
            slow_frame_seconds = (
                RECALL_SLOW_FRAME_SECONDS if self.recall_priority
                else SLOW_FRAME_SECONDS
            )
        xml_path = Path(model_path)
        bin_path = xml_path.with_suffix(".bin")
        if not xml_path.is_file():
            raise FileNotFoundError(f"v2 模型 XML 不存在：{xml_path}")
        if not bin_path.is_file():
            raise FileNotFoundError(f"v2 模型 BIN 不存在：{bin_path}")
        if xml_path.stat().st_size <= 0 or bin_path.stat().st_size <= 0:
            raise ValueError(f"v2 模型文件为空：{xml_path}")
        if not (0 < objectness_threshold <= 1 and 0 <= suspect_objectness_threshold <= 1
                and 0 <= suspect_special_threshold <= 1 and 0 <= negative_probability_threshold <= 1):
            raise ValueError("v2 模型门限无效")
        self.precision = str(precision).strip().lower()
        if self.precision not in ("f32", "int8"):
            raise ValueError(f"v2 模型精度必须是 f32 或 int8，实际 {precision!r}")
        self.VERSION = VERSION if self.precision == "f32" else f"{VERSION}-int8"
        self.model_path = xml_path.resolve()
        self.bin_path = bin_path.resolve()
        self.device = str(device)
        self.scales = tuple(int(value) for value in scales)
        if not self.scales or any(value < 32 or value % 2 for value in self.scales):
            raise ValueError(f"v2 裁剪尺度无效：{self.scales}")
        self.max_candidates = int(max_candidates)
        if not 0 < self.max_candidates <= MAX_CANDIDATES:
            raise ValueError(f"v2 候选上限必须在 1..{MAX_CANDIDATES}，实际 {self.max_candidates}")
        self.objectness_threshold = float(objectness_threshold)
        self.negative_probability_threshold = float(negative_probability_threshold)
        self.suspect_objectness_threshold = float(suspect_objectness_threshold)
        self.suspect_special_threshold = float(suspect_special_threshold)
        self.refine_candidates = RECALL_REFINE_CANDIDATES if self.recall_priority else REFINE_CANDIDATES
        self.refine_trigger_special = (
            RECALL_REFINE_TRIGGER_SPECIAL if self.recall_priority else REFINE_TRIGGER_SPECIAL
        )
        self.egg_probability_threshold = RECALL_EGG_PROBABILITY_THRESHOLD
        self.min_interval_seconds = float(min_interval_seconds)
        self.slow_frame_seconds = float(slow_frame_seconds)
        compiled, input_names, model_sha256, infer_lock = _load_shared_compiled_model(
            xml_path, bin_path, self.device, self.precision)
        self.model_sha256 = model_sha256
        self._compiled = compiled
        self._infer_lock = infer_lock
        self._input_names = input_names
        self._output_names = ("objectness_logit", "class_logits", "offset")
        self.rejected = []
        self.detected_eggs = []
        self.last_diagnostics = {}
        self._last_inference_at = None
        self._throttle_active = False
        self._slow_streak = 0
        self._fast_streak = 0
        self._last_frame_seconds = 0.0

    @property
    def throttle_active(self):
        return self._throttle_active

    def _throttled(self) -> bool:
        if not self._throttle_active or self._last_inference_at is None:
            return False
        return (time.perf_counter() - self._last_inference_at
                < self.min_interval_seconds)

    def _infer(self, channels: np.ndarray, descriptors: np.ndarray):
        started = time.perf_counter()
        inputs = {
            self._input_names[0]: np.ascontiguousarray(channels, dtype=np.float32),
            self._input_names[1]: np.ascontiguousarray(descriptors, dtype=np.float32),
        }
        with self._infer_lock:
            result = self._compiled(inputs)
        elapsed = time.perf_counter() - started
        objectness = np.asarray(result[self._output_names[0]], dtype=np.float32).reshape(-1)
        class_logits = np.asarray(result[self._output_names[1]], dtype=np.float32)
        offset = np.asarray(result[self._output_names[2]], dtype=np.float32)
        if len(objectness) != len(channels) or class_logits.shape != (len(channels), 4) \
                or offset.shape != (len(channels), 2):
            raise ValueError(
                f"v2 模型批量输出形状不匹配：objectness={objectness.shape} "
                f"class={class_logits.shape} offset={offset.shape} batch={len(channels)}")
        probabilities = _softmax_rows(class_logits)
        objectness_prob = _sigmoid(objectness)
        if (not np.isfinite(probabilities).all() or not np.isfinite(objectness_prob).all()
                or not np.isfinite(offset).all()):
            raise ValueError("v2 模型输出包含非有限数值")
        return objectness_prob, probabilities, offset, elapsed

    def detect(self, frame, *, world_visible=False):
        self.rejected = []
        self.detected_eggs = []
        self.last_diagnostics = dict(version=self.VERSION, candidates=0, patches=0, accepted=0,
                                     negative=0, suspected=0, detected_eggs=0, throttled=False,
                                     recall_priority=self.recall_priority)
        self._last_frame_seconds = 0.0
        if not world_visible:
            return []
        if self._throttled():
            # 跟踪器仍按上一帧 witness 与图像流维持轨迹；本帧只是不重复推理。
            self.last_diagnostics.update(throttled=True,
                                         throttle_interval_seconds=self.min_interval_seconds)
            return []
        frame_started = time.perf_counter()
        proposals = propose_special_centers(frame)
        neutral = []
        clear_proposals = []
        for proposal in proposals:
            glare = proposal.get('glare_evidence') or ambiguous_glare_evidence(frame, proposal['center'])
            if glare is None:
                clear_proposals.append(proposal)
            elif all(math.dist(glare['center'], previous['center']) > 6*frame.shape[0]/1080.
                     for previous in neutral):
                neutral.append(dict(glare, proposal_center=list(proposal['center']),
                                    proposal_source=proposal['source'], class_witness=False))
        self.last_diagnostics.update(neutral_candidates=neutral, proposed=len(proposals))
        proposals = [proposal for proposal in clear_proposals if all(
            math.dist(proposal['center'], row['center']) > (NMS_RADIUS_PX+3)*frame.shape[0]/1080.
            for row in neutral)]
        if not proposals:
            return []
        scale = frame.shape[0]/1080.
        proposals, ranking = _rank_proposals(frame, proposals, self.max_candidates)
        preprocess_started = time.perf_counter()
        batch_channels, batch_descriptors, locations = [], [], []
        for index, proposal in enumerate(proposals):
            cx, cy = proposal["center"]
            for base in self.scales:
                side = max(32, int(round(base*scale)))
                roi = _square_roi(frame, (cx, cy), side)
                if roi is None:
                    continue
                channels = to_channels(roi)
                batch_channels.append(channels)
                batch_descriptors.append(describe_roi(roi, channels))
                locations.append((index, base, side))
        preprocess_seconds = time.perf_counter() - preprocess_started
        self.last_diagnostics.update(candidates=len(proposals), patches=len(locations),
                                     scales=list(self.scales), ranking=ranking,
                                     ranked_candidates=len(ranking),
                                     dropped_by_ranking=max(0, len(ranking)-len(proposals)),
                                     preprocess_ms=round(preprocess_seconds*1000., 2))
        if not locations:
            return []
        objectness, probabilities, offsets, inference_seconds = self._infer(
            np.stack(batch_channels), np.stack(batch_descriptors))
        grouped = [[] for _ in proposals]

        def append_row(index, base, side, obj, row, offset, refined):
            label = int(np.argmax(row))
            grouped[index].append(dict(scale=base, side=side, objectness=float(obj),
                                       label=CLASSES[label], label_index=label,
                                       probability=float(row[label]),
                                       special_probability=float(row[SPECIAL_INDEX]),
                                       margin=float(row[label] - np.partition(row, -2)[-2]),
                                       offset=[float(offset[0]), float(offset[1])],
                                       refined=refined))

        for (index, base, side), obj, row, offset in zip(locations, objectness,
                                                         probabilities, offsets):
            append_row(index, base, side, obj, row, offset, None)
        base_special = any(item["objectness"] >= self.objectness_threshold
                           and item["label"] == "special_kibo"
                           for group in grouped for item in group)
        refined_locations = []
        refinement_seconds = refinement_preprocess_seconds = 0.0
        if self.recall_priority or not base_special:
            candidates = [(index, proposals[index]) for index, group in enumerate(
                grouped[:self.refine_candidates])
                if group
                and not any(item["objectness"] >= self.objectness_threshold
                            and item["label"] == "special_kibo" for item in group)
                and max(item["special_probability"] for item in group)
                >= self.refine_trigger_special]
            if candidates:
                refine_started = time.perf_counter()
                refine_channels, refine_descriptors = [], []
                for index, proposal in candidates:
                    cx, cy = proposal["center"]
                    for dx, dy in REFINEMENT_OFFSETS_PX:
                        center = (cx + dx*scale, cy + dy*scale)
                        if minimap_icon_rejection(center, frame.shape) is not None:
                            continue
                        for base in self.scales:
                            side = max(32, int(round(base*scale)))
                            roi = _square_roi(frame, center, side)
                            if roi is None:
                                continue
                            channels = to_channels(roi)
                            refine_channels.append(channels)
                            refine_descriptors.append(describe_roi(roi, channels))
                            refined_locations.append((index, base, side, (dx, dy)))
                refinement_preprocess_seconds = time.perf_counter() - refine_started
                if refined_locations:
                    r_obj, r_probs, r_offsets, refinement_seconds = self._infer(
                        np.stack(refine_channels), np.stack(refine_descriptors))
                    for (index, base, side, shift), obj, row, offset in zip(
                            refined_locations, r_obj, r_probs, r_offsets):
                        append_row(index, base, side, obj, row, offset, shift)
        self.last_diagnostics.update(patches=len(locations) + len(refined_locations),
                                     refinement_used=bool(refined_locations),
                                     refinement_crops=len(refined_locations),
                                     refinement_inference_ms=round(refinement_seconds*1000., 2),
                                     refinement_preprocess_ms=round(refinement_preprocess_seconds*1000., 2))
        found, eggs_found, suspected_raw, negative, rows = [], [], [], [], []
        map_center, _ = minimap_icon_geometry(frame.shape[1], frame.shape[0])
        for proposal, group in zip(proposals, grouped):
            special_rows = [row for row in group
                            if row["objectness"] >= self.objectness_threshold
                            and row["label"] == "special_kibo"]
            egg_rows = [row for row in group
                        if row["objectness"] >= self.objectness_threshold
                        and row["label"] == "egg"
                        and row["probability"] >= self.egg_probability_threshold]
            base_group = [row for row in group if row["refined"] is None]
            is_negative = bool(base_group) and all(
                row["objectness"] >= self.objectness_threshold
                and row["label"] in ("egg", "other_icon")
                and row["probability"] >= self.negative_probability_threshold
                for row in base_group)
            central = base_group[0] if base_group else None
            row = dict(center=[float(proposal["center"][0]), float(proposal["center"][1])],
                       proposal=proposal["source"],
                       central_label=central["label"] if central else None,
                       central_probability=central["probability"] if central else None,
                       central_margin=central["margin"] if central else None,
                       special_qualified=bool(special_rows),
                       negative=is_negative, suspected=False,
                       scales=[dict(scale=item["scale"], side=item["side"],
                                    objectness=round(item["objectness"], 6),
                                    label=item["label"],
                                    probability=round(item["probability"], 6),
                                    special_probability=round(item["special_probability"], 6),
                                    offset=[round(value, 4) for value in item["offset"]],
                                    shift=list(item["refined"]) if item["refined"] else None)
                               for item in group])
            rows.append(row)
            if special_rows:
                confidence = max(item["special_probability"] for item in group)
                best = max(special_rows, key=lambda item: (item["special_probability"],
                                                           item["objectness"]))
                shift = best["refined"] or (0, 0)
                center = (float(proposal["center"][0]) + shift[0]*scale,
                          float(proposal["center"][1]) + shift[1]*scale)
                dx, dy = center[0]-map_center[0], center[1]-map_center[1]
                half = max(6., 16.*scale)
                bbox = (round(center[0]-half), round(center[1]-half),
                        round(2*half), round(2*half))
                found.append(SpecialCnnObservation(center, bbox, float(confidence),
                    minimap_icon_edge_clamped((dx, dy), scale=scale), (dx, dy),
                    math.degrees(math.atan2(dx, -dy)) % 360))
            elif is_negative:
                central_negative = next(
                    (item for item in base_group if item["label"] in ("egg", "other_icon")),
                    base_group[0])
                negative.append((tuple(proposal["center"]), "cnn_v2",
                                 "cnn_v2_" + str(central_negative["label"])))
                if self.recall_priority and egg_rows:
                    best_egg = max(egg_rows, key=lambda item: (item["probability"], item["objectness"]))
                    eggs_found.append((tuple(map(float, proposal["center"])),
                                       float(best_egg["probability"]),
                                       float(best_egg["objectness"])))
            elif self.recall_priority and egg_rows:
                best_egg = max(egg_rows, key=lambda item: (item["probability"], item["objectness"]))
                eggs_found.append((tuple(map(float, proposal["center"])),
                                   float(best_egg["probability"]),
                                   float(best_egg["objectness"])))
            elif any(item["objectness"] >= self.suspect_objectness_threshold
                     and item["special_probability"] >= self.suspect_special_threshold
                     for item in group):
                best = max(group, key=lambda item: item["special_probability"])
                row["suspected"] = True
                suspected_raw.append(dict(center=[float(proposal["center"][0]),
                                                  float(proposal["center"][1])],
                    confidence=float(best["special_probability"]),
                    probability=float(best["special_probability"]),
                    objectness=float(best["objectness"]), scale=int(best["scale"]),
                    label=str(best["label"]), proposal=proposal["source"]))
        selected = []
        for icon in sorted(found, key=lambda item: item.confidence, reverse=True):
            if all(math.dist(icon.center, other.center) > NMS_RADIUS_PX*scale
                   for other in selected):
                selected.append(icon)
        suspected_selected = []
        for row in sorted(suspected_raw, key=lambda item: item["confidence"], reverse=True):
            if (all(math.dist(row["center"], icon.center) > NMS_RADIUS_PX*scale
                    for icon in selected)
                    and all(math.dist(row["center"], other["center"]) > NMS_RADIUS_PX*scale
                            for other in suspected_selected)):
                suspected_selected.append(row)
        selected_eggs = []
        for egg_center, egg_prob, egg_obj in sorted(eggs_found, key=lambda item: (item[1], item[2]), reverse=True):
            if (all(math.dist(egg_center, icon.center) > NMS_RADIUS_PX*scale for icon in selected)
                    and all(math.dist(egg_center, other[0]) > NMS_RADIUS_PX*scale for other in selected_eggs)):
                selected_eggs.append((egg_center, egg_prob, egg_obj))
        self.detected_eggs = selected_eggs
        self.rejected = [row for row in negative
                         if all(math.dist(row[0], icon.center) > NMS_RADIUS_PX*scale
                                for icon in selected)]
        self._last_inference_at = time.perf_counter()
        self._last_frame_seconds = self._last_inference_at - frame_started
        if (self._last_frame_seconds > self.slow_frame_seconds
                and self.min_interval_seconds > 0):
            self._slow_streak += 1
            self._fast_streak = 0
            if self._slow_streak >= THROTTLE_SLOW_STREAK:
                self._throttle_active = True
        else:
            self._slow_streak = 0
            self._fast_streak += 1
            if self._throttle_active and self._fast_streak >= THROTTLE_RECOVERY_STREAK:
                self._throttle_active = False
        self.last_diagnostics.update(
            accepted=len(selected), negative=len(self.rejected),
            detected_eggs=len(self.detected_eggs),
            suspected=len(suspected_selected), suspected_specials=suspected_selected,
            proposals=rows, batch_size=len(locations),
            inference_ms=round((inference_seconds+refinement_seconds)*1000., 2),
            preprocess_ms=round((preprocess_seconds+refinement_preprocess_seconds)*1000., 2),
            frame_ms=round(self._last_frame_seconds*1000., 2),
            throttled=False, throttle_active=self._throttle_active,
            recall_priority=self.recall_priority,
            objectness_threshold=self.objectness_threshold,
            suspect_objectness_threshold=self.suspect_objectness_threshold,
            suspect_special_threshold=self.suspect_special_threshold)
        return selected

    def classify_centers(self, frame: np.ndarray, centers, *, scales=(128, 96)):
        """对任意一组候选中心做多尺度批量四分类（供小地图奇波蛋与大世界 3D 浮标复用）。

        每个中心按 scales 裁切（缩放至 128×128，与训练尺度同源），一次 OpenVINO batch 推理。
        多尺度聚合策略：若任一尺度通过 objectness 门限且命中 egg/special_kibo，取置信度最高的
        正向尺度；否则取置信度最高的尺度（objectness 不足时归类为 background）。
        """
        if (frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] < 3
                or not centers):
            return []
        scale = frame.shape[0] / 1080.0
        use_scales = tuple(int(s) for s in scales if int(s) >= 32) or (128, 96)
        batch_channels, batch_descriptors, locations = [], [], []
        for idx, pt in enumerate(centers):
            cx, cy = float(pt[0]), float(pt[1])
            for base in use_scales:
                side = max(32, int(round(base * scale)))
                roi = _square_roi(frame, (cx, cy), side)
                if roi is None:
                    continue
                ch = to_channels(roi)
                batch_channels.append(ch)
                batch_descriptors.append(describe_roi(roi, ch))
                locations.append((idx, base))
        results: list[dict | None] = [None] * len(centers)
        if not locations:
            return results
        objectness, probabilities, _, _ = self._infer(
            np.stack(batch_channels), np.stack(batch_descriptors))
        grouped: list[list[dict]] = [[] for _ in centers]
        for (idx, base), obj, row in zip(locations, objectness, probabilities):
            lbl_i = int(np.argmax(row))
            conf = float(row[lbl_i])
            second = float(np.partition(row, -2)[-2])
            obj_f = float(obj)
            eff_label = CLASSES[lbl_i] if obj_f >= self.objectness_threshold else "background"
            grouped[idx].append(dict(
                scale=base,
                label=eff_label,
                raw_label=CLASSES[lbl_i],
                confidence=conf,
                margin=float(conf - second),
                objectness=obj_f,
                probabilities={CLASSES[k]: float(row[k]) for k in range(len(CLASSES))},
            ))
        for idx, items in enumerate(grouped):
            if not items:
                continue
            positives = [
                it for it in items
                if it["objectness"] >= self.objectness_threshold
                and it["label"] in ("egg", "special_kibo")
            ]
            if positives:
                results[idx] = max(positives, key=lambda it: (it["confidence"], it["margin"], it["objectness"]))
            else:
                results[idx] = max(items, key=lambda it: (it["confidence"], it["objectness"]))
        return results


_SHARED_V2_LOCK = threading.Lock()
_SHARED_V2_CACHE: dict[tuple[str, str, bool | None], MinimapIconV2Detector] = {}


def get_shared_v2_detector(
    model_path,
    *,
    precision: str = "f32",
    recall_priority: bool | None = None,
) -> MinimapIconV2Detector:
    """进程内共享编译好的 OpenVINO v2 模型实例，避免巡航与 3D 浮标重复加载权重。"""
    norm_path = str(Path(model_path).resolve())
    norm_prec = str(precision).strip().lower()
    norm_recall = None if recall_priority is None else bool(recall_priority)
    key = (norm_path, norm_prec, norm_recall)
    with _SHARED_V2_LOCK:
        cached = _SHARED_V2_CACHE.get(key)
        if cached is not None:
            return cached
        det = MinimapIconV2Detector(norm_path, precision=norm_prec, recall_priority=norm_recall)
        _SHARED_V2_CACHE[key] = det
        return det


__all__ = ["CLASSES", "MinimapIconV2Detector", "SCALES", "VERSION", "get_shared_v2_detector"]