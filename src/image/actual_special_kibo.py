"""特殊奇波图像入口：优先独立 CNN，缺少权重或显式回退时保留8×8布局基线。

坐标仅为屏幕像素；调用方须先确认世界HUD，损坏模型不会静默转回颜色规则。

识别模型可选择 ``existing``（special_kibo_cnn.npz + SpecialIconCnnDetector）、
``experimental``（special_kibo_cnn_v2.xml/.bin + OpenVINO
MinimapIconV2Detector）或 ``experimental_int8``（INT8 量化 IR
special_kibo_cnn_v2_int8.xml/.bin）。未显式传 ``variant`` 时保持历史行为
（现有模型），除非环境变量 ``APAP_SPECIAL_ICON_DETECTOR`` 或
``config/ui_preferences.json`` 的 ``special_icon_model`` 指定了其他值。
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import os

import cv2
import numpy as np

from src.image.detection_assets import read_image
from src.image.minimap_special_icon import (
    can_exclude_special_minimap, minimap_icon_edge_clamped, minimap_icon_geometry,
)

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "map"
EXPERIMENTAL_XML = "special_kibo_cnn_v2.xml"
EXPERIMENTAL_BIN = "special_kibo_cnn_v2.bin"
EXPERIMENTAL_INT8_XML = "special_kibo_cnn_v2_int8.xml"
EXPERIMENTAL_INT8_BIN = "special_kibo_cnn_v2_int8.bin"
VARIANTS = ("legacy", "existing", "experimental", "experimental_int8")


def _variant_root(template_path):
    """模型/偏好根目录：数据根的 assets/map 模板优先，否则退回程序根。"""
    if template_path:
        path = Path(template_path)
        if path.parent.name == "map" and path.parent.parent.name == "assets":
            return path.parent.parent.parent
    return ASSET_DIR.parents[1]


def _stored_preference(root):
    """读取 ui_preferences.special_icon_model；缺失时默认 experimental_int8，不覆盖老用户已存选项。"""
    try:
        payload = json.loads((Path(root) / "config" / "ui_preferences.json")
                             .read_text(encoding="utf-8"))
        value = payload.get("special_icon_model") if isinstance(payload, dict) else None
    except (OSError, ValueError, UnicodeError, RecursionError):
        return "experimental_int8"
    return value if value in ("existing", "experimental", "experimental_int8") else "experimental_int8"


def _program_root():
    try:
        from skibo.desktop import resource_root
        return resource_root()
    except Exception:
        return None


def _preference_roots():
    roots = []
    try:
        from skibo.desktop import data_root
        dr = data_root()
        if dr is not None:
            roots.append(Path(dr))
    except Exception:
        pass
    prog = _program_root()
    if prog is not None and Path(prog) not in roots:
        roots.append(Path(prog))
    fallback_root = ASSET_DIR.parents[1]
    if fallback_root not in roots:
        roots.append(fallback_root)
    return roots


def _read_ui_bool_pref(key: str, default: bool) -> bool:
    for root in _preference_roots():
        pref_path = root / "config" / "ui_preferences.json"
        if pref_path.is_file():
            try:
                payload = json.loads(pref_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and isinstance(payload.get(key), bool):
                    return bool(payload[key])
            except (OSError, ValueError, UnicodeError, RecursionError):
                pass
            return bool(default)
    return bool(default)


def is_patrol_yolo_special_buoy_enabled() -> bool:
    """巡航特殊奇波增强（独立 YOLO 后台异步兜底），默认关闭。"""
    return _read_ui_bool_pref("patrol_yolo_special_buoy", False)


def is_farm_yolo_special_buoy_enabled() -> bool:
    """刷闪特殊奇波增强（独立 YOLO 后台异步兜底），默认开启。"""
    return _read_ui_bool_pref("farm_yolo_special_buoy", True)


def get_active_icon_model_variant() -> str:
    """返回当前生效的图标识别模型档位（existing / experimental / experimental_int8）。"""
    env = os.environ.get("APAP_SPECIAL_ICON_DETECTOR", "").strip().lower()
    if env in ("existing", "experimental", "experimental_int8"):
        return env
    for root in _preference_roots():
        pref_path = root / "config" / "ui_preferences.json"
        if pref_path.is_file():
            val = _stored_preference(root)
            if val in ("existing", "experimental", "experimental_int8"):
                return val
    return "experimental_int8"


def get_shared_icon_v2_detector(variant: str | None = None):
    """按选定变体（experimental / experimental_int8）返回进程内共享的 v2 检测器；不可用时返回 None。"""
    chosen = str(variant or get_active_icon_model_variant()).strip().lower()
    if chosen not in ("experimental", "experimental_int8"):
        return None
    xml_name, bin_name = (
        (EXPERIMENTAL_INT8_XML, EXPERIMENTAL_INT8_BIN)
        if chosen == "experimental_int8"
        else (EXPERIMENTAL_XML, EXPERIMENTAL_BIN)
    )
    precision = "int8" if chosen == "experimental_int8" else "f32"
    xml, binary = _model_paths(None, xml_name, bin_name)
    if not xml.is_file() or not binary.is_file():
        return None
    try:
        from src.perception.minimap_icon_v2 import get_shared_v2_detector
        return get_shared_v2_detector(xml, precision=precision)
    except Exception:
        return None


def _model_paths(template_path, xml_name, bin_name):
    """按数据根、程序根顺序返回拟使用的 (xml, bin) 路径；不检查内容。"""
    roots = [_variant_root(template_path)]
    program = _program_root()
    if program is not None and Path(program) not in roots:
        roots.append(Path(program))
    for root in roots:
        xml = Path(root) / "assets" / "map" / xml_name
        binary = xml.with_name(bin_name)
        if xml.is_file() and binary.is_file():
            return xml, binary
    xml = Path(roots[0]) / "assets" / "map" / xml_name
    return xml, xml.with_name(bin_name)


def _experimental_paths(template_path):
    """实验（FP32）IR 的候选路径。"""
    return _model_paths(template_path, EXPERIMENTAL_XML, EXPERIMENTAL_BIN)


def _int8_paths(template_path):
    """实验 INT8 IR 的候选路径。"""
    return _model_paths(template_path, EXPERIMENTAL_INT8_XML, EXPERIMENTAL_INT8_BIN)


@dataclass(frozen=True)
class IconObservation:
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    confidence: float
    edge_clamped: bool
    pixel_offset: tuple[float, float]
    bearing_deg: float  # clockwise from north


class ActualSpecialKiboDetector:
    """统一特殊图标入口；旧8×8基线仅用于缺权重或明确回退。

    CNN确认类别与旧布局匹配分别报告来源，均只提供屏幕图标证据。
    """
    MAX_ERROR = .035  # 适度放宽容差以适应呼吸闪烁（由底部金橙底座强拓扑排除蓝羽西格尼）
    MAX_YELLOW_FRACTION = 12 / 64

    def __init__(self, template_path=None, *, model_path=None, variant=None):
        path = Path(template_path) if template_path else ASSET_DIR / "special_kibo_core8_source.png"
        self.template = None
        self._templates = {}
        self._cnn = None
        self.cnn_enabled = False
        self.cnn_selected = False
        self.cnn_rejected = []
        self.cnn_eggs = []
        self.cnn_diagnostics = {}
        requested = self._resolve_variant(variant, path, model_path)
        # 显式 False 或 legacy 选择可独立回退；不改变蛋识别设置。
        rollback = model_path is False or requested == "legacy"
        requested = "legacy" if rollback else requested
        self.variant = requested
        self._effective = "legacy_color+core8"
        # 显式存在的旧8×8模板若损坏，不能被程序权重静默顶替。
        if not rollback and template_path is not None and model_path is None and path.exists():
            probe = read_image(path)
            if probe is None or probe.shape != (8, 8, 3) or probe.dtype != np.uint8:
                raise ValueError(f"特殊奇波8×8 BGR模板不可用，检测已禁用：{path}")
        weights = Path(model_path) if model_path not in (None, False) else path.with_name("special_kibo_cnn.npz")
        self.cnn_status = dict(state="legacy_requested" if rollback else "weights_missing",
            enabled=False, selected=False, effective="legacy_color+core8",
            model_path=str(weights), model_sha256=None, version="special-icon-cnn-v1",
            requested_variant=requested)
        if rollback:
            if requested == "legacy" and variant is None and model_path is not False:
                self.cnn_status["reason"] = "环境变量指定 legacy 回退"
        elif requested == "experimental":
            self._load_experimental(path)
        elif requested == "experimental_int8":
            self._load_experimental_int8(path)
        if not self.cnn_selected and not rollback:
            self._load_existing(path, model_path)
        if not self.cnn_selected:
            if requested == "experimental":
                self.cnn_status["reason"] = "实验模型不可用且现有模型缺失，已回退legacy"
            elif requested == "experimental_int8":
                self.cnn_status["reason"] = "INT8 模型不可用且现有模型缺失，已回退legacy"
            self.template = read_image(path)
            if self.template is None or self.template.shape != (8, 8, 3) or self.template.dtype != np.uint8:
                raise ValueError(f"特殊奇波8×8 BGR模板不可用，检测已禁用：{path}")

    @staticmethod
    def _resolve_variant(variant, template_path, model_path):
        """显式参数 > 显式 model_path（保持历史 existing 语义）> 环境变量 > 偏好文件。"""
        if variant is not None:
            value = str(variant).strip().lower()
            if value not in VARIANTS:
                raise ValueError(f"variant 必须是 {VARIANTS} 之一，实际 {variant!r}")
            return value
        if model_path not in (None, False):
            return "existing"
        env = os.environ.get("APAP_SPECIAL_ICON_DETECTOR", "").strip().lower()
        if env in VARIANTS:
            return env
        return _stored_preference(_variant_root(template_path))

    def _load_experimental(self, template_path):
        """尝试加载 v2 IR；文件缺失或加载失败都回退现有模型并保留原因。"""
        xml, binary = _experimental_paths(template_path)
        self.cnn_status.update(model_path=str(xml), model_bin_path=str(binary),
                               version="minimap-icon-v2")
        if not xml.is_file() or not binary.is_file():
            message = f"实验模型文件缺失：{xml}"
            self.cnn_status.update(state="v2_missing", reason="实验模型文件缺失，已回退现有模型",
                                   experimental_error=message, error=message)
            return False
        try:
            from src.perception.minimap_icon_v2 import get_shared_v2_detector
            from src.perception.recall_policy import resolve_recall_priority
            detector = get_shared_v2_detector(
                xml,
                precision="f32",
                recall_priority=resolve_recall_priority(root=_variant_root(template_path)),
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.cnn_status.update(state="v2_load_error",
                                   reason="实验模型加载失败，已回退现有模型",
                                   experimental_error=message, error=message)
            return False
        self._cnn = detector
        self.cnn_selected = True
        self.cnn_enabled = True
        self._effective = "minimap_icon_v2"
        self.cnn_status.update(state="ready", selected=True, enabled=True,
            effective="minimap_icon_v2", model_sha256=detector.model_sha256,
            version=detector.VERSION, classes=list(detector.CLASSES),
            objectness_threshold=detector.objectness_threshold,
            negative_probability_threshold=detector.negative_probability_threshold,
            suspect_objectness_threshold=detector.suspect_objectness_threshold,
            suspect_special_threshold=detector.suspect_special_threshold,
            scales=list(detector.scales), max_candidates=detector.max_candidates,
            model_bin_path=str(binary))
        self.cnn_status.pop("reason", None)
        self.cnn_status.pop("error", None)
        self.cnn_status.pop("experimental_error", None)
        return True

    def _load_experimental_int8(self, template_path):
        """尝试加载 v2 INT8 IR；文件缺失或加载失败都回退现有模型并保留原因。"""
        xml, binary = _int8_paths(template_path)
        self.cnn_status.update(model_path=str(xml), model_bin_path=str(binary),
                               version="minimap-icon-v2-int8")
        if not xml.is_file() or not binary.is_file():
            message = f"INT8 模型文件缺失：{xml}"
            self.cnn_status.update(state="v2_int8_missing",
                                   reason="INT8 模型文件缺失，已回退现有模型",
                                   experimental_error=message, error=message)
            return False
        try:
            from src.perception.minimap_icon_v2 import get_shared_v2_detector
            from src.perception.recall_policy import resolve_recall_priority
            detector = get_shared_v2_detector(
                xml,
                precision="int8",
                recall_priority=resolve_recall_priority(root=_variant_root(template_path)),
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.cnn_status.update(state="v2_int8_load_error",
                                   reason="INT8 模型加载失败，已回退现有模型",
                                   experimental_error=message, error=message)
            return False
        self._cnn = detector
        self.cnn_selected = True
        self.cnn_enabled = True
        self._effective = "minimap_icon_v2_int8"
        self.cnn_status.update(state="ready", selected=True, enabled=True,
            effective="minimap_icon_v2_int8", model_sha256=detector.model_sha256,
            version=detector.VERSION, classes=list(detector.CLASSES),
            precision=detector.precision,
            objectness_threshold=detector.objectness_threshold,
            negative_probability_threshold=detector.negative_probability_threshold,
            suspect_objectness_threshold=detector.suspect_objectness_threshold,
            suspect_special_threshold=detector.suspect_special_threshold,
            scales=list(detector.scales), max_candidates=detector.max_candidates,
            model_bin_path=str(binary))
        self.cnn_status.pop("reason", None)
        self.cnn_status.pop("error", None)
        self.cnn_status.pop("experimental_error", None)
        return True

    def _load_existing(self, path, model_path):
        weights = Path(model_path) if model_path not in (None, False) else path.with_name("special_kibo_cnn.npz")
        try:
            present = weights.exists()
            if not present and model_path is None and ASSET_DIR.is_dir():
                # 只有程序资产目录真实存在时才回退程序内权重；空程序目录不能
                # 把数据目录的模板测试静默变成CNN路径。
                from skibo.desktop import resource_root
                weights = resource_root() / "assets/map/special_kibo_cnn.npz"
                self.cnn_status["model_path"] = str(weights)
                present = weights.exists()
            if present:
                self.cnn_selected = True
                self.cnn_status.update(selected=True, effective="disabled_error")
                if not weights.is_file() or not 0 < weights.stat().st_size <= 8_000_000:
                    raise ValueError("特殊奇波 CNN 模型文件大小或类型无效")
                from src.perception.icon_cnn4 import IconCnn4Classifier
                from src.perception.special_icon_cnn import SpecialIconCnnDetector
                self.cnn_status["model_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
                classifier = IconCnn4Classifier.load(weights)
                self._cnn = SpecialIconCnnDetector(classifier, model_sha256=self.cnn_status["model_sha256"])
                self.cnn_enabled = True
                self._effective = "cnn4_special_only"
                self.cnn_status.update(state="ready", enabled=True, effective="cnn4_special_only",
                    model_path=str(weights), version="special-icon-cnn-v1",
                    classes=list(classifier.classes), probability_threshold=self._cnn.probability_threshold,
                    margin_threshold=self._cnn.margin_threshold)
        except Exception as exc:
            # 损坏或不可读的现存模型明确停用该类别；不能静默走旧颜色旁路。
            self.cnn_selected = True
            self.cnn_status.update(state="load_error", selected=True, enabled=False,
                effective="disabled_error", error=f"{type(exc).__name__}: {exc}")

    @property
    def status(self):
        """返回实际选择；模型只在构造阶段读盘，不在每帧重载。"""
        return dict(self.cnn_status)

    @property
    def classifier(self):
        """兼容老接口：仅在现有 CNN 路径下返回底层四分类器，v2 路径请使用 classify_icon_centers。"""
        return getattr(self._cnn, "classifier", None) if self._cnn is not None else None

    def classify_icon_centers(self, frame, centers, *, scales=(128, 96)):
        """用当前选中的图标模型（老 CNN / 新-fp32 / 新-int8）批量复核一组候选中心。"""
        if not self.cnn_enabled or self._cnn is None or not centers:
            return []
        v2_fn = getattr(self._cnn, "classify_centers", None)
        if callable(v2_fn):
            try:
                return v2_fn(frame, centers, scales=scales)
            except Exception:
                return [None] * len(centers)
        clf = getattr(self._cnn, "classifier", None)
        if clf is not None:
            out = []
            for pt in centers:
                try:
                    pred = clf.predict_frame_icon(frame, pt)
                except Exception:
                    pred = None
                if pred is None:
                    out.append(None)
                else:
                    out.append(dict(
                        label=str(pred.label),
                        confidence=float(pred.confidence),
                        margin=float(pred.margin),
                        objectness=1.0,
                    ))
            return out
        return [None] * len(centers)

    def _scaled(self, scale):
        size = max(4, round(8 * scale))
        if size not in self._templates:
            self._templates[size] = cv2.resize(self.template, (size, size)).astype(np.float32)
        return self._templates[size]

    def detect(self, frame, *, world_visible=False):
        self.cnn_rejected = []
        self.cnn_eggs = []
        self.cnn_diagnostics = {}
        if self.cnn_selected:
            if not self.cnn_enabled:
                return []
            try:
                icons = self._cnn.detect(frame, world_visible=world_visible)
                self.cnn_rejected = list(self._cnn.rejected)
                self.cnn_eggs = list(getattr(self._cnn, "detected_eggs", ()))
                self.cnn_diagnostics = dict(self._cnn.last_diagnostics)
                previous_state = self.cnn_status.get("state")
                self.cnn_status.update(state="ready", effective=self._effective)
                if previous_state == "inference_error":
                    self.cnn_status.pop("error", None)
                return icons
            except Exception as exc:
                self.cnn_status.update(state="inference_error", effective="disabled_error",
                    error=f"{type(exc).__name__}: {exc}")
                return []
        if not world_visible or frame is None or frame.ndim != 3 or frame.shape[2] < 3:
            return []
        height, width = frame.shape[:2]
        scale = height / 1080
        (cx, cy), radius = minimap_icon_geometry(width, height)
        padding = 22 * scale
        x0, y0 = max(0, int(cx-radius-padding)), max(0, int(cy-radius-padding))
        x1, y1 = min(width, math.ceil(cx+radius+padding)), min(height, math.ceil(cy+radius+padding))
        roi = np.ascontiguousarray(frame[y0:y1, x0:x1, :3])
        template = self._scaled(scale)
        th, tw = template.shape[:2]
        if th > roi.shape[0] or tw > roi.shape[1]:
            return []
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        yellow = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 40)
                  & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 140))
        image = roi.astype(np.float32)
        if np.any(yellow):
            # Exclude only explicitly yellow pixels, never arbitrary bad pixels.
            # Sliding masked normalized squared error keeps the original layout.
            keep = (~yellow).astype(np.float32)
            ones = np.ones((th, tw), np.float32)
            count = cv2.matchTemplate(keep, ones, cv2.TM_CCORR)
            image_energy = cv2.matchTemplate(np.sum(image * image, axis=2) * keep, ones, cv2.TM_CCORR)
            template_energy = cv2.matchTemplate(keep, np.sum(template * template, axis=2), cv2.TM_CCORR)
            cross = cv2.matchTemplate(image * keep[:, :, None], template, cv2.TM_CCORR)
            response = np.maximum(0, image_energy + template_energy - 2 * cross) / np.sqrt(
                np.maximum(1, image_energy * template_energy))
            response[count < th * tw * (1-self.MAX_YELLOW_FRACTION) - .01] = 2
        else:
            response = cv2.matchTemplate(image, template, cv2.TM_SQDIFF_NORMED)
        response = np.nan_to_num(response, nan=2., posinf=2., neginf=2.)
        candidates = []
        for _ in range(32):
            error, _, loc, _ = cv2.minMaxLoc(response)
            if error > self.MAX_ERROR:
                break
            x, y = loc
            cv2.circle(response, loc, max(3, round(7*scale)), 2., -1)
            valid = ~yellow[y:y+th, x:x+tw]
            # Retain evidence throughout the core, not just one unoccluded corner.
            if any(np.mean(q) < .5 for q in (valid[:th//2, :tw//2], valid[:th//2, tw//2:],
                                            valid[th//2:, :tw//2], valid[th//2:, tw//2:])):
                continue
            patch = image[y:y+th, x:x+tw]
            a, b = patch[valid], template[valid]
            # Per-channel spatial centering rejects pure colors and flat terrain.
            a, b = a-a.mean(axis=0), b-b.mean(axis=0)
            correlation = float(np.sum(a*b) / max(1., np.sqrt(np.sum(a*a)*np.sum(b*b))))
            if correlation < .65:
                continue
            px, py = x+x0+tw/2+scale, y+y0+th/2-scale
            dx, dy = px-cx, py-cy
            radial = math.hypot(dx, dy)
            if radial > radius + 5*scale:
                continue

            # 验证紫兔身下方是否存在紧邻相切的暖橙金底座（彻底排除蓝羽西格尼等无底座蓝羽水禽）
            pad_y0 = int(y + th + 1 * scale)
            pad_y1 = min(roi.shape[0], math.ceil(y + th + 22 * scale))
            pad_x0 = max(0, int(x - 10 * scale))
            pad_x1 = min(roi.shape[1], math.ceil(x + tw + 10 * scale))
            has_pad = False
            if pad_y1 > pad_y0 and pad_x1 > pad_x0:
                sub_hsv = hsv[pad_y0:pad_y1, pad_x0:pad_x1]
                orange_pixels = ((sub_hsv[:, :, 0] >= 5) & (sub_hsv[:, :, 0] <= 35) &
                                 (sub_hsv[:, :, 1] >= 80) & (sub_hsv[:, :, 2] >= 105))
                if int(orange_pixels.sum()) >= max(3, round(5 * scale * scale)):
                    has_pad = True
            # 如果没有金橙底座，且不是被眩光强覆盖，则判定为蓝羽西格尼/杂色噪点排除
            if not has_pad and float(np.mean(yellow[y:y+th, x:x+tw])) < 0.25:
                continue

            # The tiny patch is a sentinel, not class identity. Never let a
            # clear enclosing egg shell or white puzzle rabbit become SPECIAL.
            # Ambiguous/partly obscured purple stays eligible (recall priority).
            if can_exclude_special_minimap(frame, (px, py), world_visible=world_visible):
                continue
            edge = minimap_icon_edge_clamped((dx, dy), scale=scale)
            confidence = float((1-error) * max(0, correlation) * np.mean(valid))
            candidates.append(IconObservation((px, py), (x+x0, y+y0, tw, th),
                confidence, edge, (dx, dy), math.degrees(math.atan2(dx, -dy)) % 360))
        selected = []
        for item in sorted(candidates, key=lambda d: d.confidence, reverse=True):
            if all(math.dist(item.center, other.center) > 17*scale for other in selected):
                selected.append(item)
        return selected
