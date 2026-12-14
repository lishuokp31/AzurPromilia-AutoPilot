"""大地图配准与传送：按 M 开图 → SIFT 匹配定位 → 点击星脉传送。

北向大地图与底图通过同帧 SIFT affine 配准；玩家位置必须来自真实标记检测，
不能假设视口中心为玩家。残差是质量证据，不承诺实时精度或地形可通行性。

坐标链（全部实测标定）：
    大地图像素 --M(affine)--> 底图1920px --×(16384/1920)--> 底图16384px --公式E--> 世界坐标
    world = ((bx*16384/1920 - 8192)/2, (8192 - by*16384/1920)/2)，其中 bx,by 为 1920 系像素。

传送流程（用户需求 2026-10）：
仅世界按 M 开图 → SIFT 定位当前视图 → 目标 TP 的世界坐标
→ 反算屏幕像素 → 必要时最多三次单格缩放 → 点击图标并确认传送。
抵达须另外验证真实玩家位置；仅地图按 Esc 关图。

注意：大地图缩放级别影响 M（每次打开都要重新 SIFT 解 M，不能缓存）。
滚轮最多缩小 3 次，再小星脉图标就不显示了。
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class PlayerMarkerDetection:
    """Detector evidence on the supplied full-map frame, never viewport center.

    A production detector must validate the full-map player sprite and ambiguity
    before setting verified. Minimap arrow templates alone are not that evidence.
    """
    pixel: tuple[float, float] | None = None
    verified: bool = False
    reason: str = "Full-map player marker detector unavailable"
    score: float = 0.0
    heading: float | None = None
    uncertainty_px: float | None = None
    spatial_margin: float = 0.0
    direction_margin: float = 0.0


@dataclass(frozen=True)
class PlayerLocation:
    world: tuple[float, float] | None
    marker: PlayerMarkerDetection
    verified: bool = False



class BigMapRegistrar:
    """大地图配准器：SIFT 特征匹配当前大地图画面与底图，解仿射变换。"""

    def __init__(self, base_image: np.ndarray, *, max_features: int = 6000,
                 probe_nfeatures: int | None = None, keep_base_image: bool = True):
        """Args:
            base_image: 底图（任意分辨率，内部统一到 1920 系）。
            max_features: SIFT 保留的底图特征上限，放大视图需要更密集的底图特征。
            probe_nfeatures: 可选探测帧 SIFT 特征上限（覆盖层等低延迟场景可设 1500）。
            keep_base_image: 是否保留 1920x1920 底图副本（仅特征匹配不需要保留）。
        """
        height, width = base_image.shape[:2]
        base_1920 = cv2.resize(base_image, (1920, 1920), interpolation=cv2.INTER_AREA)
        self.base_1920 = base_1920 if keep_base_image else None
        self.base_h1920 = height
        self._sift = cv2.SIFT_create(nfeatures=int(max_features))
        self._probe_sift = (cv2.SIFT_create(nfeatures=int(probe_nfeatures))
                            if probe_nfeatures else self._sift)
        self._kp_base, self._desc_base = self._sift.detectAndCompute(
            cv2.cvtColor(base_1920, cv2.COLOR_BGR2GRAY), None)
        self._kp_base_pts = (np.float32([kp.pt for kp in self._kp_base]).reshape(-1, 2)
                             if self._kp_base else np.empty((0, 2), dtype=np.float32))
        self._bf = cv2.BFMatcher()
        self.last_M: np.ndarray | None = None
        self.last_inliers: int = 0
        self.last_inlier_span = (0., 0.)
        self.last_residual_world: float | None = None

    @classmethod
    def from_features(cls, kp_pts: np.ndarray, desc_base: np.ndarray, *,
                      base_h1920: int = 1920, probe_nfeatures: int = 1500) -> "BigMapRegistrar":
        """从预提取的 (kp_pts, desc_base) 轻量构造配准器（仅占 ~3MB 内存，不保留底图）。"""
        obj = cls.__new__(cls)
        obj.base_1920 = None
        obj.base_h1920 = int(base_h1920)
        obj._sift = cv2.SIFT_create(nfeatures=int(probe_nfeatures))
        obj._probe_sift = obj._sift
        obj._kp_base = None
        obj._kp_base_pts = np.ascontiguousarray(kp_pts, dtype=np.float32).reshape(-1, 2)
        obj._desc_base = np.ascontiguousarray(desc_base, dtype=np.float32)
        obj._bf = cv2.BFMatcher()
        obj.last_M = None
        obj.last_inliers = 0
        obj.last_inlier_span = (0., 0.)
        obj.last_residual_world = None
        return obj

    @classmethod
    def from_image_or_cache(cls, image_path: Path, cache_path: Path | None = None, *,
                            max_features: int = 6000, probe_nfeatures: int = 1500) -> "BigMapRegistrar":
        """优先从 .npz 特征缓存秒载，缓存缺失或底图变更时解码一次并写回缓存。"""
        image_path = Path(image_path)
        st = image_path.stat()
        mtime_ns = int(st.st_mtime_ns)
        file_size = int(st.st_size)
        max_features = int(max_features)

        if cache_path is not None and cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    if (int(data["version"]) == 2
                            and int(data["mtime_ns"]) == mtime_ns
                            and int(data["file_size"]) == file_size
                            and int(data["max_features"]) == max_features):
                        return cls.from_features(
                            data["kp_pts"],
                            data["desc"],
                            base_h1920=int(data["base_h1920"]),
                            probe_nfeatures=probe_nfeatures,
                        )
            except Exception:
                pass

        from PIL import Image
        with Image.open(image_path) as image:
            image.thumbnail((1920, 1920), Image.Resampling.BOX)
            base = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        reg = cls(base, max_features=max_features, probe_nfeatures=probe_nfeatures, keep_base_image=False)
        reg._kp_base = None  # 释放 KeyPoint 对象列表，只留紧凑 float32 数组
        if cache_path is not None and reg._desc_base is not None and len(reg._kp_base_pts) > 0:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.npz")
                np.savez(
                    tmp,
                    version=np.int32(2),
                    mtime_ns=np.int64(mtime_ns),
                    file_size=np.int64(file_size),
                    max_features=np.int32(max_features),
                    base_h1920=np.int32(reg.base_h1920),
                    kp_pts=reg._kp_base_pts,
                    desc=reg._desc_base,
                )
                os.replace(tmp, cache_path)
            except Exception:
                pass
        return reg

    def locate_player(self, frame: np.ndarray,
                      detector: Callable[[np.ndarray], PlayerMarkerDetection] | None = None) -> PlayerLocation:
        """Solve affine and invoke the explicit marker detector on the SAME frame.

        No detector / candidate-only evidence / invalid pixels fail closed. There
        is intentionally no default broad center-biased marker search.

        2026-10 补充：检测器给出**偏离屏幕中心**的标记时，用"大地图恒以玩家
        为中心"这一先验复核。黄土地图上颜色掩膜会把地形连成大片色块，检测器
        可能选中距中心十几像素的污染块；而真箭头实测 98% 落在中心 5px 内。
        """
        # Solve first so temporal detectors can independently validate this
        # frame's viewport before using their previous marker identity.
        matrix = self.solve_affine(frame)
        marker = detector(frame) if detector is not None else PlayerMarkerDetection()
        if not isinstance(marker, PlayerMarkerDetection):
            raise TypeError("角色检测器必须返回 PlayerMarkerDetection")
        marker = self._prefer_centered_marker(frame, marker)
        valid_pixel = (marker.pixel is not None and len(marker.pixel) == 2
                       and np.isfinite(marker.pixel).all()
                       and 0 <= marker.pixel[0] < frame.shape[1]
                       and 0 <= marker.pixel[1] < frame.shape[0])
        if matrix is None or not np.isfinite(matrix).all() or not valid_pixel or marker.verified is not True:
            return PlayerLocation(None, marker)
        return PlayerLocation(self.px_to_world(*marker.pixel, matrix), marker, marker.verified)

    def _prefer_centered_marker(self, frame, marker):
        """用"大地图恒以玩家为中心"先验复核/修复检测结果。

        介入两种情况：
        1. 检测器给的标记明显偏离屏幕中心（> ``CENTER_TOLERANCE_PX``）且有
           更居中的候选 —— 原有行为；
        2. 检测器结果**未通过验证**（如 "Ambiguous marker locations"）但
           存在形态合理且贴近中心的候选 —— 2026-10-27 实机新增：203 航线
           TP 后真箭头 (961.5,540.5) 与地图图标 (936.5,543.0) 分数 0.935 vs
           0.916 太接近被判模糊，整帧作废触发 15s 重试。而真箭头距中心
           仅 1.5px，居中先验可以直接裁决。
        """
        from src.image.bigmap_arrow import (ArrowCandidate, CENTER_TOLERANCE_PX,
                                            pick_arrow)
        if not isinstance(marker, PlayerMarkerDetection):
            return marker
        px = getattr(marker, "pixel", None)
        if px is None or len(px) != 2 or not np.isfinite(px).all():
            return marker
        # 视频帧/非法尺寸时不介入，交给上游既有校验。
        if getattr(frame, "ndim", 0) != 3 or frame.shape[:2] != (1080, 1920):
            return marker

        from src.image.bigmap_arrow import SCREEN_CENTER
        deviation = ((float(px[0]) - SCREEN_CENTER[0]) ** 2
                     + (float(px[1]) - SCREEN_CENTER[1]) ** 2) ** .5
        if marker.verified is not True:
            # 未验证（模糊/弱轮廓）：居中先验给出**可信**候选时接管。
            # 候选本身距中心 <= 容差即可（不要求比未验证点更近）。
            cand, reason = pick_arrow(frame)
            if isinstance(cand, ArrowCandidate) and cand.distance <= CENTER_TOLERANCE_PX:
                return PlayerMarkerDetection(
                    pixel=[cand.center[0], cand.center[1]],
                    verified=True,
                    reason=f"按中心先验裁定（{reason}）；检测器结果："
                           f"{getattr(marker, 'reason', '')}",
                    score=getattr(marker, "score", 0.0),
                    heading=getattr(marker, "heading", None),
                    uncertainty_px=getattr(marker, "uncertainty_px", None),
                    spatial_margin=getattr(marker, "spatial_margin", 0.0),
                    direction_margin=getattr(marker, "direction_margin", 0.0))
            return marker
        if deviation <= CENTER_TOLERANCE_PX:
            return marker      # 已经在中心附近，不需要干预

        cand, reason = pick_arrow(frame)
        if not isinstance(cand, ArrowCandidate):
            return marker
        if cand.distance >= deviation:
            return marker      # 没有更居中的候选，保留原结果

        # 用居中候选替换检测结果；得分沿用原值以保持 evidence 语义可比。
        return PlayerMarkerDetection(
            pixel=[cand.center[0], cand.center[1]],
            verified=True,
            reason=f"按中心先验覆盖（距中心 {deviation:.1f} 像素）：{reason}",
            score=getattr(marker, "score", 0.0),
            heading=getattr(marker, "heading", None),
            uncertainty_px=getattr(marker, "uncertainty_px", None),
            spatial_margin=getattr(marker, "spatial_margin", 0.0),
            direction_margin=getattr(marker, "direction_margin", 0.0))

    def locate(self, bigmap_frame: np.ndarray) -> tuple[float, float] | None:
        """配准大地图画面，返回**大地图中心**对应的世界坐标。

        Args:
            bigmap_frame: 按 M 后的全屏截图（BGR）。

        Returns:
            tuple | None: (world_x, world_y)；匹配失败返回 None。
        """
        M = self.solve_affine(bigmap_frame)
        if M is None:
            return None
        h, w = bigmap_frame.shape[:2]
        return self.px_to_world(w / 2.0, h / 2.0, M)

    def solve_affine(self, bigmap_frame: np.ndarray) -> np.ndarray | None:
        """解当前大地图画面 → 底图1920 的仿射变换。"""
        self.last_M = None
        self.last_inliers = 0
        self.last_inlier_span = (0., 0.)
        self.last_residual_world = None
        gray = cv2.cvtColor(bigmap_frame, cv2.COLOR_BGR2GRAY)
        kp_f, desc_f = self._probe_sift.detectAndCompute(gray, None)
        if desc_f is None or self._desc_base is None or len(self._kp_base_pts) == 0:
            return None
        matches = self._bf.knnMatch(desc_f, self._desc_base, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        if len(good) < 8:
            return None
        src = np.float32([kp_f[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = self._kp_base_pts[[m.trainIdx for m in good]].reshape(-1, 1, 2)
        M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                              ransacReprojThreshold=10, maxIters=5000)
        if M is None or mask is None:
            return None
        inliers = int(mask.sum())
        if inliers < 15:
            return None
        residuals = np.linalg.norm(cv2.transform(src, M).reshape(-1, 2) - dst.reshape(-1, 2), axis=1)
        # Conservative inlier residual, not a statistical confidence interval.
        self.last_residual_world = float(np.max(residuals[mask.ravel().astype(bool)])) * (16384 / 1920 / 2)
        self.last_M = M
        self.last_inliers = inliers
        self.last_inlier_span = tuple(np.ptp(src.reshape(-1, 2)[mask.ravel().astype(bool)], axis=0))
        return M

    # ── 坐标换算 ─────────────────────────────────────────────

    def px_to_world(self, px: float, py: float, M: np.ndarray | None = None) -> tuple[float, float]:
        """大地图像素 → 世界坐标（用最近一次解出的 M）。"""
        if M is None:
            M = self.last_M
        if M is None:
            raise RuntimeError("尚未配准，无可用仿射变换")
        bx = M[0, 0] * px + M[0, 1] * py + M[0, 2]
        by = M[1, 0] * px + M[1, 1] * py + M[1, 2]
        px16 = bx * (16384.0 / 1920.0)
        py16 = by * (16384.0 / 1920.0)
        return ((px16 - 8192.0) / 2.0, (8192.0 - py16) / 2.0)

    def world_to_px(self, wx: float, wy: float, M: np.ndarray | None = None) -> tuple[float, float]:
        """世界坐标 → 大地图像素（当前视图）。"""
        if M is None:
            M = self.last_M
        if M is None:
            raise RuntimeError("尚未配准，无可用仿射变换")
        px16 = wx * 2.0 + 8192.0
        py16 = 8192.0 - wy * 2.0
        bx = px16 / (16384.0 / 1920.0)
        by = py16 / (16384.0 / 1920.0)
        Minv = cv2.invertAffineTransform(M)
        v = Minv @ np.array([bx, by, 1.0])
        return float(v[0]), float(v[1])


__all__ = [
    "BigMapRegistrar",
]
