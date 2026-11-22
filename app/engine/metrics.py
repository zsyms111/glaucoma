"""由分割结果计算青光眼相关的形态学指标（全部是确定性计算，供智能体引用）。

指标：
  * 垂直/水平杯盘比 vCDR / hCDR（杯、盘在垂直/水平方向的最大径之比）
  * 面积杯盘比 aCDR
  * 四象限（下 I / 上 S / 鼻 N / 颞 T）盘沿宽度，按视盘半径归一化
  * ISNT 规则是否满足（正常眼盘沿通常 I ≥ S ≥ N ≥ T）
  * 分割质量自检（连通域个数、视杯是否包含于视盘）
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage


def _extent(mask: np.ndarray, axis: int) -> int:
    idx = np.nonzero(mask.any(axis=axis))[0]
    return int(idx[-1] - idx[0] + 1) if idx.size else 0


def _radial_profile(mask: np.ndarray, cx: float, cy: float, angles: np.ndarray, r_max: float) -> np.ndarray:
    """沿各方向从中心向外找掩膜的最外边界半径（像素）。"""
    H, W = mask.shape
    rs = np.arange(0, r_max, 0.5)
    out = np.zeros(len(angles), dtype=np.float32)
    for i, a in enumerate(angles):
        xs = np.clip(np.round(cx + rs * math.cos(a)).astype(int), 0, W - 1)
        ys = np.clip(np.round(cy + rs * math.sin(a)).astype(int), 0, H - 1)
        hit = np.nonzero(mask[ys, xs])[0]
        out[i] = rs[hit[-1]] if hit.size else 0.0
    return out


def compute_metrics(label_map: np.ndarray) -> dict:
    disc = label_map >= 1
    cup = label_map == 2
    disc_area, cup_area = int(disc.sum()), int(cup.sum())
    if disc_area < 50:
        return {"ok": False, "reason": "未检测到有效视盘区域，请确认点击位置是否在视盘上，或图像是否为眼底彩照"}

    H, W = label_map.shape
    ys, xs = np.nonzero(disc)
    cx, cy = float(xs.mean()), float(ys.mean())

    d_v, d_h = _extent(disc, axis=1), _extent(disc, axis=0)
    c_v, c_h = _extent(cup, axis=1), _extent(cup, axis=0)
    vcdr = c_v / d_v if d_v else 0.0
    hcdr = c_h / d_h if d_h else 0.0
    acdr = cup_area / disc_area

    # 眼别推断：以视盘为中心的图像无法判断；以黄斑为中心的常规眼底照，视盘偏右 => 右眼
    offset = (cx - W / 2) / W
    if offset > 0.08:
        eye, nasal_dir = "右眼(推断)", 0.0          # 鼻侧指向图像右侧
    elif offset < -0.08:
        eye, nasal_dir = "左眼(推断)", math.pi      # 鼻侧指向图像左侧
    else:
        eye, nasal_dir = "无法推断", None

    r_disc_mean = math.sqrt(disc_area / math.pi)
    angles = np.linspace(0, 2 * math.pi, 360, endpoint=False)
    rd = _radial_profile(disc, cx, cy, angles, r_disc_mean * 3)
    rc = _radial_profile(cup, cx, cy, angles, r_disc_mean * 3)
    rim = np.clip(rd - rc, 0, None) / max(r_disc_mean, 1e-6)

    def sector(center_angle):
        d = np.abs((angles - center_angle + math.pi) % (2 * math.pi) - math.pi)
        return float(rim[d <= math.pi / 4].mean())

    # 图像坐标 y 向下，所以"下方(I)"是 +pi/2
    rim_I, rim_S = sector(math.pi / 2), sector(-math.pi / 2)
    if nasal_dir is not None:
        rim_N, rim_T = sector(nasal_dir), sector(nasal_dir + math.pi)
        isnt_ok = bool(rim_I >= rim_S >= rim_N >= rim_T)
        # 具体哪一对顺序被破坏（颞侧最薄本身是正常的，不能当作"不满足"的理由）
        seq = [("下方I", rim_I), ("上方S", rim_S), ("鼻侧N", rim_N), ("颞侧T", rim_T)]
        isnt_violations = [f"{a}({round(va, 3)}) < {b}({round(vb, 3)})"
                           for (a, va), (b, vb) in zip(seq, seq[1:]) if va < vb]
        # 每一对违反里前者"比应有的窄"，界面据此标红（而不是标最薄的象限——颞侧最薄是正常的）
        isnt_too_thin = list(dict.fromkeys(a[-1] for (a, va), (b, vb) in zip(seq, seq[1:]) if va < vb))
        weakest = min({"下方I": rim_I, "上方S": rim_S, "鼻侧N": rim_N, "颞侧T": rim_T}.items(),
                      key=lambda kv: kv[1])[0]
    else:
        rim_N = rim_T = None
        isnt_ok = None
        weakest = None
        isnt_violations = []
        isnt_too_thin = []

    n_disc_cc = int(ndimage.label(disc)[1])
    n_cup_cc = int(ndimage.label(cup)[1])
    quality = []
    if n_disc_cc > 1:
        quality.append(f"视盘存在 {n_disc_cc} 个连通区域（可能有伪影）")
    if n_cup_cc > 1:
        quality.append(f"视杯存在 {n_cup_cc} 个连通区域")
    if cup_area == 0:
        quality.append("未分割出视杯")

    r3 = lambda v: None if v is None else round(float(v), 3)  # noqa: E731
    return {
        "ok": True,
        "vCDR": r3(vcdr), "hCDR": r3(hcdr), "aCDR": r3(acdr),
        "disc_area_px": disc_area, "cup_area_px": cup_area,
        "disc_diameter_px": {"vertical": d_v, "horizontal": d_h},
        "cup_diameter_px": {"vertical": c_v, "horizontal": c_h},
        "rim_width_ratio": {"I": r3(rim_I), "S": r3(rim_S), "N": r3(rim_N), "T": r3(rim_T)},
        "isnt_rule_satisfied": isnt_ok,
        "isnt_violations": isnt_violations,
        "isnt_too_thin": isnt_too_thin,
        "thinnest_rim_sector": weakest,
        "min_rim_ratio": r3(float(rim.min())),
        "eye_laterality": eye,
        "disc_centre_px": [round(cx, 1), round(cy, 1)],
        "disc_radius_px": round(r_disc_mean, 1),
        "nasal_angle_deg": None if nasal_dir is None else round(math.degrees(nasal_dir)),
        "quality_warnings": quality,
    }
