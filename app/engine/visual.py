"""分割结果可视化 + 视盘候选位置粗定位。"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

DISC_COLOR = (46, 204, 113)
CUP_COLOR = (52, 152, 219)


def _edge(mask: np.ndarray, width: int) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, iterations=max(width, 1))


def overlay(image: Image.Image, label_map: np.ndarray, click=None, centre=None) -> Image.Image:
    img = image.convert("RGB").copy()
    arr = np.asarray(img).copy()
    w = max(2, round(min(img.size) / 400))
    arr[_edge(label_map >= 1, w)] = DISC_COLOR
    arr[_edge(label_map == 2, w)] = CUP_COLOR
    out = Image.fromarray(arr)
    d = ImageDraw.Draw(out)
    r = max(6, round(min(img.size) / 90))
    if click is not None:
        x, y = click
        d.line([(x - r, y), (x + r, y)], fill=(231, 76, 60), width=w)
        d.line([(x, y - r), (x, y + r)], fill=(231, 76, 60), width=w)
    if centre is not None:
        x, y = centre
        d.ellipse([x - w * 2, y - w * 2, x + w * 2, y + w * 2], fill=(241, 196, 15))
    return out


def crop_disc(image: Image.Image, label_map: np.ndarray, scale: float = 1.8) -> Image.Image:
    ys, xs = np.nonzero(label_map >= 1)
    if ys.size == 0:
        return image
    cx, cy = xs.mean(), ys.mean()
    half = max(xs.ptp(), ys.ptp()) * scale / 2 + 10
    box = (int(max(cx - half, 0)), int(max(cy - half, 0)),
           int(min(cx + half, image.width)), int(min(cy + half, image.height)))
    return image.crop(box)


def to_data_url(image: Image.Image, fmt: str = "JPEG", max_side: int = 1024) -> str:
    im = image.convert("RGB")
    if max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=90)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def suggest_disc_centre(image: Image.Image) -> tuple:
    """视盘通常是眼底图中最亮的圆形区域：对亮度做大尺度模糊后取最大值，作为"建议点击位置"。
    这是启发式建议，必须由医生在界面上确认或修改。"""
    small = image.convert("RGB")
    s = 512 / max(small.size)
    small = small.resize((max(1, round(small.width * s)), max(1, round(small.height * s))))
    arr = np.asarray(small).astype(np.float32)
    lum = 0.5 * arr[..., 0] + 0.5 * arr[..., 1]           # 红+绿通道，视盘对比明显
    fov = arr.sum(-1) > 30                                 # 去掉黑色边框
    lum[~fov] = 0
    blur = np.asarray(Image.fromarray(lum.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=12)),
                      dtype=np.float32)
    y, x = np.unravel_index(int(blur.argmax()), blur.shape)
    return float(x / s), float(y / s)


def mask_layer(label_map: np.ndarray, which: str, max_side: int = 1600) -> str:
    """把视盘/视杯的轮廓与半透明填充画成透明 PNG（data URL），前端作为可开关的图层叠加。"""
    mask = (label_map >= 1) if which == "disc" else (label_map == 2)
    color = DISC_COLOR if which == "disc" else CUP_COLOR
    H, W = mask.shape
    s = min(1.0, max_side / max(H, W))
    if s < 1.0:
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (round(W * s), round(H * s)), Image.NEAREST)) > 0
    rgba = np.zeros(mask.shape + (4,), np.uint8)
    rgba[mask] = color + (55,)
    rgba[_edge(mask, max(2, round(min(mask.shape) / 350)))] = color + (255,)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def image_quality(image: Image.Image) -> dict:
    """基层筛查的第一步：判断图像能否用于分析（亮度 / 清晰度 / 眼底视野占比 / 是否像眼底彩照）。"""
    small = image.convert("RGB")
    s = 512 / max(small.size)
    small = small.resize((max(1, round(small.width * s)), max(1, round(small.height * s))))
    arr = np.asarray(small).astype(np.float32)
    fov = arr.sum(-1) > 45
    fov_ratio = float(fov.mean())
    issues = []
    if fov_ratio < 0.2:
        return {"ok": False, "fov_ratio": round(fov_ratio, 3), "brightness": None, "sharpness": None,
                "issues": ["图像大部分为黑色，未检测到眼底视野"]}
    r, g, b = (arr[..., i][fov].mean() for i in range(3))
    brightness = float(0.299 * r + 0.587 * g + 0.114 * b)
    lap = ndimage.laplace(ndimage.gaussian_filter(arr[..., 1], 1.0))
    sharp = float(lap[ndimage.binary_erosion(fov, iterations=8)].var())
    if not (r > g > b * 0.9):
        issues.append("颜色分布不像眼底彩照（红色通道应占主导），请确认图像类型")
    if brightness < QUALITY["dark"]:
        issues.append("图像偏暗，视杯边界可能难以辨认")
    elif brightness > QUALITY["bright"]:
        issues.append("图像过曝，视杯边界可能难以辨认")
    if sharp < QUALITY["blur"]:
        issues.append("图像较模糊（可能对焦不佳或屈光间质混浊）")
    return {"ok": not issues, "fov_ratio": round(fov_ratio, 3), "brightness": round(brightness, 1),
            "sharpness": round(sharp, 2), "issues": issues}


QUALITY = {"dark": 35.0, "bright": 200.0, "blur": 1.0}
# 标定（tools/calib_quality.py，REFUGE 验证集 50 张）：亮度 81.7–141.2；清晰度正常 2.19–10.37，
# 高斯模糊 r=6 后 0.13–0.35 → 模糊阈值取 1.0
