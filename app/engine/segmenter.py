"""PSTF-Net 视盘/视杯分割引擎。

PSTF-Net 以视盘中心为极点做极坐标特征重排，中心越准分割越好。中心来源采用
"AI 定位与医生点击互相校验"：
  * 笛卡尔 VM-UNet 定位器给出不依赖提示的视盘中心；
  * 医生点击与之一致（≤ AGREE_PX）时采用定位器中心，不受点击手抖影响；
  * 不一致或定位失败时以医生点击为准，并用超松弛不动点迭代精修；
最后做 4 向翻转 TTA。各策略的量化对比见 docs/ 下的实验记录。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from pstf import build_polar_mamba_unet

IMAGE_SIZE = 256
NUM_CLASSES = 3            # 0 背景 / 1 视盘盘沿 / 2 视杯
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TTA_MODES = ("none", "hflip", "vflip", "rot180")
AGREE_PX = 12.0           # @256：点击与 AI 定位相距不超过此值视为一致（约为视盘半径）
SELFCHECK_PX = 12.4       # @256：全自动时 AI 定位与亮度启发式相距超过此值 → 疑似定位失败（验证集上选定，见 docs/screen_calib.json）


@dataclass
class SegResult:
    label_map: np.ndarray        # (H0, W0) uint8，原图分辨率
    prob: np.ndarray             # (3, 256, 256) float32，模型分辨率的概率
    centre_click: tuple          # 原图坐标 (x, y)
    centre_used: tuple           # 精修后原图坐标 (x, y)
    refine_steps: int
    elapsed_ms: float            # 定位 + 中心精修 + 分割（含 TTA）总耗时
    decision: dict = None
    tta: bool = True


def _flip(t: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return t
    if mode == "hflip":
        return torch.flip(t, dims=[-1])
    if mode == "vflip":
        return torch.flip(t, dims=[-2])
    if mode == "rot180":
        return torch.flip(t, dims=[-1, -2])
    raise ValueError(mode)


def _flip_centre(c: torch.Tensor, mode: str, size: int) -> torch.Tensor:
    cx, cy = c[..., 0], c[..., 1]
    if mode in ("hflip", "rot180"):
        cx = (size - 1) - cx
    if mode in ("vflip", "rot180"):
        cy = (size - 1) - cy
    return torch.stack([cx, cy], dim=-1)


class PSTFSegmenter:
    def __init__(self, ckpt_path: str | Path, device: str = "cpu", threads: int | None = None,
                 locator=None):
        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.model = build_polar_mamba_unet(
            num_classes=NUM_CLASSES, image_size=IMAGE_SIZE,
            polar_rho=64, polar_theta=128, use_fsf=True, use_aux_centre=False,
        )
        sd = torch.load(str(ckpt_path), map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        msd = self.model.state_dict()
        filtered = {k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}
        missing = set(msd) - set(filtered)
        if missing:
            raise RuntimeError(f"权重与网络不匹配，缺少 {len(missing)} 个参数：{sorted(missing)[:5]}")
        self.model.load_state_dict(filtered, strict=True)
        self.model.to(self.device).eval()
        self.ckpt_name = Path(ckpt_path).name
        self.locator = locator

    # ------------------------------------------------------------------
    @staticmethod
    def preprocess(image: Image.Image) -> torch.Tensor:
        img = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)

    @torch.no_grad()
    def _prob(self, x: torch.Tensor, centre256: tuple, tta: bool) -> torch.Tensor:
        c = torch.tensor([[centre256[0], centre256[1]]], dtype=torch.float32, device=self.device)
        modes = TTA_MODES if tta else ("none",)
        acc = None
        for m in modes:
            out = self.model(_flip(x, m), gt_centres=_flip_centre(c, m, IMAGE_SIZE), centre_source="gt")
            logits = out[0] if isinstance(out, tuple) else out
            p = F.softmax(_flip(logits, m), dim=1)
            acc = p if acc is None else acc + p
        return acc / len(modes)

    @staticmethod
    def _disc_centroid(prob: torch.Tensor):
        disc = (prob.argmax(1)[0] >= 1)
        if int(disc.sum()) < 20:
            return None
        ys, xs = torch.nonzero(disc, as_tuple=True)
        return float(xs.float().mean()), float(ys.float().mean())

    def refine(self, x: torch.Tensor, centre: tuple, max_steps: int = 6, alpha: float = 2.0):
        """超松弛不动点精修：c <- c + alpha*(预测视盘质心 - c)。
        实验（docs/refine_exp.json）表明 alpha=2、6 步在点击偏离 4~12px@256 时最稳。"""
        done = 0
        for _ in range(max_steps):
            nc = self._disc_centroid(self._prob(x, centre, tta=False))
            if nc is None:
                break
            step = (alpha * (nc[0] - centre[0]), alpha * (nc[1] - centre[1]))
            centre = (min(max(centre[0] + step[0], 0.0), IMAGE_SIZE - 1.0),
                      min(max(centre[1] + step[1], 0.0), IMAGE_SIZE - 1.0))
            done += 1
            if (step[0] ** 2 + step[1] ** 2) ** 0.5 < 0.5:
                break
        return centre, done

    def choose_centre(self, x: torch.Tensor, click256=None, fallback256=None, check256=None):
        """AI 定位与医生点击互相校验，返回 (centre256, 决策说明 dict)。
        check256：独立的亮度启发式位置，仅用于医生未点击时的定位自检。"""
        loc = self.locator.locate(x) if self.locator is not None else None
        info = {"locator_centre": None, "agree_px": None}
        if loc is not None:
            info["locator_centre"] = loc["centre"]
        if click256 is not None:
            if loc is not None:
                d = ((loc["centre"][0] - click256[0]) ** 2 + (loc["centre"][1] - click256[1]) ** 2) ** 0.5
                info["agree_px"] = d
                if d <= AGREE_PX:
                    info["decision"] = "医生点击与 AI 定位一致，采用 AI 定位中心"
                    return loc["centre"], info
                # 两者不一致：从点击处精修后，看定位器在精修点附近是否也看到了视盘。
                #   看到了 -> 定位器最大连通域可能找错了亮斑，以医生为准；
                #   没看到 -> 两个独立模型里只有"点击"认为那里有视盘，更可能是点错了，改用 AI 定位。
                c_click, n = self.refine(x, click256)
                info["refine_steps"] = n
                info["warning"] = True
                if self.locator.sees_disc_near(loc, c_click):
                    info["decision"] = "医生点击与 AI 定位相距较远，AI 在点击处也检出视盘，以医生点击为准，请核对"
                    return c_click, info
                info["decision"] = "医生点击处 AI 未检出视盘，已改用 AI 定位中心，请核对点击位置"
                return loc["centre"], info
            else:
                info["decision"] = "AI 定位未找到视盘，以医生点击为准并自动精修"
            c, n = self.refine(x, click256)
            info["refine_steps"] = n
            return c, info
        if loc is not None:
            info["decision"] = "医生未点击，采用 AI 自动定位中心"
            if check256 is not None:
                d = ((loc["centre"][0] - check256[0]) ** 2 + (loc["centre"][1] - check256[1]) ** 2) ** 0.5
                if d > SELFCHECK_PX:
                    info["decision"] = "医生未点击，AI 定位与亮度估计位置不一致，可能定位失败，请在图上点击视盘中心核对"
                    info["warning"] = True
                    info["selfcheck_px"] = d
            return loc["centre"], info
        if fallback256 is None:
            raise ValueError("无法确定视盘中心")
        info["decision"] = "AI 定位失败，采用亮度启发式位置并自动精修，请核对"
        info["warning"] = True
        c, n = self.refine(x, fallback256)
        info["refine_steps"] = n
        return c, info

    def segment(self, image: Image.Image, click_xy=None, fallback_xy=None, tta: bool = True, check_xy=None) -> SegResult:
        """click_xy / fallback_xy / check_xy 为原图像素坐标 (x, y)，可为 None。"""
        t0 = time.perf_counter()
        W0, H0 = image.size
        sx, sy = (IMAGE_SIZE - 1) / max(W0 - 1, 1), (IMAGE_SIZE - 1) / max(H0 - 1, 1)
        to256 = lambda p: None if p is None else (p[0] * sx, p[1] * sy)  # noqa: E731
        x = self.preprocess(image).to(self.device)
        centre, info = self.choose_centre(x, to256(click_xy), to256(fallback_xy), to256(check_xy))
        prob = self._prob(x, centre, tta=tta)

        # 概率上采样回原图分辨率再 argmax，保证边界平滑
        prob_full = F.interpolate(prob, size=(H0, W0), mode="bilinear", align_corners=False)
        label = prob_full.argmax(1)[0].cpu().numpy().astype(np.uint8)
        if info.get("locator_centre") is not None:
            lc = info["locator_centre"]
            info["locator_centre"] = (round(lc[0] / sx, 1), round(lc[1] / sy, 1))
        if info.get("agree_px") is not None:
            info["agree_px"] = round(info["agree_px"] / sx, 1)   # 换算成原图像素
        return SegResult(
            label_map=label,
            prob=prob[0].cpu().numpy(),
            centre_click=None if click_xy is None else (float(click_xy[0]), float(click_xy[1])),
            centre_used=(centre[0] / sx, centre[1] / sy),
            refine_steps=info.get("refine_steps", 0),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            decision=info,
            tta=tta,
        )
