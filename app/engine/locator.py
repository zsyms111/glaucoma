"""视盘粗定位器：笛卡尔坐标 VM-UNet（本团队 PSTF-Net 研究中的对照基线模型）。

它不需要中心点提示，因此其预测不会被"点击点"带偏；用作 PSTF-Net 的极点来源，
并与医生点击相互校验（见 segmenter.choose_centre）。
"""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy import ndimage

from pstf.mamba_unet import build_mamba_unet


class DiscLocator:
    def __init__(self, ckpt_path, device="cpu"):
        self.device = torch.device(device)
        self.model = build_mamba_unet(num_classes=3, image_size=256, model_size="small")
        sd = torch.load(str(ckpt_path), map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def locate(self, x: torch.Tensor):
        """x: (1,3,256,256) 预处理后的图。

        返回 {"centre": 最大连通域质心@256, "area": 像素数, "mask": 全部视盘候选区域(bool@256),
              "n_regions": 候选区域个数, "ms": 耗时}；完全未检出视盘时返回 None。"""
        t0 = time.perf_counter()
        pred = self.model(x.to(self.device)).argmax(1)[0]
        disc = (pred >= 1).cpu().numpy()
        lab, n = ndimage.label(disc)
        if n == 0:
            return None
        sizes = ndimage.sum(disc, lab, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1          # 极点取最大连通域，去掉零星伪影
        ys, xs = np.nonzero(lab == k)
        return {"centre": (float(xs.mean()), float(ys.mean())), "area": int(sizes[k - 1]),
                "mask": disc, "n_regions": int(n), "ms": (time.perf_counter() - t0) * 1000}

    @staticmethod
    def sees_disc_near(loc: dict, pt: tuple, margin: int = 6) -> bool:
        """定位器是否在 pt（@256）附近 margin 像素内也预测到了视盘。"""
        m = loc["mask"]
        x, y = int(round(pt[0])), int(round(pt[1]))
        y0, y1 = max(y - margin, 0), min(y + margin + 1, m.shape[0])
        x0, x1 = max(x - margin, 0), min(x + margin + 1, m.shape[1])
        return bool(m[y0:y1, x0:x1].any())
