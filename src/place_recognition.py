# -*- coding: utf-8 -*-
"""Place recognition for revisits: DINOv2-B + SALAD descriptors, loaded through the VGGT-Long repository
(set the environment variable VGGT_LONG_ROOT to its folder; the weights are expected in <root>/weights),
searched with a plain dot product so faiss is not needed."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

VGGT_LONG = os.path.expanduser(os.environ.get("VGGT_LONG_ROOT", "repos/VGGT-Long"))


class LoopDetector:
    def __init__(self, device="cuda", sim_thr=0.7, min_gap=150, top_k=2, root=VGGT_LONG):
        self.device, self.sim_thr, self.min_gap, self.top_k = device, sim_thr, min_gap, top_k
        cwd = os.getcwd()
        sys.path.insert(0, root)
        try:
            os.chdir(root)                       # the DINOv2 loader inside uses a relative path
            from LoopModels.vpr_model import VPRModel
            w = os.path.join(root, "weights")
            model = VPRModel(backbone_arch="dinov2_vitb14",
                             backbone_config={"num_trainable_blocks": 4, "return_token": True, "norm_layer": True},
                             agg_arch="SALAD",
                             agg_config={"num_channels": 768, "num_clusters": 64, "cluster_dim": 128, "token_dim": 256},
                             vggt_long_config={"Weights": {"SALAD": os.path.join(w, "dino_salad.ckpt"),
                                                           "DNIO": os.path.join(w, "dinov2_vitb14_pretrain.pth")}})
            model.load_state_dict(torch.load(os.path.join(w, "dino_salad.ckpt"), map_location="cpu"))
        finally:
            os.chdir(cwd)
            sys.path.remove(root)
        self.model = model.eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.desc, self.ids = [], []

    @torch.no_grad()
    def describe(self, img01):
        """img01: (3, H, W) tensor in [0, 1]. Returns a unit-norm descriptor (numpy)."""
        x = F.interpolate(img01[None].to(self.device).float(), size=(336, 336), mode="bilinear", align_corners=False)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=str(self.device).startswith("cuda")):
            d = self.model((x - self.mean) / self.std)
        d = d.float().cpu().numpy()[0]
        return d / (np.linalg.norm(d) + 1e-12)

    def query(self, frame, d):
        """Stored frames at least min_gap older than `frame`, most similar first: [(frame, score), ...]."""
        if not self.ids:
            return []
        ids = np.array(self.ids)
        sc = np.stack(self.desc) @ d
        ok = (frame - ids >= self.min_gap) & (sc > self.sim_thr)
        order = np.argsort(-sc[ok])
        out, picked = [], []
        for i in order:                           # keep the picks apart from each other
            fi = int(ids[ok][i])
            if all(abs(fi - p) > 20 for p in picked):
                out.append((fi, float(sc[ok][i]))); picked.append(fi)
            if len(out) >= self.top_k:
                break
        return out

    def add(self, frame, d):
        self.desc.append(d); self.ids.append(frame)
