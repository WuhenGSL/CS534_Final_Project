"""G0 / G1 / G2 variants for the readout + candidate-matching round.

All variants are the official kitti.models.GeoFlowKITTI, built and loaded first, then extended:
  G0: unchanged.
  G1: f = f0 + W concat(f1..f4), f0 = official global average of the cross-attention output T (B, Hg*Wg, 128);
      f_k = mean of T over height and the k-th contiguous quarter of the width (left -> right);
      W = Linear(512, 128, bias=False), zero init (65,536 params) -> G1 == G0 at initialisation.
  G2: G1 + auxiliary candidate-position matching branch on the projected features BEFORE positional encoding:
      ground: F_g (B,128,Hg,Wg) -> 4 width-quarter averages -> concat 512 -> Linear(512,128,bias=False) -> L2 -> g
      aerial: F_s (B,128,Hs,Ws) -> Conv3x3(no bias) -> GELU -> Conv1x1(no bias) -> per-cell L2 -> a_uv
      logits s_uv = g.a_uv / tau (tau 0.1), spatial softmax over all Hs*Ws cells (FP32).
      The final position still comes from the original (r, theta) heads.
New modules are initialised inside torch.random.fork_rng with their own seed, so the global CPU/CUDA random
streams (data order, q0 sampling, dropout) are identical for G0 / G1 / G2.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from kitti.models import GeoFlowKITTI

N_STRIPS = 4
TAU = 0.1
NEW_PREFIXES = ("g1_readout", "aux_grd", "aux_sat")


def width_strips(x_bhwc: torch.Tensor, n: int = N_STRIPS) -> torch.Tensor:
    """(B,H,W,C) -> (B, n*C): mean over H and each contiguous width quarter, concatenated left -> right."""
    W = x_bhwc.shape[2]
    assert W % n == 0, f"ground width {W} not divisible by {n}"
    w = W // n
    return torch.cat([x_bhwc[:, :, i * w:(i + 1) * w, :].mean(dim=(1, 2)) for i in range(n)], dim=1)


class GeoFlowG(GeoFlowKITTI):
    variant = "G0"

    def encode(self, sat, grd):
        """Returns (f, F_g, F_s): fused vector fed to the heads, projected ground / aerial maps before PE."""
        F_s = self.sat_proj(self.sat_extractor(sat)[-1])
        F_g = self.grd_proj(self.grd_extractor(grd)[-1])
        sat_tokens = self.sat_pos_embed(F_s).flatten(2).permute(0, 2, 1)
        grd_tokens = self.grd_pos_embed(F_g).flatten(2).permute(0, 2, 1)       # index = h * Wg + w
        T, _ = self.cross_attention(query=grd_tokens, key=sat_tokens, value=sat_tokens)
        f0 = self.global_pool(T.permute(0, 2, 1)).squeeze(-1)
        if self.variant == "G0":
            return f0, F_g, F_s
        B, N, C = T.shape
        Hg, Wg = F_g.shape[2], F_g.shape[3]
        assert N == Hg * Wg, (N, Hg, Wg)
        return f0 + self.g1_readout(width_strips(T.reshape(B, Hg, Wg, C))), F_g, F_s

    def aux_logits(self, F_g, F_s):
        """(B, Hs*Ws) candidate logits in FP32."""
        with torch.autocast(device_type="cuda", enabled=False):
            F_g, F_s = F_g.float(), F_s.float()
            g = F.normalize(self.aux_grd(width_strips(F_g.permute(0, 2, 3, 1))), dim=1, eps=1e-6)
            a = F.normalize(self.aux_sat(F_s), dim=1, eps=1e-6)
            return torch.einsum("bc,bchw->bhw", g, a).flatten(1) / TAU

    def forward(self, sat, grd, coord):
        f, _, _ = self.encode(sat, grd)
        return self.decode(f, None, coord)

    @torch.no_grad()
    def extract_features(self, sat, grd):
        self.eval()
        return self.encode(sat, grd)[0], None


def build_g(variant: str, init_state: dict | None = None, d_model: int = 128, new_seed: int = 1234) -> GeoFlowG:
    """Build official model, load `init_state` (official keys) if given, then add the variant's modules."""
    m = GeoFlowKITTI(d_model=d_model, backbone="efficientnet_b0", sat_size=512, pretrained=False)
    if init_state is not None:
        miss, unexp = m.load_state_dict(init_state, strict=False)
        assert not miss, f"missing keys {miss}"
        assert all(k.startswith(NEW_PREFIXES) for k in unexp), f"unexpected keys {unexp}"
    m.__class__ = GeoFlowG
    m.variant = variant
    if variant in ("G1", "G2"):
        m.g1_readout = nn.Linear(N_STRIPS * d_model, d_model, bias=False)
        nn.init.zeros_(m.g1_readout.weight)
    if variant == "G2":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(new_seed)
            m.aux_grd = nn.Linear(N_STRIPS * d_model, d_model, bias=False)
            m.aux_sat = nn.Sequential(nn.Conv2d(d_model, d_model, 3, padding=1, bias=False), nn.GELU(),
                                      nn.Conv2d(d_model, d_model, 1, bias=False))
    if init_state is not None:   # a stage-2 init already holds the new modules
        new = {k: v for k, v in init_state.items() if k.startswith(NEW_PREFIXES)}
        if new:
            miss, unexp = m.load_state_dict(new, strict=False)
            assert not unexp, unexp
    return m


def new_param_names(model) -> list[str]:
    return [n for n, _ in model.named_parameters() if n.startswith(NEW_PREFIXES)]


def rf_offset_px(model, img_size: int = 512, device="cuda") -> dict:
    """Empirical receptive-field centre of interior aerial feature cells (continuous pixel coords, pixel j covers
    [j, j+1)): centroid of |d feature / d input| on a zero (=mean colour) image. Theory for timm efficientnet_b0
    (symmetric padding k//2, 5 stride-2 layers): cell i centre = pixel index 32 i -> continuous 32 i + 0.5."""
    ext = model.sat_extractor
    was = ext.training
    ext.eval()
    x = torch.zeros(1, 3, img_size, img_size, device=device, requires_grad=True)
    fm = ext(x)[-1]
    Hs, Ws = fm.shape[2:]
    stride = img_size / Ws
    offs = []
    for i in range(Hs // 2 - 1, Hs // 2 + 2):
        for j in range(Ws // 2 - 1, Ws // 2 + 2):
            gi, = torch.autograd.grad(fm[0, :, i, j].abs().sum(), x, retain_graph=True)
            w = gi.abs().sum(1)[0]
            yy = torch.arange(img_size, device=device).float() + 0.5
            cy = (w.sum(1) * yy).sum() / w.sum(); cx = (w.sum(0) * yy).sum() / w.sum()
            offs.append(((cy - stride * i).item(), (cx - stride * j).item()))
    ext.train(was)
    o = torch.tensor(offs)
    return {"stride": stride, "grid": [int(Hs), int(Ws)], "offset_y_px": float(o[:, 0].mean()),
            "offset_x_px": float(o[:, 1].mean()), "offset_spread_px": float(o.std(0).max())}


def gt_to_grid(gt: torch.Tensor, P_lon: float, P_lat: float, img_size: int, stride: float, offset: float = 0.5):
    """Normalised GT (x right, y down, [-1,1] = +-20 m) -> continuous aerial-grid coords (u = column, v = row),
    integer u at the receptive-field centre of cell u (continuous pixel = stride * u + offset).
    Camera pixel = (img/2 + gx * P_lon, img/2 + gy * P_lat): verified against data.py's PIL shift + rotate."""
    x = img_size / 2 + gt[:, 0] * P_lon
    y = img_size / 2 + gt[:, 1] * P_lat
    return (x - offset) / stride, (y - offset) / stride


def gaussian_targets(u, v, Hs: int, Ws: int, sigma: float = 1.0):
    """(B,) continuous grid coords -> (B, Hs*Ws) Gaussian soft labels normalised over the full grid."""
    vv = torch.arange(Hs, device=u.device, dtype=torch.float32).view(1, Hs, 1)
    uu = torch.arange(Ws, device=u.device, dtype=torch.float32).view(1, 1, Ws)
    y = torch.exp(-((uu - u.view(-1, 1, 1)) ** 2 + (vv - v.view(-1, 1, 1)) ** 2) / (2 * sigma ** 2)).flatten(1)
    return y / y.sum(1, keepdim=True)


def match_loss(logits, target):
    return -(target * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
