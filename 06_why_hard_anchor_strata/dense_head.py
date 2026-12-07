"""D1 dense (heatmap) localisation head, labels, decoding, and the GeoFlow wrapper used by every D1 arm.

Grid: aerial stride-16 map (EfficientNet-B0 feature_info reduction 16 = blocks.4, 112 ch, 32x32 for 512 px).
Cell i centre (pixel index) = A*i + B with (A, B) from calib_common.conv_grid_origin (analytic: A = 16, B = 0, i.e.
continuous pixel 16 i + 0.5; NOTE the D1 prompt guessed 16 i + 8 -- we use the derived value, as the prompt instructs).
Metres (input-aerial frame, x right = nominal forward u, y down = v): X = (A*i + B + 0.5 - 256) * mpp.
Valid cells: the GT is NOT always inside +-20 m (the +-20 m shift is applied before the +-10 deg rotation, so
|g| can reach 20 (cos 10 + sin 10) = 23.2 m per axis); valid = cell centre within +-(23.2 m + half a cell) on both axes.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from calib_common import conv_grid_origin, sincos2d, stride16_index


class DenseGeom:
    def __init__(self, A, B, mpp, img=512, H=32, W=32, shift_m=20.0, rot_deg=10.0, device="cpu"):
        self.A, self.B, self.mpp, self.img, self.H, self.W = A, B, mpp, img, H, W
        self.cell_m = A * mpp
        self.cx = self.idx_to_m(torch.arange(W, dtype=torch.float32)).to(device)        # (W,) column centres, metres
        self.cy = self.idx_to_m(torch.arange(H, dtype=torch.float32)).to(device)        # (H,) row centres
        r = math.radians(rot_deg)
        self.half_m = shift_m * (math.cos(r) + math.sin(r)) + 0.5 * self.cell_m
        self.valid = (self.cy.abs()[:, None] <= self.half_m) & (self.cx.abs()[None, :] <= self.half_m)   # (H, W)

    def m_to_idx(self, X):
        return (self.img / 2 + X / self.mpp - 0.5 - self.B) / self.A

    def idx_to_m(self, i):
        return (self.A * i + self.B + 0.5 - self.img / 2) * self.mpp

    def labels(self, g_m, sigma=1.0):
        """(B,2) metres -> (B, H*W) Gaussian (sigma in cells) normalised over valid cells."""
        u, v = self.m_to_idx(g_m[:, 0]), self.m_to_idx(g_m[:, 1])
        dev = g_m.device
        vv = torch.arange(self.H, device=dev, dtype=torch.float32).view(1, -1, 1)
        uu = torch.arange(self.W, device=dev, dtype=torch.float32).view(1, 1, -1)
        y = torch.exp(-((uu - u.view(-1, 1, 1)) ** 2 + (vv - v.view(-1, 1, 1)) ** 2) / (2 * sigma ** 2))
        y = y * self.valid.to(dev)
        return (y / y.sum((1, 2), keepdim=True)).flatten(1)


class DenseHead(nn.Module):
    def __init__(self, c_in=112, d=128, heads=4, H=32, W=32, Hg=16, Wg=64):
        super().__init__()
        self.sat_in = nn.Sequential(nn.Conv2d(c_in, d, 1), nn.GroupNorm(8, d), nn.GELU())
        self.grd_in = nn.Sequential(nn.Conv2d(c_in, d, 1), nn.GroupNorm(8, d), nn.GELU())
        r, c = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
        self.register_buffer("pe_sat", sincos2d(r.flatten(), c.flatten(), d), persistent=False)
        r, c = torch.meshgrid(torch.linspace(-1, 1, Hg), torch.linspace(-1, 1, Wg), indexing="ij")
        self.register_buffer("pe_grd", sincos2d(r.flatten(), c.flatten(), d), persistent=False)
        self.col_emb = nn.Parameter(torch.randn(Wg, d) * 0.02)                       # learned azimuth embedding
        self.ln_q, self.ln_kv, self.ln_ff = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.out = nn.Sequential(nn.Conv2d(2 * d, d, 3, padding=1), nn.GELU(), nn.Conv2d(d, 64, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(64, 1, 1))
        self.Wg = Wg

    def forward(self, fa, fg):
        """fa (B,112,32,32), fg (B,112,16,64) -> raw logits (B,32,32) (masking applied by the caller)."""
        Fa = self.sat_in(fa); Fg = self.grd_in(fg)
        B, C, H, W = Fa.shape; Hg, Wg = Fg.shape[2:]
        a = Fa.flatten(2).transpose(1, 2) + self.pe_sat
        g = Fg.flatten(2).transpose(1, 2) + self.pe_grd + self.col_emb.repeat(Hg, 1)   # token k -> column k % Wg
        kv = self.ln_kv(g)
        x = a + self.attn(self.ln_q(a), kv, kv, need_weights=False)[0]
        x = x + self.ffn(self.ln_ff(x))
        Fa2 = x.transpose(1, 2).reshape(B, C, H, W)
        return self.out(torch.cat((Fa, Fa2), 1)).squeeze(1)


def masked(L, geom):
    return L.masked_fill(~geom.valid.to(L.device), float("-inf"))


def dense_loss(L, g_m, geom, tau=1.0, w_reg=0.1):
    Lm = masked(L, geom).flatten(1).float()
    logp = F.log_softmax(Lm / tau, 1); y = geom.labels(g_m.float())
    ce = -torch.where(y > 0, y * logp, torch.zeros_like(y)).sum(1).mean()
    p = logp.exp().view(-1, geom.H, geom.W)
    soft = torch.stack(((p.sum(1) * geom.cx.to(p.device)).sum(1), (p.sum(2) * geom.cy.to(p.device)).sum(1)), 1)
    reg = F.smooth_l1_loss(soft, g_m.float(), beta=1.0) / 20.0
    return ce + w_reg * reg, {"ce": float(ce), "reg": float(reg)}, soft


def soft_argmax(L, geom, tau=1.0):
    p = F.softmax(masked(L, geom).flatten(1).float() / tau, 1).view(-1, geom.H, geom.W)
    return torch.stack(((p.sum(1) * geom.cx.to(p.device)).sum(1), (p.sum(2) * geom.cy.to(p.device)).sum(1)), 1)


@torch.no_grad()
def decode(L, geom, tau=0.5, win=2):
    """Main: hard-argmax cell + soft-argmax offset in the 5x5 window (tau 0.5). Also hard-only, full-grid soft,
    along-u std of softmax(L/tau), multi-modality flag (2nd local max >= 0.5 x 1st and >= 3 cells apart)."""
    Lm = masked(L, geom).float(); B, H, W = Lm.shape; dev = L.device
    cx, cy = geom.cx.to(dev), geom.cy.to(dev)
    p = F.softmax(Lm.flatten(1) / tau, 1).view(B, H, W)
    am = Lm.flatten(1).argmax(1); r0, c0 = am // W, am % W
    hard = torch.stack((cx[c0], cy[r0]), 1)
    rr = torch.arange(H, device=dev).view(1, H, 1); cc = torch.arange(W, device=dev).view(1, 1, W)
    wmask = ((rr - r0.view(-1, 1, 1)).abs() <= win) & ((cc - c0.view(-1, 1, 1)).abs() <= win)
    pw = F.softmax(Lm.masked_fill(~wmask, float("-inf")).flatten(1) / tau, 1).view(B, H, W)
    main = torch.stack(((pw.sum(1) * cx).sum(1), (pw.sum(2) * cy).sum(1)), 1)
    full = torch.stack(((p.sum(1) * cx).sum(1), (p.sum(2) * cy).sum(1)), 1)
    mx = p.sum(1); mu = (mx * cx).sum(1); std_u = torch.sqrt(((mx * (cx - mu[:, None]) ** 2).sum(1)).clamp_min(0))
    loc = (p == F.max_pool2d(p.unsqueeze(1), 3, 1, 1).squeeze(1)) & (p > 0)
    vals = torch.where(loc, p, torch.zeros_like(p)).flatten(1)
    top = vals.topk(2, 1)
    i1, i2 = top.indices[:, 0], top.indices[:, 1]
    dist = torch.sqrt(((i1 // W - i2 // W).float()) ** 2 + ((i1 % W - i2 % W).float()) ** 2)
    multi = (top.values[:, 1] >= 0.5 * top.values[:, 0]) & (dist >= 3)
    return {"main": main, "hard": hard, "soft_full": full, "std_u": std_u, "multimodal": multi}


class GeoFlowD(nn.Module):
    """Official GeoFlowKITTI (unchanged module) + optional dense head reading the same backbone forward."""

    def __init__(self, base, dense: bool, mpp: float):
        super().__init__()
        self.base = base
        self.i16 = stride16_index(base.sat_extractor)
        g = conv_grid_origin(base.sat_extractor, self.i16)
        self.grid_origin = g
        self.geom = DenseGeom(g["A"], g["B"], mpp)
        self.head = DenseHead(c_in=base.sat_extractor.feature_info.channels()[self.i16]) if dense else None

    def maps(self, sat, grd):
        return self.base.sat_extractor(sat), self.base.grd_extractor(grd)

    def fvis(self, fs, fg):
        m = self.base
        s = m.sat_pos_embed(m.sat_proj(fs[-1])).flatten(2).permute(0, 2, 1)
        g = m.grd_pos_embed(m.grd_proj(fg[-1])).flatten(2).permute(0, 2, 1)
        fused, _ = m.cross_attention(query=g, key=s, value=s)
        return m.global_pool(fused.permute(0, 2, 1)).squeeze(-1)

    def logits(self, fs, fg):
        return self.head(fs[self.i16], fg[self.i16])
