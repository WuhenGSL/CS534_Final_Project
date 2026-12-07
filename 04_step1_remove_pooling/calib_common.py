"""Longitudinal calibration round: geometry, ROI sampling, correction heads (C1, C2), metrics.

Frames. All correction maths is in metres in the *input aerial image* frame: origin = image centre,
x = image right, y = image down. GeoFlow's normalised coordinates q in [-1,1]^2 map to metres as q * 20
(shift range 20 m = P_lon * meter_per_pixel). In the KITTI pipeline the aerial is rotated so the heading prior
points along +x, then the residual rotation theta (ground truth, not available at inference) is applied; at
theta = 0 the official error definition gives longitudinal = |ex|. Hence the nominal forward direction is
u = (1, 0) and the lateral direction v = (0, 1); theta is used only for evaluation.
Continuous pixel of a metric point: x_px = img/2 + X / mpp (camera pixel = img/2 + gx * P, verified earlier against
data.py's PIL shift + rotate). Feature cell i of a stride-A map has its centre at pixel index A*i + B, i.e. continuous
A*i + B + 0.5, with (A, B) from the conv strides / paddings (analytic, `conv_grid_origin`).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

U = (1.0, 0.0)
V = (0.0, 1.0)
M_PER_NORM = 20.0
T_STEPS = torch.arange(-24, 25, 2, dtype=torch.float32)     # 25 positions along u
S_STEPS = torch.arange(-8, 9, 2, dtype=torch.float32)       # 9 positions along v


# ------------------------------------------------------------------ backbone geometry
def stride16_index(ext) -> int:
    red = list(ext.feature_info.reduction())
    assert 16 in red, red
    return red.index(16)


def conv_grid_origin(ext, feat_idx: int):
    """Analytic map pixel_index = A * cell_index + B for feature `feat_idx` of a timm features_only CNN, composed
    over every Conv2d up to that feature's module (static symmetric padding required)."""
    mod_name = ext.feature_info.module_name()[feat_idx]
    convs = [(n, m) for n, m in ext.named_modules() if isinstance(m, nn.Conv2d)]
    last = max(i for i, (n, _) in enumerate(convs) if n == mod_name or n.startswith(mod_name + "."))
    A, B = 1.0, 0.0
    used = []
    for n, m in convs[: last + 1]:
        k, s, p, d = m.kernel_size[0], m.stride[0], m.padding, m.dilation[0]
        assert isinstance(p, tuple) and type(m) is nn.Conv2d, f"dynamic / same padding in {n}: {type(m)} {p}"
        if k == 1 and s == 1:
            continue
        c = (k - 1) / 2 * d - p[0]
        A, B = A * s, A * c + B
        used.append((n, k, s, p[0]))
    return {"A": A, "B": B, "module": mod_name, "strided_convs": used}


def metres_to_feat_grid(X, Y, mpp, img, A, B, Hf, Wf):
    """Metric points -> grid_sample coordinates (align_corners=False) + validity (inside the input image)."""
    xp = img / 2 + X / mpp
    yp = img / 2 + Y / mpp
    valid = (xp >= 0) & (xp <= img) & (yp >= 0) & (yp <= img)
    ix = (xp - 0.5 - B) / A
    iy = (yp - 0.5 - B) / A
    gx = (2 * ix + 1) / Wf - 1
    gy = (2 * iy + 1) / Hf - 1
    return torch.stack((gx, gy), -1), valid


def sample_roi(feat, c_m, mpp, img, A, B):
    """feat (B,C,Hf,Wf); c_m (B,2) metres -> roi (B,C,25,9) [rows = t along u, cols = s along v], valid (B,25,9)."""
    Bn = c_m.shape[0]
    t = T_STEPS.to(c_m.device).view(1, -1, 1); s = S_STEPS.to(c_m.device).view(1, 1, -1)
    X = c_m[:, 0].view(-1, 1, 1) + t * U[0] + s * V[0]
    Y = c_m[:, 1].view(-1, 1, 1) + t * U[1] + s * V[1]
    grid, valid = metres_to_feat_grid(X, Y, mpp, img, A, B, feat.shape[2], feat.shape[3])
    roi = F.grid_sample(feat.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=False)
    return roi * valid.unsqueeze(1).to(roi.dtype), valid


def sincos2d(a, b, dim=64):
    """Fixed 2-D sin/cos encoding of continuous coordinates a, b (same shape, ~[-1,1]) -> (..., dim)."""
    n = dim // 4
    om = math.pi / 2 * (2.0 ** torch.linspace(0, 5, n, device=a.device))
    pa, pb = a.unsqueeze(-1) * om, b.unsqueeze(-1) * om
    return torch.cat((pa.sin(), pa.cos(), pb.sin(), pb.cos()), -1)


# ------------------------------------------------------------------ heads
def _mlp(d_in):
    m = nn.Sequential(nn.Linear(d_in, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
    nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)       # starts exactly at the original centre
    return m


class C1Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _mlp(130)

    def forward(self, f_vis, a16, g16, c_m, geom):
        z = self.mlp(torch.cat((f_vis, c_m / M_PER_NORM), 1))
        return 20 * torch.tanh(z.float().squeeze(1)), torch.ones(c_m.shape[0], device=c_m.device)


class C2Head(nn.Module):
    def __init__(self, c_sat, c_grd, d=64):
        super().__init__()
        self.sat_in = nn.Sequential(nn.Conv2d(c_sat, d, 1), nn.GroupNorm(8, d), nn.GELU())
        self.grd_in = nn.Sequential(nn.Conv2d(c_grd, d, 1), nn.GroupNorm(8, d), nn.GELU())
        self.ln_q, self.ln_g = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mha = nn.MultiheadAttention(d, 4, dropout=0.0, batch_first=True)
        self.conv = nn.Sequential(nn.Conv2d(d + 1, d, 3, padding=1), nn.GELU())
        self.mlp = _mlp(d * 39 + 39 + 128 + 2)                          # 2496 + 39 + 128 + 2 = 2665
        tt, ss = torch.meshgrid(T_STEPS / 24, S_STEPS / 8, indexing="ij")
        self.register_buffer("pe_roi", sincos2d(tt.flatten(), ss.flatten(), d), persistent=False)       # (225,64)
        gr, gc = torch.meshgrid(torch.linspace(-1, 1, 4), torch.linspace(-1, 1, 32), indexing="ij")
        self.register_buffer("pe_grd", sincos2d(gr.flatten(), gc.flatten(), d), persistent=False)      # (128,64)

    def ground_tokens(self, g16):
        G = F.adaptive_avg_pool2d(self.grd_in(g16), (4, 32))                # keeps left -> right order
        return G.flatten(2).transpose(1, 2) + self.pe_grd

    def local(self, a16, g16, c_m, geom):
        """Local cross-view readout at centre c: (B,2496) features, (B,39) pooled validity, (B,25,9) validity.
        c is used only to place the ROI (geometry), never as a numeric feature."""
        Bn = c_m.shape[0]
        roi, valid = sample_roi(self.sat_in(a16), c_m, geom["mpp"], geom["img"], geom["A"], geom["B"])
        Q = roi.flatten(2).transpose(1, 2) + self.pe_roi                    # (B,225,64), row-major (t, s)
        G = self.ground_tokens(g16)
        Uq = Q + self.mha(self.ln_q(Q), self.ln_g(G), self.ln_g(G), need_weights=False)[0]
        vm = valid.flatten(1).unsqueeze(-1).to(Uq.dtype)
        Uq = (Uq * vm).transpose(1, 2).reshape(Bn, -1, roi.shape[2], roi.shape[3])
        x = self.conv(torch.cat((Uq, valid.unsqueeze(1).to(Uq.dtype)), 1))
        x = F.adaptive_avg_pool2d(x, (13, 3)).flatten(1)
        mrate = F.adaptive_avg_pool2d(valid.unsqueeze(1).float(), (13, 3)).flatten(1).to(x.dtype)
        return x, mrate, valid

    @staticmethod
    def _finish(z, valid):
        delta = 20 * torch.tanh(z.float().squeeze(1))
        any_valid = valid.flatten(1).any(1)
        return torch.where(any_valid, delta, torch.zeros_like(delta)), valid.flatten(1).float().mean(1)

    def forward(self, f_vis, a16, g16, c_m, geom):
        x, mrate, valid = self.local(a16, g16, c_m, geom)
        z = self.mlp(torch.cat((x, mrate, f_vis.to(x.dtype), (c_m / M_PER_NORM).to(x.dtype)), 1))
        return self._finish(z, valid)


class C3Head(C2Head):
    """C2 local computation; final MLP sees only concat(local_2496, mask_39) = 2535 dims (no f_vis, no c/20)."""

    def __init__(self, c_sat, c_grd, d=64):
        super().__init__(c_sat, c_grd, d)
        self.mlp = _mlp(d * 39 + 39)

    def forward(self, f_vis, a16, g16, c_m, geom):      # f_vis accepted for interface compatibility, never read
        x, mrate, valid = self.local(a16, g16, c_m, geom)
        return self._finish(self.mlp(torch.cat((x, mrate), 1)), valid)


def c3_from_untrained_c2(c3, C, seed=42):
    """Initialise C3 from an UNTRAINED C2 built with round-1 code and seed 42 in an isolated RNG context:
    same-shape params copied; first MLP weight = old[:, :2535]; final layer stays zero."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        ref = C2Head(C, C)
    sd_ref, sd = ref.state_dict(), c3.state_dict()
    copied, sliced = [], []
    for k, v in sd.items():
        if k == "mlp.0.weight":
            sd[k] = sd_ref[k][:, : v.shape[1]].clone(); sliced.append(k)
        elif k in sd_ref and sd_ref[k].shape == v.shape:
            sd[k] = sd_ref[k].clone(); copied.append(k)
    c3.load_state_dict(sd)
    assert torch.count_nonzero(c3.mlp[-1].weight) == 0 and torch.count_nonzero(c3.mlp[-1].bias) == 0
    summary = {k: {"shape": list(v.shape), "mean": float(v.float().mean()), "std": float(v.float().std()) if v.numel() > 1 else 0.0}
               for k, v in sd_ref.items()}
    return ref, {"copied": copied, "sliced": sliced, "ref_c2_param_summary": summary,
                 "ref_c2_params": sum(p.numel() for p in ref.parameters())}


def predict(head, f_vis, a16, g16, p0_m, geom, scale=1.0):
    """Deployment interface: only frozen features and the GeoFlow prediction p0 (metres). No labels."""
    delta, vrate = head(f_vis, a16, g16, p0_m, geom)
    delta = delta.float() * scale
    u = torch.tensor(U, device=p0_m.device)
    return p0_m + delta.unsqueeze(1) * u, delta, vrate


# ------------------------------------------------------------------ metrics (official definition, metres)
def official_errors(pred_m, gt_m, theta_norm, rot_deg=10.0):
    """numpy (N,2) metres; same as kitti engine.evaluate_localization: yaw = theta * rotation_range."""
    ex, ey = pred_m[:, 0] - gt_m[:, 0], pred_m[:, 1] - gt_m[:, 1]
    yaw = np.deg2rad(theta_norm * rot_deg); c, s = np.cos(-yaw), np.sin(-yaw)
    lon = np.abs(ex * c - ey * s); lat = np.abs(ex * s + ey * c)
    return np.sqrt(ex ** 2 + ey ** 2), lat, lon


def metric_block(tot, lat, lon):
    r = lambda x, k: float((x <= k).mean() * 100)
    return {"lon_r1": r(lon, 1), "lon_r3": r(lon, 3), "lon_r5": r(lon, 5), "lon_mae": float(lon.mean()),
            "lon_median": float(np.median(lon)), "lon_p90": float(np.percentile(lon, 90)),
            "lat_r1": r(lat, 1), "lat_r5": r(lat, 5), "lat_mae": float(lat.mean()),
            "mean": float(tot.mean()), "median": float(np.median(tot)), "r1": r(tot, 1), "r5": r(tot, 5),
            "p90": float(np.percentile(tot, 90)), "n": int(len(tot))}
