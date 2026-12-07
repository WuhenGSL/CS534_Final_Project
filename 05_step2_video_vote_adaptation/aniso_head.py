"""V1 models: the anisotropic-uncertainty student and the teacher wrappers (best.pth, D1 dense head A1, O1 OSM-only O2).

Student head (agreed design, 2026-11-14):
  * The mean stays GeoFlow's polar mean: mu = exp(mu_r) * normalize(mu_vec) (normalised units, x 20 = metres), exactly the
    official decode() outputs 0 (decoder_r) and 0:2 (decoder_theta) -> IRS q <- q + alpha * mu is unchanged.
  * The two scalar outputs that the official head turns into var (decoder_r row 1, softplus) and kappa (decoder_theta
    row 2, softplus) are re-used, WITHOUT softplus, as log sigma_lon^2 and log sigma_lat^2 in square METRES, along the
    crop axes (x = nominal forward = the system's heading; y = right). Rows re-initialised: weight 0, bias log(3^2), so
    sigma = 3 m for every input at the start. Same layers, same parameter count, same latency as best.pth.
  * Loss: 2-D diagonal Gaussian NLL of the metric displacement target (g - q) * 20 m around mu * 20 m, 4 random starts
    per image (as the official training), optional per-sample weights (pseudo-labels).
The official GeoFlow code is imported, never modified.
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("GEOFLOW_DIR", "/content/GeoFlow"))

M = 20.0
LV_INIT = math.log(3.0 ** 2)
LV_MIN, LV_MAX = math.log(0.05 ** 2), math.log(60.0 ** 2)
HEAD_PREFIXES = ("base.decoder_r.", "base.decoder_theta.", "base.coord_proj.")


def _mpp():
    from kitti.utils import get_meter_per_pixel
    return float(get_meter_per_pixel(scale=1))


def new_base():
    from kitti.models import GeoFlowKITTI
    return GeoFlowKITTI(d_model=128, backbone="efficientnet_b0", sat_size=512, pretrained=False)


def state_of(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)   # our own checkpoints (trusted)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    return sd, (ck.get("epoch") if isinstance(ck, dict) else None)


class V1Net(nn.Module):
    """GeoFlowD-style wrapper (base = official GeoFlowKITTI) with the polar-mean / anisotropic-variance decode.
    kind: 'aniso' (student) | 'orig' (official head; best.pth, fallback student)."""

    def __init__(self, base, kind="aniso"):
        super().__init__()
        from dense_head import GeoFlowD
        self.g = GeoFlowD(base, False, _mpp())      # reuse maps() / fvis() (checked against extract_features in D1)
        self.base = self.g.base
        self.kind = kind

    # state dicts are stored with the GeoFlowD key layout ('base.*') so best.pth / D1 checkpoints load unchanged
    def state_dict(self, *a, **k):
        return self.g.state_dict(*a, **k)

    def load_state_dict(self, sd, strict=True):
        sd = {k if k.startswith("base.") else "base." + k: v for k, v in sd.items()}
        return self.g.load_state_dict(sd, strict=strict)

    def named_parameters(self, *a, **k):
        return self.g.named_parameters(*a, **k)

    def maps(self, sat, grd):
        return self.g.maps(sat, grd)

    def fvis(self, fs, fg):
        return self.g.fvis(fs, fg)

    def encode(self, sat, grd):
        return self.fvis(*self.maps(sat, grd))

    def raw(self, f, q):
        """Exactly the official decode() arithmetic before the softplus calls."""
        b = self.base
        di = torch.cat([f, b.coord_proj(q)], dim=1)
        r = b.decoder_r(di); t = b.decoder_theta(di)
        return r[:, 0:1], r[:, 1], t[:, 0:2], t[:, 2]

    def step(self, f, q):
        """Implied displacement mu (normalised) and log-variances (m^2) at hypotheses q."""
        mu_r, a, mu_vec, b = self.raw(f, q)
        mu = torch.exp(mu_r) * F.normalize(mu_vec, p=2, dim=1)
        if self.kind == "aniso":
            return mu, a.clamp(LV_MIN, LV_MAX), b.clamp(LV_MIN, LV_MAX)
        return mu, None, None

    @torch.no_grad()
    def reinit_variance_rows(self):
        assert self.kind == "aniso"
        lr, lt = self.base.decoder_r[-1], self.base.decoder_theta[-1]
        lr.weight[1].zero_(); lr.bias[1] = LV_INIT
        lt.weight[2].zero_(); lt.bias[2] = LV_INIT


def head_param_names(model):
    return {n for n, _ in model.named_parameters() if n.startswith(HEAD_PREFIXES)}


# ---------------------------------------------------------------- losses (per sample, metres)
def aniso_nll(model, f, gt_n, K=4):
    """f (B,128), gt_n (B,2) normalised. Returns per-sample NLL (B,) averaged over K random starts."""
    B = f.shape[0]
    fr = f.repeat_interleave(K, 0); gtr = gt_n.repeat_interleave(K, 0)
    q0 = torch.rand_like(gtr) * 2 - 1
    mu, lv_x, lv_y = model.step(fr, q0)
    r = (gtr - q0 - mu) * M                                       # metric residual, crop axes
    nll = 0.5 * (r[:, 0] ** 2 * torch.exp(-lv_x) + lv_x + r[:, 1] ** 2 * torch.exp(-lv_y) + lv_y)
    return nll.view(B, K).mean(1)


def orig_nll(model, f, gt_n, K=4):
    """Official loss per sample (kitti.losses.AngularDirectionLoss arithmetic, epsilon 1e-3, + GaussianNLLLoss on the
    log distance, lambda_r 1 as in D1), averaged over K random starts (fallback head)."""
    B = f.shape[0]
    fr = f.repeat_interleave(K, 0); gtr = gt_n.repeat_interleave(K, 0)
    q0 = torch.rand_like(gtr) * 2 - 1
    mu_r, var, mu_vec, kappa = model.base.decode(fr, None, q0)
    flow = gtr - q0
    dot = torch.cosine_similarity(F.normalize(mu_vec, p=2, dim=1), F.normalize(flow, p=2, dim=1), dim=1)
    ang = torch.acos(torch.clamp(dot, -1.0 + 1e-3, 1.0 - 1e-3))
    kap = torch.clamp(kappa.squeeze(-1), min=1e-6)
    lt = -torch.log(kap.square() + 1e-6) + kap * ang + torch.log1p(torch.exp(-kap * math.pi))
    tgt = torch.log(flow.norm(p=2, dim=1) + 1e-6)
    v = var.squeeze(-1)
    with torch.no_grad():
        v_c = v.clamp(min=1e-6) - v
    v = v + v_c                                               # GaussianNLLLoss eps clamp (value only)
    lr_ = 0.5 * (torch.log(v) + (mu_r.squeeze(-1) - tgt) ** 2 / v)
    return (lt + lr_).view(B, K).mean(1)


def per_sample_loss(model, f, gt_n, K=4):
    return aniso_nll(model, f, gt_n, K) if model.kind == "aniso" else orig_nll(model, f, gt_n, K)


# ---------------------------------------------------------------- inference
@torch.no_grad()
def irs(model, f, seed=0, N=10, R=5, alpha=0.5, chunk=65536):
    """eval_d.irs semantics (starts from torch.Generator().manual_seed(seed), shape (S,N,2)); returns final q (S,N,2)
    and, for the aniso head, the log-variances at the final hypotheses (S,N) x 2."""
    S = f.shape[0]
    q = (torch.rand(S, N, 2, generator=torch.Generator().manual_seed(seed)) * 2 - 1).to(f.device)
    fr = f.repeat_interleave(N, 0)
    for _ in range(R):
        qf = q.reshape(S * N, 2); out = torch.empty_like(qf)
        for i in range(0, S * N, chunk):
            mu, _, _ = model.step(fr[i:i + chunk], qf[i:i + chunk]); out[i:i + chunk] = qf[i:i + chunk] + alpha * mu
        q = out.view(S, N, 2)
    lvx = lvy = None
    if model.kind == "aniso":
        qf = q.reshape(S * N, 2); lvx = torch.empty(S * N, device=f.device); lvy = torch.empty_like(lvx)
        for i in range(0, S * N, chunk):
            _, a, b = model.step(fr[i:i + chunk], qf[i:i + chunk]); lvx[i:i + chunk] = a; lvy[i:i + chunk] = b
        lvx, lvy = lvx.view(S, N), lvy.view(S, N)
    return q, lvx, lvy


@torch.no_grad()
def one_step(model, f, seed=0):
    """N1: one random start (seed), one full step (alpha 1)."""
    q, _, _ = irs(model, f, seed=seed, N=1, R=1, alpha=1.0)
    return q[:, 0]


# ---------------------------------------------------------------- builders
def build_student(init_ckpt, kind="aniso", reinit=True):
    m = V1Net(new_base(), kind)
    sd, ep = state_of(init_ckpt)
    m.load_state_dict(sd, strict=True)
    if kind == "aniso" and reinit:
        m.reinit_variance_rows()
    return m, ep


def build_dense(ckpt):
    from dense_head import GeoFlowD
    m = GeoFlowD(new_base(), True, _mpp())
    m.load_state_dict(state_of(ckpt)[0], strict=True)
    return m


def build_osm(ckpt):
    from dense_head import GeoFlowD
    from osm_model import extend_stem
    m = GeoFlowD(new_base(), False, _mpp())
    extend_stem(m)
    m.load_state_dict(state_of(ckpt)[0], strict=True)
    return m


@torch.no_grad()
def head_swap_check(model_aniso, model_orig, sat, grd):
    """(1) polar mean of the student == official decode of best.pth (same q); (2) sigma == 3 m for every input;
    (3) IRS hypotheses identical; (4) units: d NLL / d lv_x == 0 at r_x = 3 m, lv_x = log 9 (metres)."""
    from v_common import eval_mode
    out = {}
    with eval_mode(model_aniso.g, model_orig.g):
        f1 = model_aniso.encode(sat, grd); f0 = model_orig.encode(sat, grd)
        out["fvis_max_abs_diff"] = float((f1 - f0).abs().max())
        q = torch.rand(f1.shape[0], 2, generator=torch.Generator().manual_seed(5)).to(f1.device) * 2 - 1
        mu1, lvx, lvy = model_aniso.step(f1, q)
        mu_r, _, mu_vec, _ = model_orig.base.decode(f0, None, q)
        mu0 = torch.exp(mu_r) * F.normalize(mu_vec, p=2, dim=1)
        out["mean_max_abs_diff_norm"] = float((mu1 - mu0).abs().max())
        out["sigma_init_m"] = [float(torch.exp(0.5 * lvx).min()), float(torch.exp(0.5 * lvx).max()),
                               float(torch.exp(0.5 * lvy).min()), float(torch.exp(0.5 * lvy).max())]
        qa, _, _ = irs(model_aniso, f1, seed=0); qo, _, _ = irs(model_orig, f0, seed=0)
        out["irs_pred_max_abs_diff_m"] = float((qa.mean(1) - qo.mean(1)).abs().max() * M)
    with torch.enable_grad():
        lv = torch.tensor([LV_INIT], requires_grad=True); r = torch.tensor([3.0])
        (0.5 * (r ** 2 * torch.exp(-lv) + lv)).sum().backward()
    out["unit_test_grad_at_3m"] = float(lv.grad.abs().item())
    out["pass"] = (out["fvis_max_abs_diff"] <= 1e-5 and out["mean_max_abs_diff_norm"] <= 1e-5 and out["irs_pred_max_abs_diff_m"] <= 1e-4
                   and all(abs(s - 3.0) < 1e-4 for s in out["sigma_init_m"]) and out["unit_test_grad_at_3m"] < 1e-6)
    return out
