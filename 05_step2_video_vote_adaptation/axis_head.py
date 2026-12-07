"""V1c student: axis-decoupled distribution decoder on the unchanged GeoFlow encoders + cross-attention + f_vis.

Agreed design (2026-11-16, prompt §2 with the user's amendments):
  * features: f_vis (128, GeoFlow's pooled cross-attention output, unchanged); f_aer = Linear(C -> 128) + GELU of the
    global-average-pooled aerial map fs[-1] (before cross-attention); f_road = Linear(C -> 128) + GELU of the average of
    the LOWER rows of the ground map fg[-1]: rows ceil(0.6 H) .. H-1 (H = 8 at stride 32 -> rows 5-7 = 3/8 = 37.5 %, the
    nearest row split to "lower 40 %"). C = base.feature_channels (EfficientNet-B0 last stage, 320).
  * lateral head [f_aer, f_vis] -> MLP 256-128-2 = (mu_lat [m], log sigma_lat^2 [m^2]); Gaussian NLL.
  * longitudinal head [f_vis, f_road] -> MLP 256-128-K logits over bins x_k in [-X, X] (default X = 24 m, 0.5 m,
    K = 97); mu_lon = sum p_k x_k, sigma_lon^2 = sum p_k (x_k - mu_lon)^2.
    Loss: soft-target CE, q_k ~ exp(-(x_k - t)^2 / 2 s^2) (t clipped to [-X, X], flagged), + 0.1 |mu_lon - t| / s.
  * ABSOLUTE heads (no hypothesis q): the estimate is the head output (single step). For the shared IRS machinery the
    model exposes step(f, q) = (absolute estimate - q, log var_lon, log var_lat) in normalised units, so IRS with
    alpha 1, N1 returns the estimate exactly and the official a0.5 N10 R5 loop converges to it with residual
    (q0 - mu) / 32 (reported for completeness).
  * crop axes as in V1: x = column (nominal forward = longitudinal), y = row (lateral); metres = normalised x 20.
  * init: backbone + cross-attention from best.pth (official decoder_r / decoder_theta / coord_proj kept in the module
    for loading, frozen and unused); hidden layers Kaiming; lateral output layer zero except log-variance bias
    log 3^2 (sigma_lat = 3 m); longitudinal output weights zero, bias = log N(x_k; 0, 3^2) -> mu_lon = 0, sigma_lon = 3 m.
The official GeoFlow code is imported, never modified. aniso_head.py stays the V1b model definition.

V1c-A (2026-11-16, after the absolute variant failed the stage-A' gate: the absolute read-out from pooled features lost
same-area accuracy, test1 2.1 m on frozen features): COND = True (default, env V1C_COND) makes both heads conditioned on
the hypothesis q through GeoFlow's own coord_proj (16-d, initialised from best.pth, trained as part of the heads):
  lateral   [f_aer, f_vis, s(q)] -> (u_lat [m], log sigma_lat^2)
  longitud. [f_vis, f_road, s(q)] -> K logits over DISPLACEMENT bins u_lon in [-44, 44] m (0.5 m, K = 177; |q| <= 20 m and
            |label| <= 23.05 m per axis, so no displacement target is clipped)
The heads predict the displacement u = q_gt - q (as GeoFlow), training uses the official 4 random starts per image
(loss averaged), inference = the official IRS a0.5 N10 R5 loop (MAIN protocol, = GeoFlow / V1b), N1 also reported.
sigma = distribution std / sigma_lat of the heads evaluated at the final estimate.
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
COND = os.environ.get("V1C_COND", "1") == "1"
X_MAX = float(os.environ.get("V1C_XMAX", 44.0 if COND else 24.0))
BIN_M = float(os.environ.get("V1C_BIN", 0.5))
S_GT = 1.0                          # soft-target width for source GT (m), fixed
S_CLIP = (0.5, 6.0)                 # pseudo-label widths (fused marginal sigma_lon, clipped as the curriculum)
L1_W = 0.1
LV_INIT = math.log(3.0 ** 2)
LV_MIN, LV_MAX = math.log(0.05 ** 2), math.log(60.0 ** 2)
ROAD_FROM = 0.6                     # ground-map rows from ceil(0.6 H) to the bottom
HEAD_PREFIXES = ("aer_proj.", "road_proj.", "lat_head.", "lon_head.")
POLAR_PREFIXES = ("g.base.decoder_r.", "g.base.decoder_theta.", "g.base.coord_proj.")
K_STARTS = 4


def prefixes(model):
    """(trainable head prefixes, unused official prefixes) for this model variant."""
    if getattr(model, "cond", False):
        return HEAD_PREFIXES + ("g.base.coord_proj.",), ("g.base.decoder_r.", "g.base.decoder_theta.")
    return HEAD_PREFIXES, POLAR_PREFIXES


def _mpp():
    from kitti.utils import get_meter_per_pixel
    return float(get_meter_per_pixel(scale=1))


def n_bins(x_max=None, bin_m=None):
    x_max = X_MAX if x_max is None else x_max; bin_m = BIN_M if bin_m is None else bin_m
    return int(round(2 * x_max / bin_m)) + 1


class AxisNet(nn.Module):
    kind = "axis"

    def __init__(self, base, x_max=None, bin_m=None, cond=None):
        super().__init__()
        self.cond = COND if cond is None else bool(cond)
        from dense_head import GeoFlowD
        self.g = GeoFlowD(base, False, _mpp())
        # NOTE: base is a property (not a second registered submodule): registering it twice duplicated every
        # backbone key in the state dict ("base.*" next to "g.base.*"), so the trained coord_proj also appeared under
        # "base.coord_proj.*" and the heads-only backbone check flagged a change (smoke, kit v2).
        self.x_max = X_MAX if x_max is None else float(x_max); self.bin_m = BIN_M if bin_m is None else float(bin_m)
        K = n_bins(self.x_max, self.bin_m)
        C = int(self.base.feature_channels)
        self.aer_proj = nn.Sequential(nn.Linear(C, 128), nn.GELU())
        self.road_proj = nn.Sequential(nn.Linear(C, 128), nn.GELU())
        ci = 256 + (16 if self.cond else 0)
        self.lat_head = nn.Sequential(nn.Linear(ci, 128), nn.GELU(), nn.Linear(128, 2))
        self.lon_head = nn.Sequential(nn.Linear(ci, 128), nn.GELU(), nn.Linear(128, K))
        self.register_buffer("bins", torch.linspace(-self.x_max, self.x_max, K))
        self.freeze_backbone = False
        self.head_prefixes, self.unused_prefixes = prefixes(self)
        self.main_key = "pred_mean" if self.cond else "n1"
        for n, p in self.named_parameters():          # official polar decoder: loaded, frozen, unused
            if n.startswith(self.unused_prefixes):
                p.requires_grad_(False)

    @property
    def base(self):
        return self.g.base

    # ------------------------------------------------ init
    @torch.no_grad()
    def init_heads(self):
        for seq in (self.aer_proj, self.road_proj):
            nn.init.kaiming_normal_(seq[0].weight, nonlinearity="relu"); nn.init.zeros_(seq[0].bias)
        for seq in (self.lat_head, self.lon_head):
            nn.init.kaiming_normal_(seq[0].weight, nonlinearity="relu"); nn.init.zeros_(seq[0].bias)
        lo = self.lat_head[-1]; lo.weight.zero_(); lo.bias.zero_(); lo.bias[1] = LV_INIT
        ln = self.lon_head[-1]; ln.weight.zero_()
        ln.bias.copy_(-(self.bins ** 2) / (2 * 3.0 ** 2))

    def set_freeze_backbone(self, on=True):
        """Heads-only warm-up: encoders, projections and cross-attention frozen, BatchNorm in eval mode (features =
        GeoFlow's), encoder run without autograd."""
        self.freeze_backbone = on
        for n, p in self.named_parameters():
            p.requires_grad_(n.startswith(self.head_prefixes) if on else not n.startswith(self.unused_prefixes))
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.g.eval()
        return self

    # ------------------------------------------------ features
    def maps(self, sat, grd):
        return self.g.maps(sat, grd)

    def fvis(self, fs, fg):
        return self.g.fvis(fs, fg)

    def road_rows(self, H):
        return int(math.ceil(ROAD_FROM * H))

    def feats_from_maps(self, fs, fg):
        a = fs[-1]; b = fg[-1]
        fv = self.g.fvis(fs, fg)
        return fv, a.mean((2, 3)), b[:, :, self.road_rows(b.shape[2]):, :].mean((2, 3))

    def encode(self, sat, grd):
        """(B, 128 + 2C): [f_vis, pooled aerial map, pooled lower ground rows] (projections are part of the heads)."""
        if self.freeze_backbone:
            with torch.no_grad():
                fv, pa, pr = self.feats_from_maps(*self.maps(sat, grd))
        else:
            fv, pa, pr = self.feats_from_maps(*self.maps(sat, grd))
        return torch.cat([fv, pa, pr], 1)

    def split(self, f):
        C = int(self.base.feature_channels)
        return f[:, :128], f[:, 128:128 + C], f[:, 128 + C:]

    def heads(self, f, q=None, zero_vis_lat=False):
        """Absolute variant: q ignored. Conditioned variant: q (S,2) normalised hypotheses (default 0 = crop centre);
        outputs are displacements from q (metres)."""
        fv, pa, pr = self.split(f)
        fa = self.aer_proj(pa); fr = self.road_proj(pr)
        ex = []
        if self.cond:
            if q is None:
                q = torch.zeros(f.shape[0], 2, device=f.device, dtype=f.dtype)
            ex = [self.base.coord_proj(q)]
        lat = self.lat_head(torch.cat([fa, torch.zeros_like(fv) if zero_vis_lat else fv] + ex, 1))
        logits = self.lon_head(torch.cat([fv, fr] + ex, 1))
        return logits, lat[:, 0], lat[:, 1].clamp(LV_MIN, LV_MAX)

    def dist(self, logits):
        p = torch.softmax(logits, 1)
        mu = (p * self.bins).sum(1)
        var = (p * (self.bins - mu[:, None]) ** 2).sum(1)
        return p, mu, var

    def estimate(self, f, q=None, zero_vis_lat=False):
        """Metres, crop axes: (S,2) estimate (= q*M + displacement for the conditioned variant), (S,2) sigma,
        (S,K) lon distribution (over displacement bins from q for the conditioned variant)."""
        logits, mu_lat, lv_lat = self.heads(f, q, zero_vis_lat)
        p, mu_lon, var_lon = self.dist(logits)
        est = torch.stack([mu_lon, mu_lat], 1)
        if self.cond and q is not None:
            est = est + q * M
        return est, torch.stack([var_lon.clamp_min(1e-12).sqrt(), torch.exp(0.5 * lv_lat)], 1), p

    def step(self, f, q):
        """IRS interface (normalised units): displacement (to the absolute estimate, or the conditioned displacement
        at q) + log variances (m^2)."""
        logits, mu_lat, lv_lat = self.heads(f, q)
        _, mu_lon, var_lon = self.dist(logits)
        d = torch.stack([mu_lon, mu_lat], 1) / M
        return (d if self.cond else d - q), torch.log(var_lon.clamp_min(1e-12)).clamp(LV_MIN, LV_MAX), lv_lat


def head_param_names(model):
    return {n for n, _ in model.named_parameters() if n.startswith(model.head_prefixes)}


def deployed_params(model):
    """Parameters used at inference (the frozen official polar decoder is not part of the V1c student)."""
    return int(sum(p.numel() for n, p in model.named_parameters() if not n.startswith(model.unused_prefixes)))


# ---------------------------------------------------------------- loss (per sample)
def soft_target(bins, t, s):
    """q_k proportional to exp(-(x_k - t)^2 / 2 s^2), t clipped to the bin range; returns q, clipped flag."""
    lo, hi = float(bins[0]), float(bins[-1])
    tc = t.clamp(lo, hi)
    q = torch.softmax(-(bins[None, :] - tc[:, None]) ** 2 / (2 * s[:, None] ** 2), 1)
    return q, (t < lo) | (t > hi)


def axis_loss(model, f, gt_n, s_lon):
    """f (B, 128+2C); gt_n (B,2) normalised crop target; s_lon (B,) soft-target width in metres.
    Conditioned variant: K_STARTS official random starts per image (q0 ~ U[-1,1]^2), targets = displacement, loss averaged
    over the starts (official multi-hypothesis loss). Returns per-sample loss (B,) and per-sample components."""
    if model.cond:
        B = f.shape[0]
        fr = f.repeat_interleave(K_STARTS, 0); g = gt_n.repeat_interleave(K_STARTS, 0); sr = s_lon.repeat_interleave(K_STARTS, 0)
        q0 = torch.rand_like(g) * 2 - 1
        logits, mu_lat, lv_lat = model.heads(fr, q0)
        t = (g[:, 0] - q0[:, 0]) * M; y = (g[:, 1] - q0[:, 1]) * M
        lat = 0.5 * ((y - mu_lat) ** 2 * torch.exp(-lv_lat) + lv_lat)
        q, clipped = soft_target(model.bins, t, sr)
        logp = torch.log_softmax(logits, 1)
        ce = -(q * logp).sum(1)
        mu_lon = (logp.exp() * model.bins).sum(1)
        l1 = L1_W * (mu_lon - t).abs() / sr
        avg = lambda v: v.view(B, K_STARTS).mean(1)
        return avg(lat + ce + l1), {"lat": avg(lat).detach(), "ce": avg(ce).detach(), "l1": avg(l1).detach(),
                                    "clipped": clipped.view(B, K_STARTS).any(1).detach()}
    logits, mu_lat, lv_lat = model.heads(f)
    t = gt_n[:, 0] * M; y = gt_n[:, 1] * M
    lat = 0.5 * ((y - mu_lat) ** 2 * torch.exp(-lv_lat) + lv_lat)
    q, clipped = soft_target(model.bins, t, s_lon)
    logp = torch.log_softmax(logits, 1)
    ce = -(q * logp).sum(1)
    mu_lon = (logp.exp() * model.bins).sum(1)
    l1 = L1_W * (mu_lon - t).abs() / s_lon
    return lat + ce + l1, {"lat": lat.detach(), "ce": ce.detach(), "l1": l1.detach(), "clipped": clipped.detach()}


# ---------------------------------------------------------------- inference
@torch.no_grad()
def irs_axis(model, f, seed=0, N=10, R=5, alpha=0.5):
    """aniso_head.irs semantics (starts from torch.Generator().manual_seed(seed), shape (S,N,2)); final q (S,N,2)."""
    S = f.shape[0]
    q = (torch.rand(S, N, 2, generator=torch.Generator().manual_seed(seed)) * 2 - 1).to(f.device)
    if model.cond:                          # official IRS (aniso_head.irs arithmetic) on the conditioned heads
        fr = f.repeat_interleave(N, 0)
        for _ in range(R):
            qf = q.reshape(S * N, 2); out = torch.empty_like(qf)
            for i in range(0, S * N, 65536):
                mu, _, _ = model.step(fr[i:i + 65536], qf[i:i + 65536]); out[i:i + 65536] = qf[i:i + 65536] + alpha * mu
            q = out.view(S, N, 2)
        return q
    logits, mu_lat, _ = model.heads(f)
    _, mu_lon, _ = model.dist(logits)
    est = (torch.stack([mu_lon, mu_lat], 1) / M)[:, None, :]
    for _ in range(R):                      # step(f, q) = est - q, independent of q apart from the subtraction
        q = q + alpha * (est - q)
    return q


def lon_modes(p, bins, rel=0.2, min_sep_m=2.0):
    """Multimodality statistics per frame from the lon distribution: second mode (local maximum >= min_sep_m away from
    the main mode) relative to the main mode, entropy (nats), arg-max bin (m)."""
    S, K = p.shape
    pad = torch.cat([p[:, :1] * 0, p, p[:, :1] * 0], 1)
    is_max = (p >= pad[:, :-2]) & (p >= pad[:, 2:])
    main = p.argmax(1)
    far = (bins[None, :] - bins[main][:, None]).abs() >= min_sep_m
    second = torch.where(is_max & far, p, torch.zeros_like(p)).max(1).values
    ratio = second / p.gather(1, main[:, None]).squeeze(1)
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(1)
    return {"argmax_m": bins[main], "entropy": ent, "second_mode_ratio": ratio, "multimodal": ratio >= rel}


# ---------------------------------------------------------------- builders
def build_axis(ckpt, heads_init=True, x_max=None, bin_m=None):
    """ckpt = best.pth (backbone only; heads freshly initialised) or a V1c checkpoint (everything restored; its stored
    bin geometry wins)."""
    from aniso_head import new_base, state_of
    sd, ep = state_of(ckpt)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    geo = ck.get("axis_geometry") if isinstance(ck, dict) else None
    if geo:
        x_max, bin_m = geo["x_max"], geo["bin_m"]
    m = AxisNet(new_base(), x_max, bin_m, geo.get("cond", False) if geo else None)
    if any(k.startswith("lon_head.") for k in sd):
        m.load_state_dict(sd, strict=True)
    else:
        m.g.load_state_dict({k if k.startswith("base.") else "base." + k: v for k, v in sd.items()}, strict=True)
        if heads_init:
            m.init_heads()
    return m, ep


def geometry(model):
    return {"x_max": model.x_max, "bin_m": model.bin_m, "K": int(model.bins.numel()), "cond": bool(model.cond)}


@torch.no_grad()
def init_check(model_axis, model_orig, sat, grd):
    """§7: head init sanity (mu_lon 0 +- 1e-4, sigma_lon ~ 3 m, mu_lat 0, sigma_lat 3 m); f_vis identical to best.pth
    (< 1e-4); distribution std == closed form; soft-target normalisation; param / bin geometry."""
    from v_common import eval_mode
    out = {}
    with eval_mode(model_axis, model_orig.g):
        fs, fg = model_axis.maps(sat, grd)
        fv, pa, pr = model_axis.feats_from_maps(fs, fg)
        f = torch.cat([fv, pa, pr], 1); f0 = model_orig.encode(sat, grd)
        H = int(fg[-1].shape[2]); r0 = model_axis.road_rows(H)
        out["ground_map_hw"] = [H, int(fg[-1].shape[3])]; out["aerial_map_hw"] = [int(fs[-1].shape[2]), int(fs[-1].shape[3])]
        out["ground_rows_pooled"] = {"rows": [r0, H - 1], "fraction": (H - r0) / H}
        out["fvis_max_abs_diff"] = float((f[:, :128] - f0).abs().max())
        est, sig, p = model_axis.estimate(f)
        out["mu_lon_max_abs"] = float(est[:, 0].abs().max()); out["mu_lat_max_abs"] = float(est[:, 1].abs().max())
        out["sigma_lon_range"] = [float(sig[:, 0].min()), float(sig[:, 0].max())]
        out["sigma_lat_range"] = [float(sig[:, 1].min()), float(sig[:, 1].max())]
        # closed form: std of the discretised N(0, 3^2) on the bins
        b = model_axis.bins.double(); w = torch.exp(-(b ** 2) / 18.0); w = w / w.sum()
        cf = float(torch.sqrt((w * b ** 2).sum() - (w * b).sum() ** 2))
        out["sigma_lon_closed_form"] = cf
        out["sigma_lon_vs_closed_form"] = float((sig[:, 0].double() - cf).abs().max())
        # random distributions: dist() std == numpy-style closed form
        g = torch.Generator().manual_seed(3)
        lg = torch.randn(64, model_axis.bins.numel(), generator=g).to(f.device) * 3
        _, mu, var = model_axis.dist(lg)
        pp = torch.softmax(lg.double(), 1); bb = model_axis.bins.double()
        mu2 = (pp * bb).sum(1); var2 = (pp * bb ** 2).sum(1) - mu2 ** 2
        out["dist_std_unit_test_max_abs"] = float((var.double().sqrt() - var2.clamp_min(0).sqrt()).abs().max())
        xm = model_axis.x_max
        t = torch.tensor([-xm - 6.0, -xm, -3.3, 0.0, 7.7, xm, xm + 7.0], device=f.device); s = torch.tensor([1.0, 0.5, 2.0, 1.0, 2.0, 1.0, 3.0], device=f.device)
        q, cl = soft_target(model_axis.bins, t, s)
        out["soft_target_sum_max_dev"] = float((q.sum(1) - 1).abs().max())
        out["soft_target_clip_flags"] = cl.tolist()
        out["soft_target_mean_inside"] = float(((q * model_axis.bins).sum(1)[2:5] - t[2:5]).abs().max())
    out["geometry"] = geometry(model_axis)
    out["params_total"] = int(sum(p_.numel() for p_ in model_axis.parameters()))
    out["params_deployed"] = deployed_params(model_axis)
    out["params_head"] = int(sum(p_.numel() for n, p_ in model_axis.named_parameters() if n.startswith(model_axis.head_prefixes)))
    out["conditioned_on_q"] = bool(model_axis.cond)
    out["params_geoflow"] = int(sum(p_.numel() for p_ in model_orig.parameters()))
    out["params_delta_vs_geoflow"] = out["params_deployed"] - out["params_geoflow"]
    out["pass"] = bool(out["fvis_max_abs_diff"] < 1e-4 and out["mu_lon_max_abs"] <= 1e-4 and out["mu_lat_max_abs"] <= 1e-6
                       and abs(out["sigma_lon_range"][0] - 3.0) < 0.01 and abs(out["sigma_lon_range"][1] - 3.0) < 0.01
                       and out["sigma_lon_vs_closed_form"] < 1e-4 and abs(out["sigma_lat_range"][0] - 3.0) < 1e-4
                       and out["dist_std_unit_test_max_abs"] < 1e-4 and out["soft_target_sum_max_dev"] < 1e-5
                       and cl.tolist() == [True, False, False, False, False, False, True] and out["soft_target_mean_inside"] < 1e-3
                       and out["params_delta_vs_geoflow"] <= 350_000)
    return out
