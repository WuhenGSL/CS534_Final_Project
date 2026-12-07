#!/usr/bin/env python3
"""V2 stage C: train_v.py with the V2 target path. train_v.py is not modified (wrapper, like train_srconly.py).

    python train_v2.py <train_v.py stage-C arguments> --ema-init CKPT [--ema-decay 0.999] [--strong-aug 1]

Replaced in train_v (by monkeypatching):
- MixSet -> V2Set. Target items come from test1 and test2 (curriculum field 'split'; Tier-1 crop + ground caches of
  that split).
  - Crop jitter about the deployment prior as V1d (t ~ U(+-5 m)^2, d ~ U(+-5 deg)).
  - No label-smoothing sampling: the label is the LOO pose-graph label p0.
  - The label covariance (crop axes) is rotated with the jitter.
  - Strong augmentation, targets only: Tier-2 photometrics at 1.5x strength (ColorJitter 0.45, grayscale / posterize
    p x 1.5, blur sigma x 1.5) and random erasing of one box <= 20 % of the ground image with p = 0.5.
  - Source items are exactly train_v's.
- plan_epoch (stage C): the 40 target slots of a step alternate test1 / test2 rows (arm F: 5 + 5 per micro-batch of
  10 + 10). With a single split (arm F-t1) every slot comes from that split. Source slots and the global source stream
  are unchanged.
- step_loss: target NLL with variance sigma_pred^2 + s_i^2 per crop axis, weighted per axis by
  w_i = sigma_st^2 / (sigma_st^2 + s_i^2) (sigma_st = the EMA student at labelling time). No hard gate.
  Source items: s^2 = 0, w = 1, i.e. exactly aniso_nll.
- EMA of the student weights and BN buffers: decay 0.999 per optimiser step, initialised from --ema-init (stage A at
  round 0, else the previous round's EMA).
  - Saved with every resume point (ema_resume.pt) and at the end (ema.pth).
  - Update count and student-EMA parameter distance in ema_log.json.
- train_v.CHASH also covers this file and the V2 flags.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

import train_v as T

_D = os.path.dirname(os.path.abspath(__file__))
SPLITS = ("test1", "test2")


def pop_arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return cast(v)
    return default


def strong_tfs(tf):
    """A copy of the official training Compose with 1.5x photometric strength (same op order -> draw_params works)."""
    from torchvision import transforms as TV
    s = copy.deepcopy(tf)
    for t in s.transforms:
        if isinstance(t, TV.ColorJitter):
            for k in ("brightness", "contrast", "saturation"):
                lo, hi = getattr(t, k)
                w = (hi - 1.0) * 1.5
                setattr(t, k, (max(0.0, 1.0 - w), 1.0 + w))
        elif isinstance(t, (TV.RandomGrayscale, TV.RandomPosterize)):
            t.p = min(1.0, t.p * 1.5)
        elif isinstance(t, TV.GaussianBlur):
            t.sigma = (t.sigma[0], t.sigma[1] * 1.5)
    return s


class V2Set(T.MixSet):
    STRONG = True

    def __init__(self, stage, round_k=0, curriculum=None, use_cache=True, augment=True, kind="aniso", exclude=None):
        super().__init__(stage, round_k, None, use_cache, augment, kind, exclude)
        self.C = curriculum
        if curriculum is not None:
            from v_frames import load_frames
            self.n_sp = {sp: len(load_frames(sp)["key"]) for sp in SPLITS}
            c = curriculum
            self.t_split, self.t_row, self.t_key, self.t_p0 = c["split"], c["idx"], c["key"], c["p0"]
            self.t_s2c, self.t_sst = c["s2c"], c["sst_c"]
            if exclude:
                bad = sorted(set(map(str, self.t_key)) & exclude)
                if bad:
                    raise RuntimeError(f"hold-out isolation: {len(bad)} held-out frames in the curriculum, e.g. {bad[:3]}")
            if self.STRONG:
                self.sat_tf_t, self.grd_tf_t = strong_tfs(self.sat_tf), strong_tfs(self.grd_tf)
            else:
                self.sat_tf_t, self.grd_tf_t = self.sat_tf, self.grd_tf

    def _open(self):
        from v_cache import SHAPES, cache_path
        o = lambda k, sp, n: np.memmap(cache_path(k, sp), dtype=np.uint8, mode="r", shape=(n, *SHAPES[k]))
        self.mm = {"tile": o("tile", "strain", self.n_s), "g_s": o("ground", "strain", self.n_s)}
        if self.C is not None:
            for sp in SPLITS:
                if int((self.t_split == SPLITS.index(sp)).sum()):
                    self.mm[f"crop_{sp}"] = o("crop", sp, self.n_sp[sp]); self.mm[f"g_{sp}"] = o("ground", sp, self.n_sp[sp])

    def __getitem__(self, item):
        kind = item[0]
        if kind == "s":
            out = super().__getitem__(item)
            out["s2"] = torch.zeros(2, dtype=torch.float32); out["w2"] = torch.ones(2, dtype=torch.float32)
            return out
        from PIL import Image
        from gpu_aug import draw_params
        if self.mm is None and self.use_cache:
            self._open()
        _, i, ep, pos = item
        T.seed_everything(T.SEED, T.STAGE_CODE[self.stage], self.round_k, ep, 2, pos)
        sp = SPLITS[int(self.t_split[i])]; key = str(self.t_key[i]); row = int(self.t_row[i])
        if self.exclude and key in self.exclude:
            raise RuntimeError(f"hold-out isolation: held-out frame {key} requested as a target item")
        crop = Image.fromarray(np.array(self.mm[f"crop_{sp}"][row])); grd = np.array(self.mm[f"g_{sp}"][row])
        p = np.array(self.t_p0[i], np.float64)
        ok = False
        for _ in range(T.TRIES):
            t = np.random.uniform(-T.JIT_T, T.JIT_T, 2); d = float(np.random.uniform(-T.JIT_DEG, T.JIT_DEG))
            lab_m = T.rot_deg(p + t, d)
            if np.abs(lab_m).max() <= 23.0:
                ok = True; break
        if not ok:
            t, d = np.zeros(2), 0.0; lab_m = np.clip(p, -23.0, 23.0)
        sat = T.jitter_image(crop, t, d, self.mpp)
        # label covariance (crop axes xx, yy, xy) rotated with the jitter rotation, diagonal used by the NLL
        a_ = math.radians(d); c_, s_ = math.cos(a_), math.sin(a_)
        Rm = np.array([[c_, s_], [-s_, c_]])
        S2 = np.array([[self.t_s2c[i][0], self.t_s2c[i][2]], [self.t_s2c[i][2], self.t_s2c[i][1]]])
        S2r = Rm @ S2 @ Rm.T; s2 = np.array([S2r[0, 0], S2r[1, 1]])
        sst = np.array(self.t_sst[i], np.float64)
        w2 = sst / (sst + s2)
        # strong augmentation (targets only): random erasing on the ground image, then 1.5x photometrics
        if self.STRONG and np.random.uniform() < 0.5:
            H, W = grd.shape[:2]; area = np.random.uniform(0.02, 0.20) * H * W; asp = math.exp(np.random.uniform(math.log(0.3), math.log(3.3)))
            hh = int(min(H, round(math.sqrt(area / asp)))); ww = int(min(W, round(math.sqrt(area * asp))))
            y0 = np.random.randint(0, H - hh + 1); x0 = np.random.randint(0, W - ww + 1)
            grd = grd.copy(); grd[y0:y0 + hh, x0:x0 + ww] = np.random.randint(0, 256, (hh, ww, 3), dtype=np.uint8)
        p_sat = draw_params(self.sat_tf_t) if self.augment else torch.zeros(10, dtype=torch.float64)
        p_grd = draw_params(self.grd_tf_t) if self.augment else torch.zeros(10, dtype=torch.float64)
        u8 = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).contiguous()
        return {"sat": u8(np.array(sat)), "grd": u8(grd), "p_sat": p_sat, "p_grd": p_grd,
                "gt": torch.tensor(lab_m / T.M, dtype=torch.float32), "w": torch.tensor(1.0, dtype=torch.float32),
                "s": torch.tensor(float(math.sqrt(max(s2[0], 0))), dtype=torch.float32), "tgt": torch.tensor(True), "key": key,
                "s2": torch.tensor(s2, dtype=torch.float32), "w2": torch.tensor(w2, dtype=torch.float32)}


_ORIG_PLAN = T.plan_epoch
_SPLIT_OF = {"split": None}


def plan_epoch(stage, ep, n_s, micro, round_k=0, active=None):
    steps = _ORIG_PLAN(stage, ep, n_s, micro, round_k, active)
    if stage != "C" or _SPLIT_OF["split"] is None:
        return steps
    sp = _SPLIT_OF["split"][active]
    pools = [active[sp == k] for k in (0, 1) if (sp == k).any()]
    rngs = [np.random.default_rng([T.SEED, 21, round_k, ep, k]) for k in range(len(pools))]
    perms = [g.permutation(len(p_)) for g, p_ in zip(rngs, pools)]
    cnt = [0] * len(pools); j = 0
    for mics in steps:
        for m in mics:
            for q, it in enumerate(m):
                if it[0] == "t":
                    k = j % len(pools); p_ = pools[k]
                    m[q] = ("t", int(p_[perms[k][cnt[k] % len(p_)]]), it[2], it[3]); cnt[k] += 1; j += 1
    return steps


def labelvar_nll(model, f, gt_n, s2, w2, K=4):
    """Per-sample NLL with label variance: 0.5 sum_a w_a (r_a^2 / (sigma_a^2 + s_a^2) + log(sigma_a^2 + s_a^2)), K starts.
    s2 = 0, w = 1 gives aniso_head.aniso_nll exactly (same RNG draw)."""
    from aniso_head import M
    B = f.shape[0]
    fr = f.repeat_interleave(K, 0); gtr = gt_n.repeat_interleave(K, 0)
    s2r = s2.repeat_interleave(K, 0); w2r = w2.repeat_interleave(K, 0)
    q0 = torch.rand_like(gtr) * 2 - 1
    mu, lv_x, lv_y = model.step(fr, q0)
    r = (gtr - q0 - mu) * M
    vx = torch.exp(lv_x) + s2r[:, 0]; vy = torch.exp(lv_y) + s2r[:, 1]
    nll = 0.5 * (w2r[:, 0] * (r[:, 0] ** 2 / vx + torch.log(vx)) + w2r[:, 1] * (r[:, 1] ** 2 / vy + torch.log(vy)))
    return nll.view(B, K).mean(1)


def step_loss(model, b, n_imgs, distill=None):
    from gpu_aug import apply
    assert distill is None, "train_v2: no source distillation"
    sat = apply(b["sat"].to(T.DEV, non_blocking=True), b["p_sat"]); grd = apply(b["grd"].to(T.DEV, non_blocking=True), b["p_grd"])
    gt = b["gt"].to(T.DEV); tg = b["tgt"].to(T.DEV)
    f = model.encode(sat, grd)
    per = labelvar_nll(model, f, gt, b["s2"].to(T.DEV), b["w2"].to(T.DEV))
    loss = per.sum() / n_imgs
    pd = per.detach(); w2 = b["w2"].to(T.DEV).mean(1)
    return loss, {"src_sum": float(pd[~tg].sum()), "src_n": int((~tg).sum()), "tgt_sum": float(pd[tg].sum()),
                  "tgt_n": int(tg.sum()), "tgt_w": float(w2[tg].sum())}


class EMA:
    def __init__(self, model, init_ckpt, decay, rd):
        from aniso_head import build_student
        self.decay, self.rd, self.n = decay, rd, 0
        res = os.path.join(rd, "ema_resume.pt")
        if os.path.exists(res) and os.path.exists(os.path.join(rd, "resume.pt")):
            st = torch.load(res, map_location="cpu", weights_only=False)
            self.m, _ = build_student(init_ckpt, "aniso", reinit=False); self.m.load_state_dict(st["model"]); self.n = int(st["n"])
        else:
            self.m, _ = build_student(init_ckpt, "aniso", reinit=False)
        self.m = self.m.to(T.DEV).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.student = model

    @torch.no_grad()
    def update(self):
        d = self.decay
        sp = dict(self.student.g.named_parameters()); sb = dict(self.student.g.named_buffers())
        for k, p in self.m.g.named_parameters():
            p.mul_(d).add_(sp[k].detach(), alpha=1 - d)
        for k, b_ in self.m.g.named_buffers():
            if b_.dtype.is_floating_point:
                b_.mul_(d).add_(sb[k].detach(), alpha=1 - d)
            else:
                b_.copy_(sb[k])
        self.n += 1

    def save(self, path, final=False):
        T.atomic_torch_save({"model": self.m.state_dict(), "n": self.n, "decay": self.decay, "epoch": 0}, path)
        if final:
            with torch.no_grad():
                dist = float(sum(((p - q) ** 2).sum() for p, q in zip(self.m.parameters(), self.student.parameters())) ** 0.5)
            T.atomic_write_json(os.path.join(self.rd, "ema_log.json"), {"updates": self.n, "decay": self.decay, "param_l2_student_minus_ema": dist})


def main():
    ema_init = pop_arg("--ema-init"); decay = pop_arg("--ema-decay", 0.999, float); strong = pop_arg("--strong-aug", 1, int)
    rd = sys.argv[sys.argv.index("--run-dir") + 1]
    V2Set.STRONG = bool(strong)
    T.MixSet = V2Set; T.plan_epoch = plan_epoch; T.step_loss = step_loss
    h = hashlib.sha256(T.CHASH.encode()); h.update(open(os.path.join(_D, "train_v2.py"), "rb").read())
    h.update(f"ema={decay},strong={strong},ema_init={ema_init}".encode())
    T.CHASH = "v2-" + h.hexdigest()[:16]
    cur = sys.argv[sys.argv.index("--curriculum") + 1]
    _SPLIT_OF["split"] = np.load(cur)["split"]
    orig_build = T.build
    holder = {}

    def build(*a_, **k_):
        model, opt, info = orig_build(*a_, **k_)
        holder["ema"] = E = EMA(model, ema_init, decay, rd)
        st = opt.step

        def step(*sa, **sk):
            r = st(*sa, **sk); E.update(); return r
        opt.step = step
        info.update({"ema_decay": decay, "ema_init": ema_init, "strong_aug": bool(strong), "target_loss": "labelvar NLL, per-axis headroom weight"})
        return model, opt, info
    T.build = build
    orig_save = T.atomic_torch_save

    def save(obj, path):
        orig_save(obj, path)
        if str(path).endswith("resume.pt") and "ema" in holder and not str(path).endswith("ema_resume.pt"):
            holder["ema"].save(os.path.join(rd, "ema_resume.pt"))
    T.atomic_torch_save = save
    rc = T.main()
    if "ema" in holder:
        holder["ema"].save(os.path.join(rd, "ema.pth"), final=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
