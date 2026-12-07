"""Shared infrastructure for round V1-main (Colab; derived from the L1 kit): paths, atomic I/O, hardware meta, heartbeat, progress, eval guard.

Rules implemented (colab_efficient_runs_prompt.md): atomic writes (§4.4), heartbeat with nvidia-smi every 60 s and a
low-utilisation warning (§3.4), progress.json per unit (§5), resumable units keyed by code hash + checkpoint sha (§4.3),
eval-mode context manager (§4.2), hardware record per session/resume (§4.5).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROUND = os.environ.get("V_ROUND", "v1_round1")
CVL_ROOT = Path(os.environ.get("CVL_ROOT", "/content/drive/MyDrive/CVL"))
RUNS = Path(os.environ.get("RUNS", str(CVL_ROOT / "geoflow_kitti_runs")))
BUNDLE_DIR = Path(os.environ.get("BUNDLE_DIR", str(CVL_ROOT / "geoflow_kitti_repro")))
KITTI_ROOT = Path(os.environ.get("KITTI_ROOT", "/content/KITTI"))
GEOFLOW_DIR = Path(os.environ.get("GEOFLOW_DIR", "/content/GeoFlow"))
SMOKE = os.environ.get("SMOKE", "0") == "1"
OUT = RUNS / ROUND / ("smoke" if SMOKE else "full")      # on Drive
LOCAL = Path(os.environ.get("V_LOCAL", "/content/v1_local")) / ("smoke" if SMOKE else "full")  # VM disk (caches, never on Drive)
SPLITS = ("train", "test1", "test2")
TAG = "[V1]"


def log(msg: str) -> None:
    print(f"{TAG} {time.strftime('%H:%M:%S')} {msg}", flush=True)


def fail(check: str, msg: str, code: int = 2) -> None:
    log(f"CHECK FAILED [{check}]: {msg}")
    sys.exit(code)


# ---------------------------------------------------------------- atomic I/O
def _tmp(path: Path) -> Path:
    """Per-process / per-thread temp name: two writers of the same file (e.g. the heartbeat, written by stages that
    run in parallel) must never share one .tmp, or one os.replace fails with FileNotFoundError."""
    return path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def atomic_write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def atomic_torch_save(obj, path) -> None:
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_npz(path, **arrays) -> None:
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def atomic_copy(src, dst) -> None:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(dst)
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def code_hash(*files) -> str:
    """Hash of the given source files (default: this module + the caller's main script)."""
    h = hashlib.sha256()
    for f in sorted({str(Path(x).resolve()) for x in files}):
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- hardware
def _cmd(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def hardware_meta() -> dict:
    meta = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "nproc": os.cpu_count(),
        "free_disk_content_gb": round(shutil.disk_usage("/content").free / 1e9, 1) if Path("/content").exists() else None,
        "mem_total_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
        "nvidia_smi": _cmd("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
    }
    try:
        import torch
        meta.update(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else None,
        )
    except ImportError:
        pass
    return meta


def record_session(tag: str) -> dict:
    """Append this session / resume to run_meta.json (§4.5)."""
    path = OUT / "run_meta.json"
    data = read_json(path, {"sessions": []})
    m = hardware_meta()
    m["tag"] = tag
    data["sessions"].append(m)
    atomic_write_json(path, data)
    return m


def set_torch_flags() -> None:
    """Allowed flags only (§3.2): cudnn.benchmark on; TF32 left at PyTorch defaults (matmul off, cuDNN conv on),
    identical to earlier rounds. No AMP, no torch.compile."""
    import torch
    torch.backends.cudnn.benchmark = True
    assert torch.backends.cuda.matmul.allow_tf32 is False, "matmul TF32 must stay at default (off)"


# ---------------------------------------------------------------- heartbeat / progress
def gpu_query():
    s = _cmd("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits")
    try:
        u, m = s.splitlines()[0].split(",")
        return int(u), int(m)
    except Exception:  # noqa: BLE001
        return None, None


class Heartbeat:
    """Rewrites OUT/heartbeat.json every 60 s (atomic). Warns if GPU util < 70 % for 10 min in a GPU stage."""

    def __init__(self, stage: str, gpu_stage: bool, period: float = 60.0):
        self.stage, self.gpu_stage, self.period = stage, gpu_stage, period
        self.status: dict = {}
        self._low_since = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=5)
        self.write()

    def update(self, **kw) -> None:
        self.status.update(kw)

    def write(self) -> None:
        util, mem = gpu_query() if self.gpu_stage else (None, None)
        now = time.time()
        if self.gpu_stage and util is not None:
            if util < 70:
                self._low_since = self._low_since or now
                if now - self._low_since > 600:
                    log(f"WARNING GPU util {util}% < 70% for {int((now - self._low_since) / 60)} min in stage "
                        f"{self.stage}; bottleneck: {self.status.get('bottleneck', 'loader/CPU (see loader_wait_share)')}")
            else:
                self._low_since = None
        hb = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "unix": now, "stage": self.stage,
              "gpu_util": util, "gpu_mem_mb": mem, **self.status}
        atomic_write_json(OUT / "heartbeat.json", hb)

    def _run(self):
        while not self._stop.wait(self.period):
            try:
                self.write()
            except Exception as e:  # noqa: BLE001
                log(f"heartbeat error {e}")


class Progress:
    """progress.json for unit-based passes: done / total and mean unit time (§5)."""

    def __init__(self, stage: str, total: int):
        self.stage, self.total, self.done, self.times = stage, total, 0, []
        self._t0 = time.time()

    def unit_done(self, skipped: bool = False) -> None:
        t = time.time()
        if not skipped:
            self.times.append(t - self._t0)
        self._t0 = t
        self.done += 1
        mean = sum(self.times) / len(self.times) if self.times else None
        eta = mean * (self.total - self.done) if mean else None
        atomic_write_json(OUT / "progress.json", {
            "stage": self.stage, "done": self.done, "total": self.total,
            "mean_unit_s": mean, "eta_min": eta / 60 if eta else None,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")})


class StepTimer:
    """Mean step time over the last 50 steps (first step of an epoch excluded) and loader-wait share (§3.4)."""

    def __init__(self, window: int = 50):
        self.window, self.steps, self.waits = window, [], []

    def add(self, step_s: float, wait_s: float, first_of_epoch: bool) -> None:
        if first_of_epoch:
            return
        self.steps = (self.steps + [step_s])[-self.window:]
        self.waits = (self.waits + [wait_s])[-self.window:]

    @property
    def mean(self):
        return sum(self.steps) / len(self.steps) if self.steps else None

    @property
    def wait_share(self):
        return sum(self.waits) / max(sum(self.steps), 1e-9) if self.steps else None


# ---------------------------------------------------------------- units / model mode
def unit_done(path, chash: str, ckpt_sha: str = "") -> bool:
    """A unit is skipped only if its final file exists AND its meta matches the current code / checkpoint (§4.3)."""
    meta = read_json(str(path) + ".meta.json")
    return Path(path).exists() and meta is not None and meta.get("code") == chash and meta.get("ckpt") == ckpt_sha


def mark_unit(path, chash: str, ckpt_sha: str = "", **extra) -> None:
    atomic_write_json(str(path) + ".meta.json", {"code": chash, "ckpt": ckpt_sha, **extra})


@contextlib.contextmanager
def eval_mode(*models):
    """Enter eval() for all models, assert no submodule is training, restore previous modes afterwards (§4.2)."""
    prev = [[(m_, m_.training) for m_ in m.modules()] for m in models]
    for m in models:
        m.eval()
        assert not any(x.training for x in m.modules()), "a submodule is still in training mode"
    try:
        yield
    finally:
        for p in prev:
            for m_, tr in p:
                m_.train(tr)


# ---------------------------------------------------------------- round constants
M = 20.0                 # metres per normalised unit (official shift range 20 m)
SEED = 42
FOLDS = {"A": ["2011_09_26_drive_0005_sync", "2011_09_26_drive_0039_sync", "2011_09_26_drive_0057_sync", "2011_09_26_drive_0101_sync"],
         "B": ["2011_09_28_drive_0037_sync", "2011_09_29_drive_0071_sync", "2011_09_30_drive_0020_sync", "2011_10_03_drive_0027_sync"]}
OTHER = {"A": "B", "B": "A"}
STREAM = {"source": 1, "target": 2, "eval": 9}


def drive_of(name: str) -> str:
    return name[11:37]


def env_path(name: str, default=None) -> Path:
    v = os.environ.get(name, default)
    if v is None:
        fail("env", f"environment variable {name} not set (run_params.env)")
    return Path(v)


# ---------------------------------------------------------------- seeding (§4.1: per sample and per step)
def sub_seed(*keys) -> int:
    import numpy as np
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1, np.uint32)[0])


def seed_everything(*keys) -> None:
    import random
    import numpy as np
    s = np.random.SeedSequence([int(k) for k in keys]).generate_state(3, np.uint32)
    random.seed(int(s[0])); np.random.seed(int(s[1]))
    try:
        import torch
        torch.manual_seed(int(s[2]))
    except ImportError:
        pass


def rng_state() -> dict:
    import random
    import numpy as np
    import torch
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    import random
    import numpy as np
    import torch
    random.setstate(st["python"]); np.random.set_state(st["numpy"]); torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


# ---------------------------------------------------------------- metrics (official error definition)
def official_errors(pred_m, gt_m, theta_norm, rot_deg=10.0):
    """numpy (N,2) crop metres; identical to kitti.engine.evaluate_localization (yaw = theta * rotation_range)."""
    import numpy as np
    pred_m, gt_m, theta_norm = (np.asarray(x, np.float64) for x in (pred_m, gt_m, theta_norm))
    ex, ey = pred_m[:, 0] - gt_m[:, 0], pred_m[:, 1] - gt_m[:, 1]
    yaw = np.deg2rad(theta_norm * rot_deg); c, s = np.cos(-yaw), np.sin(-yaw)
    lon = np.abs(ex * c - ey * s); lat = np.abs(ex * s + ey * c)
    return np.sqrt(ex ** 2 + ey ** 2), lat, lon


def metrics(tot, lat, lon) -> dict:
    import numpy as np
    tot, lat, lon = (np.asarray(x, np.float64) for x in (tot, lat, lon))
    r = lambda x, k: float((x <= k).mean() * 100) if len(x) else None
    out = {"mean": float(tot.mean()) if len(tot) else None, "median": float(np.median(tot)) if len(tot) else None,
           "r1": r(tot, 1), "r3": r(tot, 3), "r5": r(tot, 5), "n": int(len(tot))}
    for nm, x in (("lat", lat), ("lon", lon)):
        out.update({f"{nm}_mae": float(x.mean()) if len(x) else None, f"{nm}_r1": r(x, 1), f"{nm}_r3": r(x, 3), f"{nm}_r5": r(x, 5)})
    return out


def spearman(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_ci(diff, groups, n_boot=2000, seed=0) -> dict:
    """Paired contrast (per-sample differences): sample bootstrap + drive-cluster bootstrap (§6)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, np.float64); groups = np.asarray(groups)
    out = {"mean_diff": float(diff.mean()), "n": int(len(diff))}
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    s = diff[idx].mean(1); out["sample_ci"] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
    ug = sorted(set(groups.tolist())); gi = {g: np.flatnonzero(groups == g) for g in ug}
    sums = np.array([diff[gi[g]].sum() for g in ug]); cnts = np.array([len(gi[g]) for g in ug])
    b = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    s = sums[b].sum(1) / cnts[b].sum(1)
    out["drive_ci"] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
    out["n_drives"] = len(ug)
    out["per_drive_mean_diff"] = {g: float(diff[gi[g]].mean()) for g in ug}
    out["drive_equal_diff"] = float(np.mean([diff[gi[g]].mean() for g in ug]))
    return out


def resolve_ckpt(p: str) -> str:
    """Stored Lambda paths -> $CVL_ROOT."""
    root = str(CVL_ROOT)
    for old in ("/home/ubuntu/CVL", "/lambda/nfs/CVL"):
        if p.startswith(old):
            p = root + p[len(old):]
    return p
