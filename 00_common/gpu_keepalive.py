"""Light GPU activity while the round runs CPU-only phases (data extraction, cache build, fusion checks), so that Colab
does not release a GPU runtime that is about to need its GPU. Every 5 s it reads the GPU utilisation; only if it is
below 20 % (no real GPU work running) it runs ~1 s of matrix products (~200 MB of GPU memory). It never touches other
processes, files or RNGs. Stops after KEEPALIVE_MAX_H hours (default 24) or when /content/gpu_keepalive.stop exists.
Start:  nohup python gpu_keepalive.py > /content/gpu_keepalive.log 2>&1 &      Stop:  touch /content/gpu_keepalive.stop
"""
import os
import subprocess
import time

import torch

STOP = "/content/gpu_keepalive.stop"
MAX_H = float(os.environ.get("KEEPALIVE_MAX_H", 24))


def util():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return int(r.stdout.split()[0])
    except Exception:  # noqa: BLE001
        return 0


def main():
    if os.path.exists(STOP):
        os.remove(STOP)
    x = torch.randn(4096, 4096, device="cuda")
    t_end, n = time.time() + MAX_H * 3600, 0
    print(f"gpu_keepalive: started (max {MAX_H} h)", flush=True)
    while time.time() < t_end and not os.path.exists(STOP):
        if util() < 20:
            t0 = time.time()
            while time.time() - t0 < 1.0:
                y = x @ x
            torch.cuda.synchronize(); n += 1
            if n % 120 == 0:
                print(f"gpu_keepalive: {time.strftime('%H:%M:%S')} {n} bursts", flush=True)
        time.sleep(4)
    print("gpu_keepalive: stopped", flush=True)


if __name__ == "__main__":
    main()
