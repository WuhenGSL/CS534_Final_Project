"""Tier 2 (colab_efficient_runs_prompt §3.2): the official photometric augmentation moved to the GPU.

Official training transform (kitti.data._build_transform, augment=True), applied by PIL in the loader:
  Resize (no-op on cached sizes) -> ColorJitter(0.3, 0.3, 0.3) -> RandomGrayscale(0.2) -> RandomPosterize(0.2, 4 bits)
  -> GaussianBlur(kernel (1, 5), sigma U(0.1, 5)) -> ToTensor -> Normalize(ImageNet).
Here the loader worker DRAWS the parameters with the same torch RNG calls in the same order as the official transform
objects (so with equal per-sample seeds the parameters are identical), and the GPU APPLIES them with
torchvision.transforms.functional on uint8 CUDA tensors. Geometry stays the exact official PIL ops.
Pixel-level differences come only from PIL vs tensor rounding in ColorJitter / grayscale (blur and posterize use the same
tensor code path in torchvision for PIL inputs); measured and reported by v_checks dataset (Tier-2 validation).
Parameter vector per image (10 floats): fn_idx[4], brightness, contrast, saturation, grayscale flag, posterize flag, sigma.
"""
from __future__ import annotations

import torch

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def draw_params(tf):
    """Consume the torch RNG exactly as tf (official Compose, augment=True) would, and return the parameters."""
    from torchvision import transforms as T
    ts = tf.transforms
    cj = next(t for t in ts if isinstance(t, T.ColorJitter))
    gs = next(t for t in ts if isinstance(t, T.RandomGrayscale))
    po = next(t for t in ts if isinstance(t, T.RandomPosterize))
    gb = next(t for t in ts if isinstance(t, T.GaussianBlur))
    order = [type(t) for t in ts]
    assert order.index(T.ColorJitter) < order.index(T.RandomGrayscale) < order.index(T.RandomPosterize) < order.index(T.GaussianBlur)
    fn_idx, b, c, s, h = cj.get_params(cj.brightness, cj.contrast, cj.saturation, cj.hue)
    assert h is None
    gray = float(torch.rand(1) < gs.p)
    post = float(torch.rand(1).item() < po.p)
    assert po.bits == 4 and tuple(gb.kernel_size) == (1, 5)
    sigma = gb.get_params(gb.sigma[0], gb.sigma[1])
    p = torch.tensor([float(x) for x in fn_idx.tolist()] + [float(b), float(c), float(s), gray, post, float(sigma)], dtype=torch.float64)
    return p


@torch.no_grad()
def apply(x_u8, P):
    """x_u8 (B,3,H,W) uint8 on the GPU, P (B,10) parameters -> normalised float32 (B,3,H,W)."""
    import torchvision.transforms.functional as TF
    out = []
    P = P.cpu().tolist()
    for k in range(x_u8.shape[0]):
        img = x_u8[k]; p = P[k]
        if not any(p):                      # no augmentation (parameters not drawn)
            out.append(img); continue
        for fn in p[:4]:
            fn = int(fn)
            if fn == 0:
                img = TF.adjust_brightness(img, p[4])
            elif fn == 1:
                img = TF.adjust_contrast(img, p[5])
            elif fn == 2:
                img = TF.adjust_saturation(img, p[6])
        if p[7] > 0.5:
            img = TF.rgb_to_grayscale(img, num_output_channels=3)
        if p[8] > 0.5:
            img = TF.posterize(img, 4)
        img = TF.gaussian_blur(img, [1, 5], [p[9], p[9]])
        out.append(img)
    x = torch.stack(out).float().div(255)
    return x.sub(MEAN.to(x.device)).div(STD.to(x.device))


@torch.no_grad()
def normalise(x_u8):
    x = x_u8.float().div(255)
    return x.sub(MEAN.to(x.device)).div(STD.to(x.device))
