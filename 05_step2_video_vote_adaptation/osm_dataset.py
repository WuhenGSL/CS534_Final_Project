"""O1 round: datasets that stack 8 binary OSM channels onto the satellite tile BEFORE the official crop / shift / rotate.

The OSM raster of each frame is stored bit-packed (bit k = channel k+1) as an 'L' PNG in the native satellite-tile
frame (north-up, same centre, same size, same metres-per-pixel), at <osm_root>/<satmap relative path>. Nearest-neighbour
storage keeps the files small; at load time the bits are unpacked into three 3-band 0/255 images, which go through the
IDENTICAL official op calls as the RGB tile (same parameters, same resampling: bilinear affine, default rotate) and
are re-binarised at 128. (Pure nearest resampling misaligned a marker by up to 1.1 px; this scheme passes the 0.5 px test.)
Subclasses of the official datasets; the official files are not modified. Output sat tensor: (3 + 8, 512, 512),
RGB normalised as official, OSM channels in {0, 1}. mode 'osm' zeroes the RGB channels (= mean colour) at data level.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from kitti import utils
from kitti.data import (GRDIMAGE_DIR, LEFT_COLOR_CAMERA_DIR, SatGrdDataset, SatGrdDatasetTest, _build_transform,
                        _load_heading, _load_left_camera_intrinsics, _load_rgb_image)

N_OSM = 8
CHANNELS = ["road", "footway", "building", "parking", "vegetation_water", "crossing", "traffic_control", "vertical"]


def ops(img, heading, shift_x, shift_y, theta, mpp, P_lon, P_lat, rot_range, side, nearest):
    """Official op sequence of kitti.data (rotate -> camera/GPS shift -> random shift -> rotate -> centre crop).
    nearest=False reproduces the official RGB calls exactly (rotate default resample, AFFINE bilinear)."""
    rs = Image.NEAREST if nearest else Image.BILINEAR
    sat_rot = img.rotate(-heading / np.pi * 180) if not nearest else img.rotate(-heading / np.pi * 180, resample=Image.NEAREST)
    al = sat_rot.transform(sat_rot.size, Image.AFFINE, (1, 0, utils.CameraGPS_shift_left[0] / mpp, 0, 1, utils.CameraGPS_shift_left[1] / mpp), resample=rs)
    sh = al.transform(al.size, Image.AFFINE, (1, 0, shift_x * P_lon, 0, 1, -shift_y * P_lat), resample=rs)
    rr = sh.rotate(theta * rot_range) if not nearest else sh.rotate(theta * rot_range, resample=Image.NEAREST)
    return TF.center_crop(rr, side)


def unpack(img_l):
    a = np.asarray(img_l, np.uint8)
    return torch.from_numpy(np.stack([(a >> k) & 1 for k in range(N_OSM)]).astype(np.float32))


def osm_ops(img_l, *a):
    """Packed OSM tile -> (8, side, side) binary tensor through the official RGB op sequence."""
    bits = np.stack([((np.asarray(img_l, np.uint8) >> k) & 1) * 255 for k in range(N_OSM)] + [np.zeros_like(np.asarray(img_l))], -1).astype(np.uint8)
    out = [np.asarray(ops(Image.fromarray(bits[..., 3 * i:3 * i + 3], "RGB"), *a, nearest=False)) for i in range(3)]
    return torch.from_numpy((np.concatenate(out, -1)[..., :N_OSM] >= 128).transpose(2, 0, 1).astype(np.float32))


def load_osm(osm_root, file_name):
    with Image.open(os.path.join(osm_root, file_name)) as im:
        return im.convert("L")


class OSMTrainDataset(SatGrdDataset):
    """Official SatGrdDataset.__getitem__ (same np.random draws in the same order) + OSM channels."""

    def __init__(self, *args, osm_root=None, mode="rgb+osm", **kw):
        super().__init__(*args, **kw); self.osm_root, self.mode = osm_root, mode

    def __getitem__(self, idx):
        file_name = self.file_name[idx]; day_dir, drive_dir, image_no = file_name[:10], file_name[:38], file_name[38:]
        left_camera_k = _load_left_camera_intrinsics(self.root, day_dir)
        heading = _load_heading(self.root, drive_dir, image_no)
        with Image.open(os.path.join(self.root, self.satmap_dir, file_name), "r") as s:
            sat = s.convert("RGB")
        grd_img = _load_rgb_image(os.path.join(self.root, self.grdimage_dir, drive_dir, LEFT_COLOR_CAMERA_DIR, image_no.lower()), self.grdimage_transform)
        osm = load_osm(self.osm_root, file_name)
        gt_shift_x = np.random.uniform(-1, 1); gt_shift_y = np.random.uniform(-1, 1); theta = np.random.uniform(-1, 1)
        a = (heading, gt_shift_x, gt_shift_y, theta, self.meter_per_pixel, self.shift_range_pixels_lon, self.shift_range_pixels_lat,
             self.rotation_range, utils.SatMap_process_sidelength)
        rgb = ops(sat, *a, nearest=False); o = osm_ops(osm, *a)
        rgb = self.satmap_transform(rgb) if self.satmap_transform is not None else TF.to_tensor(rgb)
        if self.mode == "osm":
            rgb = torch.zeros_like(rgb)
        gx, gy = self.generate_correlation_GTXY(gt_shift_x, gt_shift_y, theta)
        return (torch.cat((rgb, o), 0), left_camera_k, grd_img, torch.tensor(gx, dtype=torch.float32).reshape(1),
                torch.tensor(gy, dtype=torch.float32).reshape(1), torch.tensor(theta, dtype=torch.float32).reshape(1), file_name)


class OSMTestDataset(SatGrdDatasetTest):
    """Official SatGrdDatasetTest.__getitem__ (fixed perturbations from the file) + OSM channels."""

    def __init__(self, *args, osm_root=None, mode="rgb+osm", **kw):
        super().__init__(*args, **kw); self.osm_root, self.mode = osm_root, mode

    def __getitem__(self, idx):
        file_name, gsx, gsy, theta = self.file_name[idx].split(" ")
        day_dir, drive_dir, image_no = file_name[:10], file_name[:38], file_name[38:]
        left_camera_k = _load_left_camera_intrinsics(self.root, day_dir)
        heading = _load_heading(self.root, drive_dir, image_no)
        with Image.open(os.path.join(self.root, self.satmap_dir, file_name), "r") as s:
            sat = s.convert("RGB")
        grd_img = _load_rgb_image(os.path.join(self.root, self.grdimage_dir, drive_dir, LEFT_COLOR_CAMERA_DIR, image_no.lower()), self.grdimage_transform)
        osm = load_osm(self.osm_root, file_name)
        gsx, gsy, theta = -float(gsx), -float(gsy), float(theta)
        a = (heading, gsx, gsy, theta, self.meter_per_pixel, self.shift_range_pixels_lon, self.shift_range_pixels_lat,
             self.rotation_range, utils.SatMap_process_sidelength)
        rgb = ops(sat, *a, nearest=False); o = osm_ops(osm, *a)
        rgb = self.satmap_transform(rgb) if self.satmap_transform is not None else TF.to_tensor(rgb)
        if self.mode == "osm":
            rgb = torch.zeros_like(rgb)
        gx, gy = self.generate_correlation_GTXY(gsx, gsy, theta)
        return (torch.cat((rgb, o), 0), left_camera_k, grd_img, torch.tensor(gx, dtype=torch.float32).reshape(1),
                torch.tensor(gy, dtype=torch.float32).reshape(1), torch.tensor(theta, dtype=torch.float32).reshape(1), file_name)


def train_dataset(root, file_path, osm_root, mode, augment=True):
    side = utils.get_process_satmap_sidelength()
    return OSMTrainDataset(root=root, file=file_path, transform=(_build_transform((side, side), augment), _build_transform((256, 1024), augment)),
                           osm_root=osm_root, mode=mode)


def test_loader(root, file_path, osm_root, mode, batch_size=32, num_workers=16):
    side = utils.get_process_satmap_sidelength()
    ds = OSMTestDataset(root=root, file=file_path, transform=(_build_transform((side, side), False), _build_transform((256, 1024), False)),
                        osm_root=osm_root, mode=mode)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=num_workers, drop_last=False)


def marker_test(n=100, size=512, seed=0, mpp=0.19580):
    """Synthetic dot drawn in RGB and in an OSM bit at the same native pixel; after the shared ops (random heading,
    shift, rotation) the two centroids must coincide. Returns max |difference| in px."""
    rng = np.random.default_rng(seed); worst = 0.0; P = 20.0 / mpp
    for _ in range(n):
        x, y = rng.integers(180, 330, 2)
        rgb = np.zeros((size, size, 3), np.uint8); rgb[y - 2:y + 3, x - 2:x + 3] = 255
        o = np.zeros((size, size), np.uint8); o[y - 2:y + 3, x - 2:x + 3] = 1 << 5
        h, gx, gy, th = rng.uniform(-np.pi, np.pi), *rng.uniform(-0.6, 0.6, 3)
        a = (h, gx, gy, th, mpp, P, P, 10.0, size)
        R = np.asarray(ops(Image.fromarray(rgb), *a, nearest=False))[..., 0].astype(float)
        O = osm_ops(Image.fromarray(o, "L"), *a)[5].numpy()
        if R.sum() == 0 or O.sum() == 0:
            continue
        cen = lambda A: np.array([(A.sum(0) * (np.arange(size) + 0.5)).sum() / A.sum(), (A.sum(1) * (np.arange(size) + 0.5)).sum() / A.sum()])
        worst = max(worst, float(np.abs(cen(R) - cen(O)).max()))
    return worst
