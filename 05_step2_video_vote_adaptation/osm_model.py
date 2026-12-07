"""O1 round: aerial stem extension (3 -> 3 + 8 input channels) and modality dropout.

The official sat_extractor.conv_stem (Conv2d 3 -> 32, k3 s2, no bias) is wrapped: out = stem_rgb(x[:, :3]) + stem_osm(x[:, 3:]),
stem_osm has the same geometry and is zero-initialised, so the extended model equals the original at step 0 (exactly, by
linearity of the convolution). stem_osm parameters are "new module" parameters (lr 1e-4). The wrapper is installed AFTER
loading the official checkpoint and AFTER GeoFlowD computed its grid origin (which counts strided convs).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from osm_dataset import N_OSM


class StemExt(nn.Module):
    def __init__(self, stem: nn.Conv2d, n_extra: int = N_OSM):
        super().__init__()
        assert isinstance(stem, nn.Conv2d) and stem.in_channels == 3 and stem.bias is None
        self.rgb = stem
        self.osm = nn.Conv2d(n_extra, stem.out_channels, stem.kernel_size, stride=stem.stride, padding=stem.padding,
                             dilation=stem.dilation, bias=False)
        nn.init.zeros_(self.osm.weight)

    def forward(self, x):
        return self.rgb(x[:, :3]) + self.osm(x[:, 3:])


def extend_stem(geoflow_d):
    ext = geoflow_d.base.sat_extractor
    ext.conv_stem = StemExt(ext.conv_stem)
    return [n for n, _ in geoflow_d.named_parameters() if ".conv_stem.osm." in n]


def modality_dropout(sat, rng, p_rgb=0.25, p_osm=0.25):
    """One decision per optimiser step: drop RGB (p 0.25) or OSM (p 0.25), never both. Returns (sat, tag)."""
    u = rng.uniform()
    if u < p_rgb:
        sat = sat.clone(); sat[:, :3] = 0; return sat, "rgb_dropped"
    if u < p_rgb + p_osm:
        sat = sat.clone(); sat[:, 3:] = 0; return sat, "osm_dropped"
    return sat, "none"
