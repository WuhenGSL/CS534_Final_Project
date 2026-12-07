"""Model variants for ablations. 'official' = kitti.models.GeoFlowKITTI unchanged.

'aerial_only' (colleague's "remove ground image" run on ZOD): the cross-attention query is a set of
learned tokens shared by all images instead of the ground-image tokens; the ground EfficientNet and its
projection are removed. Everything else (aerial branch, cross-attention, pooling, coordinate MLP, heads,
loss) is the official module. The official network is built first and then modified, so all shared
parameters get bit-identical initialisation under the same seed; the learned query uses its own RNG so
the global random stream (q0 sampling, dropout) is unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from kitti.models import GeoFlowKITTI


class AerialOnlyGeoFlow(GeoFlowKITTI):
    def _fused(self, sat):
        sat_feats = self.sat_proj(self.sat_extractor(sat)[-1])
        sat_tokens = self.sat_pos_embed(sat_feats).flatten(2).permute(0, 2, 1)
        q = self.grd_query.expand(sat.shape[0], -1, -1)
        fused, _ = self.cross_attention(query=q, key=sat_tokens, value=sat_tokens)
        return fused.mean(dim=1)          # = official AdaptiveAvgPool1d over tokens

    def forward(self, sat, grd, coord):  # grd is ignored
        return self.decode(self._fused(sat), None, coord)

    @torch.no_grad()
    def extract_features(self, sat, grd):
        self.eval()
        return self._fused(sat), None


def build_model(kind: str = "official", pretrained: bool = True, d_model: int = 128,
                backbone: str = "efficientnet_b0", sat_size: int = 512):
    m = GeoFlowKITTI(d_model=d_model, backbone=backbone, sat_size=sat_size, pretrained=pretrained)
    if kind == "official":
        return m
    if kind == "aerial_only":
        n_tok = m.grd_feature_h * m.grd_feature_w          # 8 x 32 = 256 query tokens, as the ground grid
        del m.grd_extractor, m.grd_proj
        g = torch.Generator().manual_seed(12345)
        m.grd_query = nn.Parameter(torch.randn(1, n_tok, d_model, generator=g))   # nn.Embedding-style N(0,1)
        m.__class__ = AerialOnlyGeoFlow
        return m
    raise ValueError(kind)
