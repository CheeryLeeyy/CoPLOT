"""
Point Transformer - V3 Mode1
Pointcept detached version

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import sys
import time
from functools import partial
from xml.sax.handler import feature_string_interning

import numpy as np
from addict import Dict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv
import torch_scatter
from timm.models.layers import DropPath
from collections import OrderedDict



try:
    import flash_attn
except ImportError:
    flash_attn = None

from .serialization import encode



from opencood.models.sub_modules.mamba_custom import MixerModel


class SparseVoxelFFT3D(nn.Module):
    def __init__(self, dim, d_state=16, num_blocks=4, scale=0.02, down_rate=4):
        super().__init__()
        # Parameters
        self.dim = dim
        self.num_blocks = num_blocks
        self.block_size = dim // num_blocks
        self.sparsity_threshold = 0.01
        self.down_rate = down_rate

        # Depthwise 3D convolutions for downsampling in X,Y planes
        if self.down_rate > 1:
            self.down3d = nn.Conv3d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=(1, self.down_rate, self.down_rate),
                stride=(1, self.down_rate, self.down_rate),
                padding=(0, 0, 0),
                groups=dim,
                # bias=False,
            )
        else:
            self.down3d = None

        # Complex linear transform weights (real/imag parts)
        self.weight1 = nn.Parameter(torch.randn(2, num_blocks, self.block_size, self.block_size) * scale)
        self.bias1 = nn.Parameter(torch.randn(2, num_blocks, self.block_size) * scale)
        self.weight2 = nn.Parameter(torch.randn(2, num_blocks, self.block_size, self.block_size) * scale)
        self.bias2 = nn.Parameter(torch.randn(2, num_blocks, self.block_size) * scale)

        # Output MLP
        self.out_layer = nn.Sequential(
            nn.Linear(dim, d_state),
            nn.LayerNorm(d_state),
            nn.LeakyReLU(inplace=True),
        )

        self.grid = None

    def multiply(self, x, w):
        # x: [..., b, d], w: [b, d, k] -> out [..., b, k]
        return torch.einsum("...bd,bdk->...bk", x, w)

    def forward(self, feat, grid_coord, batch, grid_size=None):
        # feat: [M, D], grid_coord: [M,3], batch: [M]
        device = feat.device
        B = int(batch.max()) + 1
        D = self.dim
        Z = grid_size[-1].item()
        out = torch.empty_like(feat)

        X, Y, Z = grid_size.tolist()

        for b in range(B):
            mask = (batch == b)
            if not mask.any():
                continue

            coords = grid_coord[mask]
            vals = feat[mask]

            # Compute dynamic grid size
            # keep global Z_max
            # xy_min = coords[:, :2].min(dim=0).values
            # xy_max = coords[:, :2].max(dim=0).values
            # X = (xy_max[0] - xy_min[0]).item() + 1
            # Y = (xy_max[1] - xy_min[1]).item() + 1


            if self.down_rate > 1:
                X = ((X + self.down_rate - 1) // self.down_rate) * self.down_rate
                Y = ((Y + self.down_rate - 1) // self.down_rate) * self.down_rate
                # print(f"{self.down_rate=}, {X=}, {Y=}, {Z=}")

            # local integer coords
            locs_x = coords[:, 0].long()
            locs_y = coords[:, 1].long()
            locs_z = coords[:, 2].long()

            # Construct dense grid
            if self.grid is None:
                self.grid = torch.zeros(X, Y, Z, D, device=device)
            # grid = torch.zeros(X, Y, Z, D, device=device)
            grid = self.grid * 0 + 0.0001
            grid[locs_x, locs_y, locs_z] = vals

            # Decide whether to apply downsampling
            apply_ds = (self.down_rate > 1 and X / self.down_rate > 50 and Y / self.down_rate > 20)
            if apply_ds:
                # Prepare for Conv3d: [1, D, Z, X, Y]
                grid_n = grid.permute(3, 2, 0, 1).unsqueeze(0)
                ds = self.down3d(grid_n)
                # reshape to [X2, Y2, Z, D]
                _, C, Z, X2, Y2 = ds.shape
                # permute: from [C,Z,X2,Y2] to [X2,Y2,Z,C]
                grid = ds.squeeze(0).permute(2, 3, 1, 0)
            else:
                X2, Y2 = X, Y

            x = grid.view(X2, Y2, Z, self.num_blocks, self.block_size)

            # 3D FFT
            # freq = torch.fft.fftn(x, dim=(0, 1, 2), norm='ortho')
            freq = torch.fft.fftn(x, dim=(2), norm='ortho')
            # Complex transform layer1 + ReLU
            r1 = F.relu(
                self.multiply(freq.real, self.weight1[0]) -
                self.multiply(freq.imag, self.weight1[1]) + self.bias1[0]
            )
            i1 = F.relu(
                self.multiply(freq.real, self.weight1[1]) +
                self.multiply(freq.imag, self.weight1[0]) + self.bias1[1]
            )
            # Complex transform layer2
            r2 = self.multiply(r1, self.weight2[0]) - self.multiply(i1, self.weight2[1]) + self.bias2[0]
            i2 = self.multiply(r1, self.weight2[1]) + self.multiply(i1, self.weight2[0]) + self.bias2[1]

            # Reconstruct complex + sparsity
            z = torch.stack([r2, i2], dim=-1)
            if self.sparsity_threshold:
                z = F.softshrink(z, lambd=self.sparsity_threshold)
            z = torch.view_as_complex(z)
            out_grid = torch.abs(z).view(X2, Y2, Z, D)

            # # Inverse reshape and optional upsample
            # if apply_ds:
            #     tmp = out_grid.permute(3, 2, 0, 1).unsqueeze(0)
            #     up = F.interpolate(tmp, size=(Z, X, Y), mode='trilinear', align_corners=False)
            #     out_grid = up.squeeze(0).permute(2, 3, 1, 0)

            if apply_ds:
                xs, ys = locs_x // self.down_rate, locs_y // self.down_rate
            else:
                xs, ys = locs_x, locs_y

            # Gather sparse output
            out_vals = out_grid[xs, ys, locs_z]
            out[mask] = out_vals

        # Final MLP
        out = self.out_layer(out)
        return out, None


# class SparseVoxelFFT3D(nn.Module):
#     def __init__(self, dim, d_state=16, num_blocks=4, scale=0.02, down_rate=8):
#         super().__init__()
#         # Parameters
#         self.dim = dim
#         self.num_blocks = num_blocks
#         self.block_size = dim // num_blocks
#         self.sparsity_threshold = 0.01
#         self.down_rate = down_rate
#
#         # Depthwise 3D convolutions for downsampling in X,Y planes
#         if self.down_rate > 1:
#             self.down3d = nn.Conv3d(
#                 in_channels=dim,
#                 out_channels=dim,
#                 kernel_size=(1, self.down_rate, self.down_rate),
#                 stride=(1, self.down_rate, self.down_rate),
#                 padding=(0, 0, 0),
#                 groups=dim,
#                 # bias=False,
#             )
#         else:
#             self.down3d = None
#
#         # Complex linear transform weights (real/imag parts)
#         self.weight1 = nn.Parameter(torch.randn(2, num_blocks, self.block_size, self.block_size) * scale)
#         self.bias1 = nn.Parameter(torch.randn(2, num_blocks, self.block_size) * scale)
#         self.weight2 = nn.Parameter(torch.randn(2, num_blocks, self.block_size, self.block_size) * scale)
#         self.bias2 = nn.Parameter(torch.randn(2, num_blocks, self.block_size) * scale)
#
#         # Output MLP
#         self.out_layer = nn.Sequential(
#             nn.Linear(dim, d_state),
#             nn.LayerNorm(d_state),
#             nn.LeakyReLU(inplace=True),
#         )
#
#     def multiply(self, x, w):
#         # x: [..., b, d], w: [b, d, k] -> out [..., b, k]
#         return torch.einsum("...bd,bdk->...bk", x, w)
#
#     def forward(self, feat, grid_coord, batch, grid_size=None):
#         # feat: [M, D], grid_coord: [M,3], batch: [M]
#         device = feat.device
#         B = int(batch.max()) + 1
#         D = self.dim
#         Z = grid_size[-1].item()
#         out = torch.empty_like(feat)
#
#         for b in range(B):
#             mask = (batch == b)
#             if not mask.any():
#                 continue
#
#             coords = grid_coord[mask]
#             vals = feat[mask]
#
#             # Compute dynamic grid size
#             # keep global Z_max
#             xy_min = coords[:, :2].min(dim=0).values
#             xy_max = coords[:, :2].max(dim=0).values
#             X = (xy_max[0] - xy_min[0]).item() + 1
#             Y = (xy_max[1] - xy_min[1]).item() + 1
#
#             if self.down_rate > 1:
#                 X = ((X + self.down_rate - 1) // self.down_rate) * self.down_rate
#                 Y = ((Y + self.down_rate - 1) // self.down_rate) * self.down_rate
#                 # print(f"{self.down_rate=}, {X=}, {Y=}, {Z=}")
#
#             # local integer coords
#             locs_x = (coords[:, 0] - xy_min[0]).long()
#             locs_y = (coords[:, 1] - xy_min[1]).long()
#             locs_z = coords[:, 2].long()
#
#             # Construct dense grid
#             grid = torch.zeros(X, Y, Z, D, device=device)
#             grid[locs_x, locs_y, locs_z] = vals
#
#             # Decide whether to apply downsampling
#             apply_ds = (self.down_rate > 1 and X / self.down_rate > 50 and Y / self.down_rate > 20)
#             if apply_ds:
#                 # Prepare for Conv3d: [1, D, Z, X, Y]
#                 grid_n = grid.permute(3, 2, 0, 1).unsqueeze(0)
#                 ds = self.down3d(grid_n)
#                 # reshape to [X2, Y2, Z, D]
#                 _, C, Z, X2, Y2 = ds.shape
#                 # permute: from [C,Z,X2,Y2] to [X2,Y2,Z,C]
#                 grid = ds.squeeze(0).permute(2, 3, 1, 0)
#             else:
#                 X2, Y2 = X, Y
#
#             x = grid.view(X2, Y2, Z, self.num_blocks, self.block_size)
#
#             # 3D FFT
#             freq = torch.fft.fftn(x, dim=(0, 1, 2), norm='ortho')
#             # Complex transform layer1 + ReLU
#             r1 = F.relu(
#                 self.multiply(freq.real, self.weight1[0]) -
#                 self.multiply(freq.imag, self.weight1[1]) + self.bias1[0]
#             )
#             i1 = F.relu(
#                 self.multiply(freq.real, self.weight1[1]) +
#                 self.multiply(freq.imag, self.weight1[0]) + self.bias1[1]
#             )
#             # Complex transform layer2
#             r2 = self.multiply(r1, self.weight2[0]) - self.multiply(i1, self.weight2[1]) + self.bias2[0]
#             i2 = self.multiply(r1, self.weight2[1]) + self.multiply(i1, self.weight2[0]) + self.bias2[1]
#
#             # Reconstruct complex + sparsity
#             z = torch.stack([r2, i2], dim=-1)
#             if self.sparsity_threshold:
#                 z = F.softshrink(z, lambd=self.sparsity_threshold)
#             z = torch.view_as_complex(z)
#             out_grid = torch.abs(z).view(X2, Y2, Z, D)
#
#             # # Inverse reshape and optional upsample
#             # if apply_ds:
#             #     tmp = out_grid.permute(3, 2, 0, 1).unsqueeze(0)
#             #     up = F.interpolate(tmp, size=(Z, X, Y), mode='trilinear', align_corners=False)
#             #     out_grid = up.squeeze(0).permute(2, 3, 1, 0)
#
#             if apply_ds:
#                 xs, ys = locs_x // self.down_rate, locs_y // self.down_rate
#             else:
#                 xs, ys = locs_x, locs_y
#
#             # Gather sparse output
#             out_vals = out_grid[xs, ys, locs_z]
#             out[mask] = out_vals
#
#         # Final MLP
#         out = self.out_layer(out)
#         return out, None




# class SparseVoxelFFT2D(nn.Module):
#     def __init__(self, dim, d_state=16, num_blocks=4, scale=0.02, down_rate=2, sparsity_threshold=0.01):
#         super().__init__()
#         # model hyper-parameters
#         self.dim = dim
#         self.d_state = d_state
#         self.num_blocks = num_blocks
#         self.block_size = dim // num_blocks
#         assert dim % num_blocks == 0, "dim must be divisible by num_blocks"
#         self.down_rate = down_rate
#         self.sparsity_threshold = sparsity_threshold
#         self.scale = scale
#
#         # 2D convolutional backbone: two 3×3 layers + one 1×1 layer
#         self.conv2d = nn.Sequential(
#             nn.Conv2d(2*dim, dim, kernel_size=3, stride=down_rate, padding=1, bias=False),
#             nn.BatchNorm2d(dim),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.BatchNorm2d(dim),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=True),
#         )
#
#         self.fg_predictor = nn.Sequential(
#             nn.Conv2d(dim, 1, kernel_size=1, stride=1, padding=0),
#         )
#
#         # complex linear transform weights and biases
#         #   first index: 0=real part, 1=imag part
#         self.weight1 = nn.Parameter(torch.randn(2, num_blocks, self.block_size, self.block_size) * scale)
#         self.bias1 = nn.Parameter(torch.randn(2, num_blocks, self.block_size) * scale)
#         self.weight2 = nn.Parameter(torch.randn(2, num_blocks, self.block_size, self.block_size) * scale)
#         self.bias2 = nn.Parameter(torch.randn(2, num_blocks, self.block_size) * scale)
#
#         # final MLP head
#         self.out_layer = nn.Sequential(
#             nn.Linear(dim*2, d_state, bias=False),
#             nn.LayerNorm(d_state),
#             nn.LeakyReLU(inplace=True),
#         )
#
#     def multiply(self, input, weights):
#         # complex-linear multiply: input[..., b, d] × weights[b, d, k] → output[..., b, k]
#         return torch.einsum("...bd,bdk->...bk", input, weights)
#
#     def bev_feat_extract(self, feats, coords, batch, grid_size):
#         """Build BEV feature map by scatter-mean pooling."""
#         W, H, _ = grid_size.tolist()
#         B = int(batch.max()) + 1
#         # linear index for each (x,y) in each batch
#         idx = batch * (H * W) + coords[:,1] * W + coords[:,0]
#         pooled_mean = torch_scatter.scatter_mean(feats, idx, dim=0, dim_size=B*H*W)
#         pooled_max, _ = torch_scatter.scatter_max(feats, idx, dim=0, dim_size=B*H*W)
#         pooled = torch.cat((pooled_mean, pooled_max), dim=-1)
#         # reshape into [B, C, H, W]
#         bev = pooled.view(B, H, W, -1).permute(0, 3, 1, 2)
#         return bev
#
#     def forward(self, feat, grid_coord, batch, grid_size):
#         """
#         feat:       [M, D]       sparse token features
#         grid_coord: [M, 3]       integer (x, y, z)
#         batch:      [M]          batch indices
#         grid_size:  tensor([W,H,Z])
#         """
#         B = int(batch.max()) + 1
#
#         # 1) build BEV feature map and run through conv backbone
#         bev = self.bev_feat_extract(feat, grid_coord, batch, grid_size)  # [B, D, H, W]
#         feat2d = self.conv2d(bev)                                        # [B, D, H', W']
#
#         fg_score_2d = self.fg_predictor(feat2d)
#
#         _, _, Hf, Wf = feat2d.shape
#
#         # 2) reshape channels into blocks for FFT
#         feat2d = feat2d.permute(0, 2, 3, 1).view(B, Hf, Wf, self.num_blocks, self.block_size)
#         # grid.view(X2, Y2, Z, self.num_blocks, self.block_size)
#
#         # 3) per-batch FFT and complex transforms
#
#         freq = torch.fft.fft2(feat2d, dim=(1, 2), norm="ortho")
#
#         # layer 1 complex linear + ReLU
#         r1 = F.relu(
#             self.multiply(freq.real, self.weight1[0]) -
#             self.multiply(freq.imag, self.weight1[1]) + self.bias1[0]
#         )
#         i1 = F.relu(
#             self.multiply(freq.real, self.weight1[1]) +
#             self.multiply(freq.imag, self.weight1[0]) + self.bias1[1]
#         )
#         # Complex transform layer2
#         r2 = self.multiply(r1, self.weight2[0]) - self.multiply(i1, self.weight2[1]) + self.bias2[0]
#         i2 = self.multiply(r1, self.weight2[1]) + self.multiply(i1, self.weight2[0]) + self.bias2[1]
#
#         # reconstruct complex tensor, apply sparsity, then magnitude
#         z = torch.stack([r2, i2], dim=-1)
#         if self.sparsity_threshold > 0:
#             z = F.softshrink(z, lambd=self.sparsity_threshold)
#         z = torch.view_as_complex(z)
#         mag = torch.abs(z)
#         phase = torch.angle(z)
#         ff = torch.cat([mag, phase], dim=-1)
#
#         # flatten blocks back to channel dimension
#         feat_freq = ff.view(B, Hf, Wf, -1)
#
#
#
#         # 4) gather from 2D grid back to sparse tokens
#         xs = grid_coord[:,0] // self.down_rate
#         ys = grid_coord[:,1] // self.down_rate
#         xs = torch.clamp(xs, max=Wf-1)      #  closed interval [min, max]
#         ys = torch.clamp(ys, max=Hf-1)
#         feat_out = feat_freq[batch, ys, xs] # → [M, D]
#
#         # 5) final projection
#         out = self.out_layer(feat_out)                     # [M, d_state]
#         return out, fg_score_2d



class SparseVoxelFFT2D(nn.Module):
    def __init__(self, dim, d_state=16, down_rate=16, win_size=16, alpha=0.125, beta=0.25, eps=1e-6):
        super().__init__()
        # core params
        self.dim = dim
        self.d_state = d_state
        self.down_rate = down_rate
        # local FFT params
        self.k = win_size
        self.pad = self.k // 2
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        # conv backbone
        self.conv2d = nn.Sequential(
            nn.Conv2d(2*dim, dim, 3, stride=down_rate, padding=1, bias=False),
            nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 1, bias=True)
        )
        self.fg_predictor = nn.Conv2d(dim, 1, 1)
        self.out_layer = nn.Sequential(
            nn.Linear(dim*4, dim),
            nn.LayerNorm(dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(dim, d_state)
        )

    def bev_feat_extract(self, feats, coords, batch, grid_size):
        W, H, _ = grid_size.tolist()
        B = int(batch.max()) + 1
        idx = batch * (H * W) + coords[:,1] * W + coords[:,0]
        meanv = torch_scatter.scatter_mean(feats, idx, dim=0, dim_size=B*H*W)
        maxv, _ = torch_scatter.scatter_max(feats, idx, dim=0, dim_size=B*H*W)
        pooled = torch.cat((meanv, maxv), dim=-1)
        return pooled.view(B, H, W, -1).permute(0, 3, 1, 2)


    def forward(self, feat, grid_coord, batch, grid_size):
        # 1) build BEV and conv
        bev = self.bev_feat_extract(feat, grid_coord, batch, grid_size)
        feat2d = self.conv2d(bev)
        fg_score = self.fg_predictor(feat2d)
        B, D, Hf, Wf = feat2d.shape

        # 2) compute unique downsampled coords
        xs = (grid_coord[:,0] // self.down_rate).clamp(0, Wf-1)
        ys = (grid_coord[:,1] // self.down_rate).clamp(0, Hf-1)
        coords = torch.stack([batch, ys, xs], dim=1)
        unique_coords, inv_idx = torch.unique(coords, dim=0, return_inverse=True)
        ub, uys, uxs = unique_coords.t().long()

        # 3) pad and extraction via advanced indexing
        pad, k = self.pad, self.k
        padded = F.pad(feat2d, (pad, pad, pad, pad), mode='reflect')
        idx_ks = torch.arange(k, device=feat2d.device)
        ys_idx = uys[:, None] + idx_ks[None, :]
        xs_idx = uxs[:, None] + idx_ks[None, :]
        windows = padded[
                      ub[:, None, None],
                      :,
                      ys_idx[:, :, None],
                      xs_idx[:, None, :]
                  ]  # [N_u, k, k, D]

        windows = windows.permute(0, 3, 1, 2)

        # 4) FFT per batch to reduce memory
        Fp_list = []
        for b_id in torch.unique(ub):
            mask = (ub == b_id)
            windows_b = windows[mask]            # [n_b, D, k, k]
            Fp_b = torch.fft.fft2(windows_b, dim=(2,3), norm='ortho')  # [n_b, D, k, k]
            Fp_list.append(Fp_b)
        Fp = torch.cat(Fp_list, dim=0)          # [N_u, D, k, k]
        mag = Fp.abs()

        # 5) radial masks & energies
        freqs = torch.fft.fftfreq(k, d=1./k, device=mag.device)
        ky, kx = torch.meshgrid(freqs, freqs, indexing='ij')
        rad = (ky**2 + kx**2).sqrt()
        r1, r2 = self.alpha * k, self.beta * k
        dc  = (mag * (rad == 0)).sum(dim=(-1, -2))
        low = (mag * ((rad > 0) & (rad <= r1))).sum(dim=(-1, -2))
        hi  = (mag * (rad > r2)).sum(dim=(-1, -2))
        edge = hi / (low + self.eps)

        # 6) map back and final projection
        feats_u = torch.cat([dc, low, hi, edge], dim=1)        # [N_u, 4*D]
        freq_feat = feats_u[inv_idx]                           # [M, 4*D]
        out = self.out_layer(freq_feat)                        # [M, d_state]

        return out, fg_score




@torch.inference_mode()
def offset2bincount(offset):
    return torch.diff(
        offset, prepend=torch.tensor([0], device=offset.device, dtype=torch.long)
    )


@torch.inference_mode()
def offset2batch(offset):
    bincount = offset2bincount(offset)
    return torch.arange(
        len(bincount), device=offset.device, dtype=torch.long
    ).repeat_interleave(bincount)


@torch.inference_mode()
def batch2offset(batch):
    return torch.cumsum(batch.bincount(), dim=0).long()


class Point(Dict):
    """
    Point Structure of Pointcept

    A Point (point cloud) in Pointcept is a dictionary that contains various properties of
    a batched point cloud. The property with the following names have a specific definition
    as follows:

    - "coord": original coordinate of point cloud;
    - "grid_coord": grid coordinate for specific grid size (related to GridSampling);
    Point also support the following optional attributes:
    - "offset": if not exist, initialized as batch size is 1;
    - "batch": if not exist, initialized as batch size is 1;
    - "feat": feature of point cloud, default input of model;
    - "grid_size": Grid size of point cloud (related to GridSampling);
    (related to Serialization)
    - "serialized_depth": depth of serialization, 2 ** depth * grid_size describe the maximum of point cloud range;
    - "serialized_code": a list of serialization codes;
    - "serialized_order": a list of serialization order determined by code;
    - "serialized_inverse": a list of inverse mapping determined by code;
    (related to Sparsify: SpConv)
    - "sparse_shape": Sparse shape for Sparse Conv Tensor;
    - "sparse_conv_feat": SparseConvTensor init with information provide by Point;
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # If one of "offset" or "batch" do not exist, generate by the existing one
        if "batch" not in self.keys() and "offset" in self.keys():
            self["batch"] = offset2batch(self.offset)
        elif "offset" not in self.keys() and "batch" in self.keys():
            self["offset"] = batch2offset(self.batch)

    def serialization(self, order=["z"], depth=None, shuffle_orders=False):
        """
        Point Cloud Serialization

        relay on ["grid_coord" or "coord" + "grid_size", "batch", "feat"]
        """
        assert "batch" in self.keys()
        if "grid_coord" not in self.keys():
            # if you don't want to operate GridSampling in data augmentation,
            # please add the following augmentation into your pipline:
            # dict(type="Copy", keys_dict={"grid_size": 0.01}),
            # (adjust `grid_size` to what your want)
            assert {"grid_size", "coord"}.issubset(self.keys())
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0], self.grid_size, rounding_mode="trunc"
            ).int()

        if depth is None:
            # Adaptive measure the depth of serialization cube (length = 2 ^ depth)
            depth = int(self.grid_coord.max()).bit_length()
        self["serialized_depth"] = depth
        # Maximum bit length for serialization code is 63 (int64)
        assert depth * 3 + len(self.offset).bit_length() <= 63
        # Here we follow OCNN and set the depth limitation to 16 (48bit) for the point position.
        # Although depth is limited to less than 16, we can encode a 655.36^3 (2^16 * 0.01) meter^3
        # cube with a grid size of 0.01 meter. We consider it is enough for the current stage.
        # We can unlock the limitation by optimizing the z-order encoding function if necessary.
        assert depth <= 16

        # The serialization codes are arranged as following structures:
        # [Order1 ([n]),
        #  Order2 ([n]),
        #   ...
        #  OrderN ([n])] (k, n)
        code = [
            encode(self.grid_coord, self.batch, depth, order=order_) for order_ in order
        ]
        code = torch.stack(code)
        order = torch.argsort(code)
        inverse = torch.zeros_like(order).scatter_(
            dim=1,
            index=order,
            src=torch.arange(0, code.shape[1], device=order.device).repeat(
                code.shape[0], 1
            ),
        )

        if shuffle_orders:
            perm = torch.randperm(code.shape[0])
            code = code[perm]
            order = order[perm]
            inverse = inverse[perm]

        self["serialized_code"] = code
        self["serialized_order"] = order
        self["serialized_inverse"] = inverse

    def sparsify(self, pad=96):
        """
        Point Cloud Serialization

        Point cloud is sparse, here we use "sparsify" to specifically refer to
        preparing "spconv.SparseConvTensor" for SpConv.

        relay on ["grid_coord" or "coord" + "grid_size", "batch", "feat"]

        pad: padding sparse for sparse shape.
        """
        assert {"feat", "batch"}.issubset(self.keys())
        if "grid_coord" not in self.keys():
            # if you don't want to operate GridSampling in data augmentation,
            # please add the following augmentation into your pipline:
            # dict(type="Copy", keys_dict={"grid_size": 0.01}),
            # (adjust `grid_size` to what your want)
            assert {"grid_size", "coord"}.issubset(self.keys())
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0], self.grid_size, rounding_mode="trunc"
            ).int()
        if "sparse_shape" in self.keys():
            sparse_shape = self.sparse_shape
        else:
            sparse_shape = torch.add(
                torch.max(self.grid_coord, dim=0).values, pad
            ).tolist()
        sparse_conv_feat = spconv.SparseConvTensor(
            features=self.feat,
            indices=torch.cat(
                [self.batch.unsqueeze(-1).int(), self.grid_coord.int()], dim=1
            ).contiguous(),
            spatial_shape=sparse_shape,
            batch_size=self.batch[-1].tolist() + 1,
        )
        self["sparse_shape"] = sparse_shape
        self["sparse_conv_feat"] = sparse_conv_feat


class PointModule(nn.Module):
    r"""PointModule
    placeholder, all module subclass from this will take Point in PointSequential.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class PointSequential(PointModule):
    r"""A sequential container.
    Modules will be added to it in the order they are passed in the constructor.
    Alternatively, an ordered dict of modules can also be passed in.
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                self.add_module(key, module)
        else:
            for idx, module in enumerate(args):
                self.add_module(str(idx), module)
        for name, module in kwargs.items():
            if sys.version_info < (3, 6):
                raise ValueError("kwargs only supported in py36+")
            if name in self._modules:
                raise ValueError("name exists.")
            self.add_module(name, module)

    def __getitem__(self, idx):
        if not (-len(self) <= idx < len(self)):
            raise IndexError("index {} is out of range".format(idx))
        if idx < 0:
            idx += len(self)
        it = iter(self._modules.values())
        for i in range(idx):
            next(it)
        return next(it)

    def __len__(self):
        return len(self._modules)

    def add(self, module, name=None):
        if name is None:
            name = str(len(self._modules))
            if name in self._modules:
                raise KeyError("name exists")
        self.add_module(name, module)

    def forward(self, input):
        for k, module in self._modules.items():
            # Point module
            if isinstance(module, PointModule):
                input = module(input)
            # Spconv module
            elif spconv.modules.is_spconv_module(module):
                if isinstance(input, Point):
                    input.sparse_conv_feat = module(input.sparse_conv_feat)
                    input.feat = input.sparse_conv_feat.features
                else:
                    input = module(input)
            # PyTorch module
            else:
                if isinstance(input, Point):
                    input.feat = module(input.feat)
                    if "sparse_conv_feat" in input.keys():
                        input.sparse_conv_feat = input.sparse_conv_feat.replace_feature(
                            input.feat
                        )
                elif isinstance(input, spconv.SparseConvTensor):
                    if input.indices.shape[0] != 0:
                        input = input.replace_feature(module(input.features))
                else:
                    input = module(input)
        return input


class PDNorm(PointModule):
    def __init__(
        self,
        num_features,
        norm_layer,
        context_channels=256,
        conditions=("ScanNet", "S3DIS", "Structured3D"),
        decouple=True,
        adaptive=False,
    ):
        super().__init__()
        self.conditions = conditions
        self.decouple = decouple
        self.adaptive = adaptive
        if self.decouple:
            self.norm = nn.ModuleList([norm_layer(num_features) for _ in conditions])
        else:
            self.norm = norm_layer
        if self.adaptive:
            self.modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(context_channels, 2 * num_features, bias=True)
            )

    def forward(self, point):
        assert {"feat", "condition"}.issubset(point.keys())
        if isinstance(point.condition, str):
            condition = point.condition
        else:
            condition = point.condition[0]
        if self.decouple:
            assert condition in self.conditions
            norm = self.norm[self.conditions.index(condition)]
        else:
            norm = self.norm
        point.feat = norm(point.feat)
        if self.adaptive:
            assert "context" in point.keys()
            shift, scale = self.modulation(point.context).chunk(2, dim=1)
            point.feat = point.feat * (1.0 + scale) + shift
        return point


class RPE(torch.nn.Module):
    def __init__(self, patch_size, num_heads):
        super().__init__()
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.pos_bnd = int((4 * patch_size) ** (1 / 3) * 2)
        self.rpe_num = 2 * self.pos_bnd + 1
        self.rpe_table = torch.nn.Parameter(torch.zeros(3 * self.rpe_num, num_heads))
        torch.nn.init.trunc_normal_(self.rpe_table, std=0.02)

    def forward(self, coord):
        idx = (
            coord.clamp(-self.pos_bnd, self.pos_bnd)  # clamp into bnd
            + self.pos_bnd  # relative position to positive index
            + torch.arange(3, device=coord.device) * self.rpe_num  # x, y, z stride
        )
        out = self.rpe_table.index_select(0, idx.reshape(-1))
        out = out.view(idx.shape + (-1,)).sum(3)
        out = out.permute(0, 3, 1, 2)  # (N, K, K, H) -> (N, H, K, K)
        return out





class SemanticSequenceReorder(PointModule):
    def __init__(self, dim, semantic_dim=48):
        super().__init__()
        self.dim = dim
        self.semantic_dim = semantic_dim

        # 1) Point feature embedding
        self.in_layer = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.LeakyReLU(inplace=True),
        )


        dim_r = 256
        dim_r_sqrt = int(np.sqrt(dim_r))
        dim_r = dim_r_sqrt ** 2
        # 2) BEV-based scene prompt extraction
        self.scene_prompt_extract = nn.Sequential(
            nn.Conv2d(dim, 2 * dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(2 * dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * dim, dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((dim_r_sqrt, dim_r_sqrt)),
            nn.Flatten(start_dim=2),
        )  # [B, dim, H, W] -> [B, dim, dim_r]

        # 3) Shared prompt embeddings
        self.scene_shared_prompt = nn.Embedding(dim_r, 2 * dim)
        nn.init.uniform_(self.scene_shared_prompt.weight, -1 / dim, 1 / dim)

        self.object_prompt = nn.Embedding(semantic_dim, dim)
        nn.init.uniform_(self.scene_shared_prompt.weight, -1 / dim, 1 / dim)

        # 4) Fusion and foreground scoring
        self.semantic_layer_1 = nn.Linear(dim, dim)
        self.fq_predictor = nn.Sequential(
            nn.Linear(dim, 1),
            # nn.Sigmoid(),
        )

        # 5) Router for semantic group assignment
        self.route = nn.Sequential(
            nn.GELU(),  # activation
            nn.Linear(dim, semantic_dim),
            nn.LogSoftmax(dim=-1),  # log-prob over groups
        )

        # # 6) Output scaling
        # layer_scale = 1.0
        # self.out_scale = nn.Parameter(layer_scale * torch.ones(dim), requires_grad=True)

    def bev_feat_extract(self, feats, coords, batch, grid_size):
        """
        Compute BEV feature map by mean pooling over spatial grid.
        """
        W, H, _ = grid_size.tolist()
        B = int(batch.max()) + 1
        idx = batch * (H*W) + coords[:,1]*W + coords[:,0]
        mean_bev = torch_scatter.scatter_mean(feats, idx, dim=0, dim_size=B*H*W)
        bev = mean_bev.view(B, H, W, -1).permute(0,3,1,2)
        return bev    # [B, C_bev, H, W]

    def forward(self, point, order_index=0):
        # 0) Spatial serialization indices
        serialized_order = point.serialized_order[order_index]
        serialized_inverse = point.serialized_inverse[order_index]

        # 1) Gather serialized features and metadata
        feat = point.feat[serialized_order]              # [N, dim]
        coords = point.grid_coord[serialized_order]      # [N, 3]
        batch = point.batch                              # [N]
        grid_size = point.grid_size                      # [3]

        # 2) Embed per-point features
        shortcut = feat
        x = self.in_layer(feat)                         # [N, dim]

        # 3) Extract BEV prompts and select by batch
        bev = self.bev_feat_extract(feat, coords, batch, grid_size)
        scene_prompt = self.scene_prompt_extract(bev)   # [B,dim, dim_r]
        # scene_prompt = scene_prompt[batch]


        # 4) Compute dynamic prompt and fuse via batch matmul
        W = self.scene_shared_prompt.weight         # [dim_r,2*dim]
        dynamic_prompt = torch.matmul(scene_prompt, W)  # [B,dim,2*dim]
        # x = x + dynamic_prompt.mean(-1)[batch]

        # 5) Predict foreground likelihood and semantic group
        x1 = self.semantic_layer_1(x)                   # [N, dim]
        fg_score = self.fq_predictor(x1)                # [N, 1]
        pred_route = self.route(x1)                     # [N, semantic_dim]
        soft_select = F.gumbel_softmax(pred_route, hard=True, dim=-1)
        group_idx = torch.argmax(soft_select, dim=-1)          # [N]
        object_prompt = torch.matmul(soft_select, self.object_prompt.weight)   # [N, dim]

        # 6) Sort within each batch by group, preserving spatial order inside group
        N = x.size(0)
        B = int(batch.max()) + 1
        local_sort = torch.empty(N, dtype=torch.long, device=x.device)
        for b in range(B):
            mask = (batch == b)
            if not mask.any():
                continue
            idx_local = mask.nonzero(as_tuple=True)[0]  # [m]
            groups = group_idx[mask]                    # [m]
            # stable argsort to keep order inside same group
            sorted_local = torch.argsort(groups, dim=0, stable=True)
            local_sort[mask] = idx_local[sorted_local]

        # 7) Compute global sort indices and its inverse
        global_sort_idx = serialized_order[local_sort]
        global_sort_idx_reverse = global_sort_idx.argsort()

        # 8) Update features: scale + skip connection * foreground score
        # feat_updated = shortcut * torch.clamp(self.out_scale, min=-1.2, max=1.2) + (x1 + object_prompt) * torch.clamp(fg_score + 1e-3, min=-2, max=2)
        feat_updated = shortcut + (x1 + object_prompt) * torch.clamp(fg_score + 1e-3, min=-2, max=2)
        # feat_updated = (shortcut * self.out_scale + x1 + object_prompt) * torch.clamp(fg_score + 1e-3, min=-2, max=2)
        # restore original serialization order
        point.feat = feat_updated[serialized_inverse]

        result_dict = {
            # "semantic_vector": soft,
            "fg_score": fg_score,
            "grid_coord": coords,
            "batch": batch,
        }
        return global_sort_idx, global_sort_idx_reverse, result_dict




class ForegroundPredictor(PointModule):
    """
    Predicts foreground likelihoods using point and BEV features.

    Architecture:
      1) Per-point embedding
      2) BEV-based scene prompt extraction
      3) Dynamic prompt fusion via learned embedding
      4) Final foreground scoring
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # 1) Point feature embedding: dim → dim
        self.in_layer = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.LeakyReLU(inplace=True),
        )

        # 2) BEV-based scene prompt extraction
        #    Downsample twice then aggregate spatial features

        dim_r = 256
        dim_r_sqrt = int(np.sqrt(dim_r))
        dim_r = dim_r_sqrt ** 2
        self.scene_prompt_extract = nn.Sequential(
            nn.Conv2d(dim, 2 * dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(2 * dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * dim, dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((dim_r_sqrt, dim_r_sqrt)),
            nn.Flatten(start_dim=2),  # output [B,dim,dim_r]
        )

        # 2b) Optional 2D foreground map predictor on raw features
        self.fg_predictor_2d = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, 1, kernel_size=1),  # no padding for 1x1 conv
        )

        # 3) Shared prompt embedding: maps scene prompt to dynamic weights
        self.scene_shared_prompt = nn.Embedding(dim_r, 2 * dim)
        nn.init.uniform_(self.scene_shared_prompt.weight, -1 / dim, 1 / dim)

        layer_scale = 1
        self.scale = nn.Parameter(layer_scale * torch.ones(dim))

        # 4) Fusion and final scoring
        self.semantic_layer = nn.Linear(dim, dim)
        self.fg_predictor = nn.Sequential(
            nn.Linear(dim, 1),
        )

    def bev_feat_extract(self, feats, coords, batch, grid_size):
        """
        Mean-pool point features into BEV grid of shape [B, C, H, W].
        coords: [N,3] as (x,y,z), using only x,y
        """
        W, H, _ = grid_size.tolist()
        B = int(batch.max()) + 1
        # linear index per BEV cell
        idx = batch * (H * W) + coords[:, 1] * W + coords[:, 0]
        mean_bev = torch_scatter.scatter_mean(feats, idx, dim=0, dim_size=B * H * W)
        bev = mean_bev.view(B, H, W, -1).permute(0, 3, 1, 2)
        return bev  # [B, C, H, W]

    def forward(self, feat, coords, batch, grid_size):
        # point.feat: [N, dim]
        # point.grid_coord: [N,3]
        # point.batch: [N]
        # point.grid_size: [3]
        # feat = point.feat
        # coords = point.grid_coord
        # batch = point.batch
        # grid_size = point.grid_size

        # 1) Per-point embedding
        shortcut = feat
        x = self.in_layer(feat)  # [N, dim]

        # 2) BEV prompt extraction and 2D score map
        bev = self.bev_feat_extract(feat, coords, batch, grid_size)
        fg_score_2d = self.fg_predictor_2d(bev)  # [B,1,H/2,W/2]

        # 3) Scene prompt: [B,4*dim,2*dim]
        scene_prompt = self.scene_prompt_extract(bev)    #  [N,dim,dim_r]
        # scene_prompt = scene_prompt[batch]

        # 4) Dynamic prompt fusion
        W = self.scene_shared_prompt.weight  # [dim_r 2*dim]
        dynamic_prompt = torch.matmul(scene_prompt, W)  # [B, dim,2*dim]
        # x = x + dynamic_prompt.mean(-1)[batch]       # [N,dim]
        # x = x + dynamic_prompt.mean(-1)[batch]       # [N,dim]

        # 5) Final semantic fusion and foreground scoring
        x1 = self.semantic_layer(x)  # [N, dim]
        fg_score = self.fg_predictor(x1 + shortcut * self.scale)  # [N,1]

        result_dict = {
            'fg_score': fg_score,
            'grid_coord': coords,
            'batch': batch,
            'fg_score_2d': fg_score_2d,
        }

        return fg_score.sigmoid().view(-1), result_dict










class SerializedAttention(PointModule):
    def __init__(
        self,
        channels,
        num_heads,
        patch_size,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.01,
        order_index=0,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=True,
        upcast_softmax=True,
        block_idx="",
        ssm_cfg=None,
    ):
        super().__init__()
        self.channels = channels
        self.order_index = order_index
        self.patch_size_list = [patch_size] if isinstance(patch_size, int) else patch_size
        self.block_idx = block_idx

        self.semantic_reorder = SemanticSequenceReorder(channels)



        # mixer_ssm_cfg = {
        #     "layer": "Mamba2",
        #     "headdim": 4,
        #     "expand": 2,
        # }



        d_state = 8
        mixer_ssm_cfg = {
            "layer": "Mamba1",
            "expand": 2,
            "d_state": d_state,
        }


        # 为每个尺度分配一个 Mixer
        self.mixers = nn.ModuleList([
            MixerModel(
                d_model=channels,
                n_layer=2,
                ssm_cfg=mixer_ssm_cfg,
                drop_path=proj_drop,
                dtype=torch.float32,
                device='cuda',
            ) for _ in self.patch_size_list
        ])

        # self.freq_net = SparseVoxelFFT2D(dim=channels, d_state=d_state)
        # self.freq_net = SparseVoxelFFT3D(dim=channels, d_state=d_state)
        # self.freq_net = DecomposedSparseVoxelFFT(in_dim=channels, out_dim=16)

        # 融合不同尺度输出
        self.proj = nn.Linear(channels * len(self.patch_size_list), channels)
        self.proj_drop = nn.Dropout(proj_drop)

    @torch.no_grad()
    def get_padding_and_inverse(self, point, patch_size):
        pad_key = f"pad_{patch_size}"
        unpad_key = f"unpad_{patch_size}"
        cu_seqlens_key = f"cu_seqlens_{patch_size}"
        if (
                pad_key not in point.keys()
                or unpad_key not in point.keys()
                or cu_seqlens_key not in point.keys()
        ):
            offset = point.offset
            bincount = offset2bincount(offset)
            bincount_pad = (
                    torch.div(
                        bincount + patch_size - 1,
                        patch_size,
                        rounding_mode="trunc",
                    )
                    * patch_size
            )
            mask_pad = bincount > patch_size
            bincount_pad = ~mask_pad * bincount + mask_pad * bincount_pad
            _offset = nn.functional.pad(offset, (1, 0))
            _offset_pad = nn.functional.pad(torch.cumsum(bincount_pad, dim=0), (1, 0))
            pad = torch.arange(_offset_pad[-1], device=offset.device)
            unpad = torch.arange(_offset[-1], device=offset.device)
            cu_seqlens = []
            for i in range(len(offset)):
                unpad[_offset[i]:_offset[i + 1]] += _offset_pad[i] - _offset[i]
                if bincount[i] != bincount_pad[i]:
                    pad[
                    _offset_pad[i + 1] - patch_size + (bincount[i] % patch_size):_offset_pad[i + 1]
                    ] = pad[
                        _offset_pad[i + 1] - 2 * patch_size + (bincount[i] % patch_size):_offset_pad[i + 1] - patch_size
                        ]
                pad[_offset_pad[i]:_offset_pad[i + 1]] -= _offset_pad[i] - _offset[i]
                cu_seqlens.append(
                    torch.arange(
                        _offset_pad[i],
                        _offset_pad[i + 1],
                        step=patch_size,
                        dtype=torch.int32,
                        device=offset.device,
                    )
                )
            point[pad_key] = pad
            point[unpad_key] = unpad
            point[cu_seqlens_key] = nn.functional.pad(
                torch.cat(cu_seqlens), (0, 1), value=_offset_pad[-1]
            )
        return point[pad_key], point[unpad_key], point[cu_seqlens_key]

    def forward(self, point):
        outputs = []
        C = self.channels

        semantic_sort_indices, semantic_sort_indices_reverse, semantic_result = self.semantic_reorder(point, self.order_index)
        point["semantic_outputs"][f"{self.block_idx}"] = semantic_result


        # frequency features  --all
        # freq_feats, fg_score_2d = self.freq_net(point.feat, point.grid_coord, point.batch, point.grid_size)
        #
        # point["semantic_outputs"][f"{self.block_idx}"]["fg_score_2d"] = fg_score_2d

        for i, patch_size in enumerate(self.patch_size_list):
            K = min(offset2bincount(point.offset).min().tolist(), patch_size)

            pad, unpad, cu_seqlens = self.get_padding_and_inverse(point, K)

            # order = point.serialized_order[self.order_index][pad]
            # inverse = unpad[point.serialized_inverse[self.order_index]]

            order = semantic_sort_indices[pad]
            inverse = unpad[semantic_sort_indices_reverse]


            # padding and reshape feat and batch for serialized point patch
            # qkv = self.qkv(point.feat)[order]

            feat = point.feat[order]
            feat = feat.view(-1, K, C)  # [N', K, C]

            # freq_feat = freq_feats[order]
            # freq_feat = freq_feat.view(feat.shape[0], feat.shape[1], -1)  # [N', K, d_state]

            # feat = self.mixers[i](feat, freq_feat)  # 经过对应尺度的 Mixer
            feat = self.mixers[i](feat)  # 经过对应尺度的 Mixer

            feat = feat.view(-1, C)
            feat = feat[inverse]

            outputs.append(feat)

        # ffn
        # 多尺度融合
        feat = torch.cat(outputs, dim=-1)  # [N, C * num_scales]
        feat = self.proj(feat)
        feat = self.proj_drop(feat)

        point.feat = feat
        return point



class MLP(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(PointModule):
    def __init__(
        self,
        channels,
        num_heads,
        patch_size=48,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm=True,
        order_index=0,
        cpe_indice_key=None,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=True,
        upcast_softmax=True,
        block_idx="",
        ssm_cfg=None
    ):
        super().__init__()
        self.channels = channels
        self.pre_norm = pre_norm

        self.cpe = PointSequential(
            spconv.SubMConv3d(
                channels,
                channels,
                kernel_size=3,
                bias=True,
                indice_key=cpe_indice_key,
            ),
            nn.Linear(channels, channels),
            norm_layer(channels),
        )

        self.norm1 = PointSequential(norm_layer(channels))
        self.attn = SerializedAttention(
            channels=channels,
            patch_size=patch_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            order_index=order_index,
            enable_rpe=enable_rpe,
            enable_flash=enable_flash,
            upcast_attention=upcast_attention,
            upcast_softmax=upcast_softmax,
            block_idx=block_idx,
            ssm_cfg=ssm_cfg,
        )
        self.norm2 = PointSequential(norm_layer(channels))
        self.mlp = PointSequential(
            MLP(
                in_channels=channels,
                hidden_channels=int(channels * mlp_ratio),
                out_channels=channels,
                act_layer=act_layer,
                drop=proj_drop,
            )
        )
        self.drop_path = PointSequential(
            DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        )

    def forward(self, point: Point):
        shortcut = point.feat
        point = self.cpe(point)
        point.feat = shortcut + point.feat
        shortcut = point.feat
        if self.pre_norm:
            point = self.norm1(point)
        point = self.drop_path(self.attn(point))
        point.feat = shortcut + point.feat
        if not self.pre_norm:
            point = self.norm1(point)

        shortcut = point.feat
        if self.pre_norm:
            point = self.norm2(point)
        point = self.drop_path(self.mlp(point))
        point.feat = shortcut + point.feat
        if not self.pre_norm:
            point = self.norm2(point)
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


class SerializedPooling(PointModule):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride=2,
        norm_layer=None,
        act_layer=None,
        reduce="max",
        shuffle_orders=True,
        traceable=True,  # record parent and cluster
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        assert stride == 2 ** (math.ceil(stride) - 1).bit_length()  # 2, 4, 8
        # TODO: add support to grid pool (any stride)
        self.stride = stride
        assert reduce in ["sum", "mean", "min", "max"]
        self.reduce = reduce
        self.shuffle_orders = shuffle_orders
        self.traceable = traceable

        self.proj = nn.Linear(in_channels, out_channels)
        if norm_layer is not None:
            self.norm = PointSequential(norm_layer(out_channels))
        if act_layer is not None:
            self.act = PointSequential(act_layer())

    def forward(self, point: Point):
        pooling_depth = (math.ceil(self.stride) - 1).bit_length()
        if pooling_depth > point.serialized_depth:
            pooling_depth = 0
        assert {
            "serialized_code",
            "serialized_order",
            "serialized_inverse",
            "serialized_depth",
        }.issubset(
            point.keys()
        ), "Run point.serialization() point cloud before SerializedPooling"

        code = point.serialized_code >> pooling_depth * 3
        code_, cluster, counts = torch.unique(
            code[0],
            sorted=True,
            return_inverse=True,
            return_counts=True,
        )
        # indices of point sorted by cluster, for torch_scatter.segment_csr
        _, indices = torch.sort(cluster)
        # index pointer for sorted point, for torch_scatter.segment_csr
        idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        # head_indices of each cluster, for reduce attr e.g. code, batch
        head_indices = indices[idx_ptr[:-1]]
        # generate down code, order, inverse
        code = code[:, head_indices]
        order = torch.argsort(code)
        inverse = torch.zeros_like(order).scatter_(
            dim=1,
            index=order,
            src=torch.arange(0, code.shape[1], device=order.device).repeat(
                code.shape[0], 1
            ),
        )

        if self.shuffle_orders:
            perm = torch.randperm(code.shape[0])
            code = code[perm]
            order = order[perm]
            inverse = inverse[perm]

        # collect information
        point_dict = Dict(
            feat=torch_scatter.segment_csr(
                self.proj(point.feat)[indices], idx_ptr, reduce=self.reduce
            ),
            coord=torch_scatter.segment_csr(
                point.coord[indices], idx_ptr, reduce="mean"
            ),
            grid_coord=point.grid_coord[head_indices] >> pooling_depth,
            serialized_code=code,
            serialized_order=order,
            serialized_inverse=inverse,
            serialized_depth=point.serialized_depth - pooling_depth,
            batch=point.batch[head_indices],
            grid_size=point.grid_size,
            lidar_range=point.lidar_range,
            scale_factor=point.scale_factor,
        )

        if "condition" in point.keys():
            point_dict["condition"] = point.condition
        if "context" in point.keys():
            point_dict["context"] = point.context

        if self.traceable:
            point_dict["pooling_inverse"] = cluster
            point_dict["pooling_parent"] = point
        point = Point(point_dict)
        if self.norm is not None:
            point = self.norm(point)
        if self.act is not None:
            point = self.act(point)
        point.sparsify()
        return point


class SerializedUnpooling(PointModule):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        norm_layer=None,
        act_layer=None,
        traceable=False,  # record parent and cluster
    ):
        super().__init__()
        self.proj = PointSequential(nn.Linear(in_channels, out_channels))
        self.proj_skip = PointSequential(nn.Linear(skip_channels, out_channels))

        if norm_layer is not None:
            self.proj.add(norm_layer(out_channels))
            self.proj_skip.add(norm_layer(out_channels))

        if act_layer is not None:
            self.proj.add(act_layer())
            self.proj_skip.add(act_layer())

        self.traceable = traceable

    def forward(self, point):
        assert "pooling_parent" in point.keys()
        assert "pooling_inverse" in point.keys()
        parent = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse")
        point = self.proj(point)
        parent = self.proj_skip(parent)
        parent.feat = parent.feat + point.feat[inverse]

        if self.traceable:
            parent["unpooling_parent"] = point
        return parent


class Embedding(PointModule):
    def __init__(
        self,
        in_channels,
        embed_channels,
        norm_layer=None,
        act_layer=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_channels = embed_channels

        # TODO: check remove spconv
        self.stem = PointSequential(
            conv=spconv.SubMConv3d(
                in_channels,
                embed_channels,
                kernel_size=5,
                padding=1,
                bias=False,
                indice_key="stem",
            )
        )
        if norm_layer is not None:
            self.stem.add(norm_layer(embed_channels), name="norm")
        if act_layer is not None:
            self.stem.add(act_layer(), name="act")

    def forward(self, point: Point):
        point = self.stem(point)
        return point


class PointMambaV3(PointModule):
    def __init__(
        self,
        in_channels=6,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        pre_norm=True,
        shuffle_orders=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        cls_mode=False,
        pdnorm_bn=False,
        pdnorm_ln=False,
        pdnorm_decouple=True,
        pdnorm_adaptive=False,
        pdnorm_affine=True,
        pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
    ):
        super().__init__()
        self.num_stages = len(enc_depths)
        self.order = [order] if isinstance(order, str) else order
        self.cls_mode = cls_mode
        self.shuffle_orders = shuffle_orders

        assert self.num_stages == len(stride) + 1
        assert self.num_stages == len(enc_depths)
        assert self.num_stages == len(enc_channels)
        assert self.num_stages == len(enc_num_head)
        assert self.num_stages == len(enc_patch_size)
        assert self.cls_mode or self.num_stages == len(dec_depths) + 1
        assert self.cls_mode or self.num_stages == len(dec_channels) + 1
        assert self.cls_mode or self.num_stages == len(dec_num_head) + 1
        assert self.cls_mode or self.num_stages == len(dec_patch_size) + 1

        # norm layers
        if pdnorm_bn:
            bn_layer = partial(
                PDNorm,
                norm_layer=partial(
                    nn.BatchNorm1d, eps=1e-3, momentum=0.01, affine=pdnorm_affine
                ),
                conditions=pdnorm_conditions,
                decouple=pdnorm_decouple,
                adaptive=pdnorm_adaptive,
            )
        else:
            bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        if pdnorm_ln:
            ln_layer = partial(
                PDNorm,
                norm_layer=partial(nn.LayerNorm, elementwise_affine=pdnorm_affine),
                conditions=pdnorm_conditions,
                decouple=pdnorm_decouple,
                adaptive=pdnorm_adaptive,
            )
        else:
            ln_layer = nn.LayerNorm
        # activation layers
        act_layer = nn.GELU

        self.embedding = Embedding(
            in_channels=in_channels,
            embed_channels=enc_channels[0],
            norm_layer=bn_layer,
            act_layer=act_layer,
        )

        # encoder
        enc_drop_path = [
            x.item() for x in torch.linspace(0, drop_path, sum(enc_depths))
        ]
        self.enc = PointSequential()
        for s in range(self.num_stages):
            enc_drop_path_ = enc_drop_path[
                sum(enc_depths[:s]) : sum(enc_depths[: s + 1])
            ]
            enc = PointSequential()
            if s > 0:
                enc.add(
                    SerializedPooling(
                        in_channels=enc_channels[s - 1],
                        out_channels=enc_channels[s],
                        stride=stride[s - 1],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                    ),
                    name="down",
                )
            for i in range(enc_depths[s]):
                enc.add(
                    Block(
                        channels=enc_channels[s],
                        num_heads=enc_num_head[s],
                        patch_size=enc_patch_size[s],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=enc_drop_path_[i],
                        norm_layer=ln_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=i % len(self.order),
                        cpe_indice_key=f"stage{s}",
                        enable_rpe=enable_rpe,
                        enable_flash=enable_flash,
                        upcast_attention=upcast_attention,
                        upcast_softmax=upcast_softmax,
                    ),
                    name=f"block{i}",
                )
            if len(enc) != 0:
                self.enc.add(module=enc, name=f"enc{s}")

        # decoder
        if not self.cls_mode:
            dec_drop_path = [
                x.item() for x in torch.linspace(0, drop_path, sum(dec_depths))
            ]
            self.dec = PointSequential()
            dec_channels = list(dec_channels) + [enc_channels[-1]]
            for s in reversed(range(self.num_stages - 1)):
                dec_drop_path_ = dec_drop_path[
                    sum(dec_depths[:s]) : sum(dec_depths[: s + 1])
                ]
                dec_drop_path_.reverse()
                dec = PointSequential()
                dec.add(
                    SerializedUnpooling(
                        in_channels=dec_channels[s + 1],
                        skip_channels=enc_channels[s],
                        out_channels=dec_channels[s],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                    ),
                    name="up",
                )
                for i in range(dec_depths[s]):
                    dec.add(
                        Block(
                            channels=dec_channels[s],
                            num_heads=dec_num_head[s],
                            patch_size=dec_patch_size[s],
                            mlp_ratio=mlp_ratio,
                            qkv_bias=qkv_bias,
                            qk_scale=qk_scale,
                            attn_drop=attn_drop,
                            proj_drop=proj_drop,
                            drop_path=dec_drop_path_[i],
                            norm_layer=ln_layer,
                            act_layer=act_layer,
                            pre_norm=pre_norm,
                            order_index=i % len(self.order),
                            cpe_indice_key=f"stage{s}",
                            enable_rpe=enable_rpe,
                            enable_flash=enable_flash,
                            upcast_attention=upcast_attention,
                            upcast_softmax=upcast_softmax,
                        ),
                        name=f"block{i}",
                    )
                self.dec.add(module=dec, name=f"dec{s}")

    def forward(self, data_dict):
        """
        A data_dict is a dictionary containing properties of a batched point cloud.
        It should contain the following properties for PTv3:
        1. "feat": feature of point cloud
        2. "grid_coord": discrete coordinate after grid sampling (voxelization) or "coord" + "grid_size"
        3. "offset" or "batch": https://github.com/Pointcept/Pointcept?tab=readme-ov-file#offset
        """
        point = Point(data_dict)
        point.serialization(order=self.order, shuffle_orders=self.shuffle_orders)
        point.sparsify()

        point = self.embedding(point)
        point = self.enc(point)
        if not self.cls_mode:
            point = self.dec(point)
        return point



def point_to_bev_mean(point: Point):
    # Extract information
    batch_indices = point['batch'].long()  # Ensure correct data type
    coords = point['coord']
    # coords = point['grid_coord'].long()
    feats = point['feat']

    # Determine dimensions
    batch_size = int(batch_indices.max().item()) + 1
    scale_factor = point['scale_factor']

    W, H, Z = point['grid_size'].tolist()

    # Valid coordinate mask
    valid_mask = (
            (coords[:, 0] >= 0) & (coords[:, 0] < W) &
            (coords[:, 1] >= 0) & (coords[:, 1] < H) &
            (coords[:, 2] >= 0) & (coords[:, 2] < Z) &
            (batch_indices >= 0) & (batch_indices < batch_size)
    )

    # Apply mask
    coords = coords[valid_mask]
    feats = feats[valid_mask]
    batch_indices = batch_indices[valid_mask]

    coords = torch.floor(coords / scale_factor).long()

    # Compute indices
    x_indices = coords[:, 0]
    y_indices = coords[:, 1]
    batch_offset = batch_indices * H * W
    linear_indices = batch_offset + y_indices * W + x_indices

    total_elements = batch_size * H * W

    # Check indices
    assert linear_indices.min() >= 0 and linear_indices.max() < total_elements, (
        f"Indices out of bounds: min {linear_indices.min()}, max {linear_indices.max()}, "
        f"allowed range [0, {total_elements - 1}]"
    )

    # Aggregate features
    bev_feature_map_mean = torch_scatter.scatter_mean(feats, linear_indices, dim=0, dim_size=total_elements)    # N*b, c
    bev_feature_map_max, _ = torch_scatter.scatter_max(feats, linear_indices, dim=0, dim_size=total_elements)
    bev_feature_map = torch.cat((bev_feature_map_mean, bev_feature_map_max), dim=-1)
    # Reshape
    bev_feature_map = bev_feature_map.view(batch_size, H, W, -1)
    bev_feature_map = bev_feature_map.permute(0, 3, 1, 2)

    return bev_feature_map



def _init_weights(model: nn.Module):
    """
    Initialize all sub-modules of `model` in place.
    Usage: _init_weights(your_model)
    """
    def _initializer(m):
        # Linear layers: truncated normal + zero bias
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        # LayerNorm: weight=1, bias=0
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

        # Conv2d: Kaiming normal + zero bias
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # apply the initializer to every sub-module
    model.apply(_initializer)



class PointMambaEncoderBackbone(nn.Module):
    def __init__(self, enc_dim, enc_patch_size, block_num, suffix=""):
        super(PointMambaEncoderBackbone, self).__init__()


        order = ("z",)
        # order=("z", "z-trans", "hilbert", "hilbert-trans")
        enc_depths = [1] * block_num
        enc_channels = [enc_dim] * block_num
        enc_num_head = [4] * block_num
        enc_num_head[0] = 2
        enc_patch_size = [enc_patch_size] * block_num
        mlp_ratio = 4
        drop_path = 0.02
        pre_norm = True
        shuffle_orders = True


        self.num_stages = len(enc_depths)
        self.order = [order] if isinstance(order, str) else order
        self.shuffle_orders = shuffle_orders

        assert self.num_stages == len(enc_depths)
        assert self.num_stages == len(enc_channels)
        assert self.num_stages == len(enc_num_head)
        assert self.num_stages == len(enc_patch_size)

        # norm layers
        bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        ln_layer = nn.LayerNorm
        # activation layers
        act_layer = nn.GELU

        self.embedding = Embedding(
            in_channels=enc_dim,
            embed_channels=enc_channels[0],
            norm_layer=bn_layer,
            act_layer=act_layer,
        )

        # encoder
        enc_drop_path = [
            x.item() for x in torch.linspace(0, drop_path, sum(enc_depths))
        ]
        self.enc = PointSequential()
        for s in range(self.num_stages):
            enc_drop_path_ = enc_drop_path[
                             sum(enc_depths[:s]): sum(enc_depths[: s + 1])
                             ]
            enc = PointSequential()
            for i in range(enc_depths[s]):
                enc.add(
                    Block(
                        channels=enc_channels[s],
                        num_heads=enc_num_head[s],
                        patch_size=enc_patch_size[s],
                        mlp_ratio=mlp_ratio,
                        drop_path=enc_drop_path_[i],
                        norm_layer=ln_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=i % len(self.order),
                        cpe_indice_key=f"stage{s}",
                        block_idx=f"enc_{s}_{i}{suffix}",
                    ),
                    name=f"block{i}",
                )
            if len(enc) != 0:
                self.enc.add(module=enc, name=f"enc{s}")

    def forward(self, data_dict):
        data_dict["semantic_outputs"] = {}
        point = Point(data_dict)
        point.serialization(order=self.order, shuffle_orders=self.shuffle_orders)
        point.sparsify()
        point = self.embedding(point)
        point = self.enc(point)
        return point


from opencood.models.sub_modules.coarse_point_encoder import CoarsePointEncoder

class PointMambaEncoder(nn.Module):
    def __init__(self, args):
        super(PointMambaEncoder, self).__init__()

        in_channel = args['in_channel']
        out_channel = args['out_channel']
        enc_dim = out_channel

        enc_patch_size = args['enc_patch_size']
        block_num = args["block_num"]

        self.coarse_point_encoder = CoarsePointEncoder(in_feat_dim=in_channel, out_feat_dim=enc_dim)

        self.enc_blocks = PointMambaEncoderBackbone(enc_dim, enc_patch_size, block_num)


        self.fg_predictor = ForegroundPredictor(dim=out_channel)
        self.fg_threshold_ego = args.get("fg_threshold_ego", 0.01)
        self.fg_threshold_neb = args.get("fg_threshold_neb", 0.05)
        self.only_fg = args.get("only_fg", False)
        self.fg_topk_ego = args.get("fg_topk_ego", 1000)
        self.fg_topk_neb = args.get("fg_topk_neb", 500)




    def forward(self, data_dict):
        record_len = data_dict["record_len"]
        point_dict = self.coarse_point_encoder(data_dict)

        point = self.enc_blocks(point_dict)

        outputs = point["semantic_outputs"]

        point, comm_vol, fg_result_dict = self.sharing(point, record_len)
        outputs["sharing"] = fg_result_dict


        args = {
            "grid_size": point["grid_size"],
            "lidar_range": point["lidar_range"],
        }
        semantic_outputs = {
            "outputs": outputs,
            "args" :args,
        }


        # point_out = {
        #     "feat": point["feat"],
        #     "coord": point["coord"],
        #     "grid_coord": point["grid_coord"],
        #     "batch": point["batch"],
        #     "grid_size": point["grid_size"],
        #     "lidar_range": point["lidar_range"],
        #     "voxel_size": point["voxel_size"],
        #     "scale_factor": point["scale_factor"],
        # }

        return point, semantic_outputs, comm_vol


    def sharing(self, point_all, record_len,):
        # B = len(record_len)
        coord = point_all['coord']  # N*3
        grid_coord = point_all['grid_coord']  # N*3
        batch_idx = point_all['batch']  # N   [0, 0, ..., 1, .., 2]
        grid_size = point_all['grid_size']  # [704, 200, 10]
        # lidar_range = point_all['lidar_range']
        # voxel_size = point_all["voxel_size"]
        feat = point_all["feat"]

        assert batch_idx.max() == record_len.sum() - 1

        ego_mask = torch.zeros_like(batch_idx).bool()
        ego_idx = []
        start = 0
        for l in record_len:
            ego_idx.append(start.item() if isinstance(start, torch.Tensor) else start)
            ego_mask[batch_idx == start] = True
            start += l


        fg_score, fg_result_dict = self.fg_predictor(feat, grid_coord, batch_idx, grid_size)

        if self.only_fg:
            # fg_mask = fg_score > self.fg_threshold
            # # fg_mask =  ego_mask or (fg_score > self.fg_threshold)   ## ego车的所有token无论是不是foreground都保留并送入后续网络

            fg_mask = torch.zeros_like(fg_score).bool()

            # ego_num = len(ego_idx)
            # neb_num = record_len.sum() - ego_num

            if self.training:
                fg_topk_ego = np.random.randint(500, 4000)
                fg_topk_neb = np.random.randint(100, 1000)
            else:
                fg_topk_ego = self.fg_topk_ego
                fg_topk_neb = self.fg_topk_neb

            print(f"{fg_topk_ego=}, {fg_topk_neb=}")

            # iterate over each unique batch
            for b in torch.unique(batch_idx):
                # get all token indices for this batch
                idx = (batch_idx == b).nonzero(as_tuple=False).squeeze(1)
                if idx.numel() == 0:
                    continue

                # choose k based on whether b is in ego_idx
                k = fg_topk_ego if int(b.item()) in ego_idx else fg_topk_neb

                # get scores and select top-k within this batch
                scores_b = fg_score[idx]
                topk = min(k, idx.numel())
                topk_indices = torch.topk(scores_b, topk, largest=True).indices
                selected = idx[topk_indices]

                # mark them as foreground
                fg_mask[selected] = True


            # fg_mask = torch.where(
            #     ego_mask,
            #     fg_score > self.fg_threshold_ego,  # ego_mask=True 时用 threshold1
            #     fg_score > self.fg_threshold_neb  # ego_mask=False 时用 threshold2
            # )

            coord = coord[fg_mask]
            grid_coord = grid_coord[fg_mask]
            batch_idx = batch_idx[fg_mask]
            feat = feat[fg_mask]
            ego_mask = ego_mask[fg_mask]


        comm_vol = (ego_mask == False).sum() * (feat.shape[-1] + grid_coord.shape[-1]) / (record_len.sum() - record_len.shape[0])  ### ego车不传输   neb车传输feat和coord
        comm_vol = comm_vol.item()


        point_dict = {
            "feat": feat,
            "coord": coord,
            "grid_coord": grid_coord,
            "batch": batch_idx,
            "grid_size": point_all["grid_size"],
            "lidar_range": point_all["lidar_range"],
            "voxel_size": point_all["voxel_size"],
            "scale_factor": point_all["scale_factor"],
            "ego_mask": ego_mask,
            "ego_idx": ego_idx,
        }

        return point_dict, comm_vol, fg_result_dict



class PointMambaFusion(nn.Module):
    def __init__(self, args):
        super(PointMambaFusion, self).__init__()

        in_channel = args['in_channel']
        out_channel = args['out_channel']
        enc_dim = out_channel

        enc_patch_size = args['enc_patch_size']
        block_num = args["block_num"]

        self.ego_embedding_0 = nn.Parameter(torch.ones(in_channel)*0.0001)
        self.neb_embedding_0 = nn.Parameter(torch.ones(in_channel)*0.0002)

        self.enc_blocks = PointMambaEncoderBackbone(enc_dim, enc_patch_size, block_num)





    def bev_feat_extract(self, feats, coords, batch, grid_size):
        """Build BEV feature map by scatter-mean pooling."""
        # feats = point_all["feat"]
        # # coords = point_all['coord']  # N*3
        # coords = point_all['grid_coord']  # N*3
        # batch = point_all['batch']  # N   [0, 0, ..., 1, .., 2]
        # grid_size = point_all['grid_size']  # [704, 200, 10]

        W, H, _ = grid_size.tolist()
        B = int(batch.max()) + 1
        # linear index for each (x,y) in each batch
        idx = batch * (H * W) + coords[:,1] * W + coords[:,0]
        pooled_mean = torch_scatter.scatter_mean(feats, idx, dim=0, dim_size=B*H*W)
        pooled_max, _ = torch_scatter.scatter_max(feats, idx, dim=0, dim_size=B*H*W)
        pooled = torch.cat((pooled_mean, pooled_max), dim=-1)
        # reshape into [B, C, H, W]
        bev = pooled.view(B, H, W, -1).permute(0, 3, 1, 2)
        return bev

    def forward(self, point_all, record_len, pairwise_t_matrix):
        point_dict= self.point_fusion(point_all, record_len, pairwise_t_matrix)
        point = self.enc_blocks(point_dict)

        # feature_2d = self.bev_feat_extract(point)


        outputs = point["semantic_outputs"]

        args = {
            "grid_size": point["grid_size"],
            "lidar_range": point["lidar_range"],
        }
        semantic_outputs = {
            "outputs": outputs,
            "args" :args,
        }

        return point, semantic_outputs



    def point_fusion(self, point_all, record_len, pairwise_t_matrix):
        B = len(record_len)
        grid_coord = point_all['grid_coord']  # N*3
        batch_idx = point_all['batch']      # N   [0, 0, ..., 1, .., 2]
        grid_size = point_all['grid_size']  # [704, 200, 10]
        lidar_range = point_all['lidar_range']
        voxel_size = point_all["voxel_size"]
        feat = point_all["feat"]
        ego_mask = point_all["ego_mask"]
        ego_idx = point_all["ego_idx"]

        assert batch_idx.max() == record_len.sum() - 1



        # batch 划分
        unique_batches = batch_idx.unique()
        grid_coord_batches = [grid_coord[batch_idx == b] for b in unique_batches]

        # 将多个 car 按照 record_len 分组（一个 ego + 多个 neighbor）
        batch_node_grid_coord = []
        start = 0
        for l in record_len:
            batch_node_grid_coord.append(grid_coord_batches[start:start + l])
            start += l


        # print(record_len)
        for b in range(B):
            for i in range(1, record_len[b]):  # i=0 ego 不做变换 只对后面的neb进行坐标系变换
                t_matrix = pairwise_t_matrix[b, i, 0, ...]
                ## 对batch_node_coord 和 batch_node_grid_coord 的xyz进行坐标系转换
                ## batch_node_coord batch_node_grid_coord 在grid_size 中
                neighbor_grid_coord = batch_node_grid_coord[b][i]
                neighbor_grid_coord_origin = self.get_coord_origin(neighbor_grid_coord.double(), lidar_range, voxel_size)
                neighbor_grid_coord_projected = self.project_points_by_matrix(neighbor_grid_coord_origin, t_matrix)
                batch_node_grid_coord[b][i] = self.get_coord_normalized(neighbor_grid_coord_projected, lidar_range, voxel_size)


        # 恢复成 N × 3
        grid_coord_batches_transformed = [torch.cat(cav_node, dim=0) for cav_node in batch_node_grid_coord]
        final_grid_coord = torch.cat(grid_coord_batches_transformed, dim=0)  # shape: (N, 3)

        # Valid coordinate mask
        valid_mask = (final_grid_coord >= 0) & (final_grid_coord < grid_size)
        valid_mask = valid_mask.all(dim=1)
        final_grid_coord = final_grid_coord[valid_mask]
        feat = feat[valid_mask]
        batch_idx = batch_idx[valid_mask]
        ego_mask = ego_mask[valid_mask]


        # 生成映射表，例如原始 cav idx 为 [0,1,2,3,4,5,6,7,8]，映射成 [0,0,0,1,1,1,1,2,2]
        cav_to_group = torch.repeat_interleave(torch.arange(len(record_len), device=batch_idx.device), record_len)

        # 用映射表将 batch_idx 映射到 group idx（新的 batch 单元）
        new_batch_idx = cav_to_group[batch_idx]  # shape: (N,)


        # ego  neb  embedding
        _mask = ego_mask.unsqueeze(1)
        feat = feat + torch.where(
            _mask,  # [n,1] → broadcast to [n,32]
            self.ego_embedding_0,  # [32] → broadcast to [n,32]
            self.neb_embedding_0  # [32] → broadcast to [n,32]
        )


        point_dict = {
            "feat": feat,
            "coord": final_grid_coord,
            "grid_coord": torch.floor(final_grid_coord).int(),
            "batch": new_batch_idx,
            "batch_veh": batch_idx,
            "grid_size": point_all["grid_size"],
            "lidar_range": point_all["lidar_range"],
            "voxel_size": point_all["voxel_size"],
            "scale_factor": point_all["scale_factor"],
            "ego_mask": ego_mask,
            "ego_idx": ego_idx,
        }

        return point_dict


    def project_points_by_matrix(self, points, transformation_matrix):
        # convert to homogeneous coordinates via padding 1 at the last dimension.
        # (N, 4)
        points_homogeneous = nn.functional.pad(points, (0, 1), mode="constant", value=1)
        # (N, 4)
        projected_points = torch.einsum("ik, jk->ij", points_homogeneous, transformation_matrix)

        return projected_points[:, :3]

    def get_coord_origin(self, coord, lidar_range, voxel_size):
        return lidar_range[:3] + coord * voxel_size

    def get_coord_normalized(self, coord, lidar_range, voxel_size):
        return (coord - lidar_range[:3]) / voxel_size






class PointMambaFusionAlign(PointMambaFusion):
    def __init__(self, args):
        super().__init__(args)
        in_channel = args['in_channel']
        out_channel = args['out_channel']
        enc_dim = out_channel

        enc_patch_size = args['enc_patch_size']
        block_num = args["block_num"]

        backbone_dim = args["backbone_dim"]



        self.align = args.get('align', False)

        self.in_layer = nn.Sequential(
            nn.Linear(enc_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.LeakyReLU(inplace=True),
        )

        dim_r = 64
        dim_r_sqrt = int(np.sqrt(dim_r))
        dim_r = dim_r_sqrt ** 2

        self.proj2d = nn.Sequential(
            nn.Conv2d(backbone_dim, backbone_dim // 3, kernel_size=1, stride=1, padding=0),
        )

        self.scene_prompt_extract = nn.Sequential(
            nn.Conv2d(backbone_dim + 1, enc_dim*4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(enc_dim*4),
            nn.ReLU(inplace=True),
            nn.Conv2d(enc_dim*4, enc_dim*2, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(enc_dim*2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((dim_r_sqrt, dim_r_sqrt)),
            nn.Conv2d(enc_dim*2, enc_dim*2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(enc_dim*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(enc_dim*2, enc_dim*2, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(enc_dim*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(enc_dim*2, enc_dim, kernel_size=1, stride=1, padding=0),
            nn.Flatten(start_dim=2),  # output [B,dim,dim_r]
        )

        self.scene_shared_prompt = nn.Embedding(dim_r, 2 * enc_dim)
        nn.init.uniform_(self.scene_shared_prompt.weight, -1 / enc_dim, 1 / enc_dim)

        self.ego_embedding_2d = nn.Parameter(torch.ones(backbone_dim) * 0.0001)
        self.neb_embedding_2d = nn.Parameter(torch.ones(backbone_dim) * 0.0002)

        self.offset_prompt_extract = nn.Sequential(
            nn.Linear(enc_dim*dim_r, 4*enc_dim),
            nn.LayerNorm(4*enc_dim),
            nn.ReLU(inplace=True),
            nn.Linear(4*enc_dim, 2*enc_dim),
        )

        self.offset_proposal_net = nn.Sequential(
            nn.Linear(4 * enc_dim, 8 * enc_dim),
            nn.LayerNorm(8 * enc_dim),
            nn.ReLU(inplace=True),
            nn.Linear(8 * enc_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.ReLU(inplace=True),
            nn.Linear(enc_dim, 2),
            nn.Tanh(),
        )

        self.offset_compensate_net = nn.Sequential(
            nn.Linear(2 * enc_dim + 6, 8 * enc_dim),
            nn.LayerNorm(8 * enc_dim),
            nn.ReLU(inplace=True),
            nn.Linear(8 * enc_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.ReLU(inplace=True),
            nn.Linear(enc_dim, 2),
            nn.Tanh(),
        )

        self.feat_align_net = nn.Sequential(
            nn.Linear(4 * enc_dim, 2 * enc_dim),
            nn.LayerNorm(2 * enc_dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * enc_dim, enc_dim),
        )


        # self.ego_embedding_1 = nn.Parameter(torch.ones(enc_dim) * 0.0001)
        # self.neb_embedding_1 = nn.Parameter(torch.ones(enc_dim) * 0.0002)

        # self.enc_blocks2 = PointMambaEncoderBackbone(enc_dim, enc_patch_size, block_num, suffix="_aligned")
        self.enc_blocks2 = PointMambaEncoderBackbone(enc_dim, enc_patch_size, block_num, suffix="_aligned")





    def train_align_net_only(self):
        for p in self.parameters():
            p.requires_grad = False

        for p in self.in_layer.parameters():
            p.requires_grad = True

        for p in self.proj2d.parameters():
            p.requires_grad = True

        for p in self.scene_prompt_extract.parameters():
            p.requires_grad = True

        for p in self.scene_shared_prompt.parameters():
            p.requires_grad = True

        for p in self.offset_prompt_extract.parameters():
            p.requires_grad = True

        self.ego_embedding_2d.requires_grad_(True)
        self.neb_embedding_2d.requires_grad_(True)

        for p in self.offset_proposal_net.parameters():
            p.requires_grad = True

        for p in self.offset_compensate_net.parameters():
            p.requires_grad = True

        for p in self.feat_align_net.parameters():
            p.requires_grad = True

        for p in self.enc_blocks2.parameters():
            p.requires_grad = True


    def init_weights(self):
        _init_weights(self.in_layer)
        _init_weights(self.proj2d)
        _init_weights(self.scene_prompt_extract)
        _init_weights(self.scene_shared_prompt)
        _init_weights(self.offset_prompt_extract)
        _init_weights(self.offset_proposal_net)
        _init_weights(self.offset_compensate_net)
        _init_weights(self.feat_align_net)




    def forward(self, point_all, record_len, pairwise_t_matrix, backbone_net=None):
        align_result = {}

        point_dict = self.point_fusion(point_all, record_len, pairwise_t_matrix)
        point = self.enc_blocks(point_dict)

        outputs = point["semantic_outputs"]

        ### align
        if backbone_net is not None and self.align:
            point, offset_dict = self.offset_compensate(point, backbone_net)

            align_result.update(offset_dict)

        point = self.enc_blocks2(point)

        outputs.update(point["semantic_outputs"])

        args = {
            "grid_size": point["grid_size"],
            "lidar_range": point["lidar_range"],
        }
        semantic_outputs = {
            "outputs": outputs,
            "args": args,
        }

        return point, semantic_outputs, align_result


    def offset_compensate(self, point, backbone_net):
        feats = point["feat"]
        coords = point["grid_coord"]
        batch = point["batch"]
        batch_veh = point["batch_veh"]
        grid_size = point["grid_size"]
        ego_mask = point["ego_mask"]
        ego_idx_list = point["ego_idx"]

        if (~ego_mask).sum() == 0:
            return point, {}

        # Gx, Gy, Gz = grid_size.tolist()


        feature_fused = self.bev_feat_extract(feats, coords, batch, grid_size)
        feature_veh = self.bev_feat_extract(feats, coords, batch_veh, grid_size)



        with torch.no_grad():
            feature_fused = backbone_net(feature_fused).detach()
            feature_veh = backbone_net(feature_veh).detach()

        # feature_fused = feature_fused.detach().clone()

        # assert not torch.isnan(feature_fused).any()

        occ_ego, occ_neb = self.get_2d_occ(point)
        feature_fused = feature_fused + occ_ego * self.ego_embedding_2d.view(1, -1, 1, 1) + occ_neb + self.neb_embedding_2d.view(1, -1, 1, 1)

        # scene_prompt = self.scene_prompt_extract(torch.cat([feature_fused, occ_ego, occ_neb], dim=1))

        feature_fused = self.proj2d(feature_fused)
        feature_veh = self.proj2d(feature_veh)

        scene_prompt_in = []
        ego_idx_now = -1
        n_veh = int(batch_veh.max()) + 1
        for i in range(n_veh):
            if i in ego_idx_list:
                ego_idx_now = i
            ego_idx_now_batch = ego_idx_list.index(ego_idx_now)     # batch after fusion
            feat_in = torch.cat([
                feature_fused[ego_idx_now_batch], # all fused
                occ_ego[ego_idx_now_batch],
                feature_veh[ego_idx_now],       # ego only
                feature_veh[i],                 # one neb only
            ], dim=0)
            scene_prompt_in.append(feat_in)

        scene_prompt_in = torch.stack(scene_prompt_in, dim=0)
        scene_prompt = self.scene_prompt_extract(scene_prompt_in)
        offset_prompt = self.offset_prompt_extract(scene_prompt.view(n_veh, -1))


        # expand to per-point: [N,4*dim,2*dim]
        # scene_prompt = scene_prompt[batch]
        W = self.scene_shared_prompt.weight  # [dim_r,2*dim]
        dynamic_prompt = torch.matmul(scene_prompt, W)  # [N, dim,2*dim]

        neb_feat = feats[~ego_mask]
        # neb_batch = batch[~ego_mask]
        neb_batch_veh = batch_veh[~ego_mask]

        neb_feat = self.in_layer(neb_feat)
        neb_feat = neb_feat + dynamic_prompt.mean(-1)[neb_batch_veh]


        D = neb_feat.shape[-1]

        neb_coords = coords[~ego_mask]
        neb_xy_norm = neb_coords[:, :2] / grid_size[:2]
        neb_xy_embed = self.sinusoidal_position_embedding(neb_xy_norm, D)
        offset_proposal = self.offset_proposal_net(torch.cat([neb_xy_embed, neb_feat, offset_prompt[neb_batch_veh]], dim=-1))

        neb_unique_idx, neb_sort_idx = torch.unique(neb_batch_veh, sorted=True, return_inverse=True)

        m, _ = offset_proposal.shape
        L = len(neb_unique_idx)      # neb 数

        mean = torch_scatter.scatter_mean(offset_proposal, neb_sort_idx, dim=0, dim_size=L)

        # Var = E[x^2] - E[x]^2
        mean_sq = torch_scatter.scatter_mean(offset_proposal ** 2, neb_sort_idx, dim=0, dim_size=L)  # [B,2]
        var = (mean_sq - mean ** 2).clamp(min=0) + 1e-6  # [B,2]
        std = var.sqrt()  # [B,2]

        offset_compensate = self.offset_compensate_net(torch.cat([offset_proposal, mean[neb_sort_idx], std[neb_sort_idx], neb_xy_embed, neb_feat], dim=-1))

        offset_proposal = offset_proposal + offset_compensate
        offset_proposal = torch.clamp(offset_proposal, min=-1, max=1)
        # offset_x = offset_proposal[:, 0] * 20
        # offset_y = offset_proposal[:, 1] * 10
        offset_x = offset_proposal[:, 0] * 10
        offset_y = offset_proposal[:, 1] * 5
        offset_xy = torch.stack([offset_x, offset_y], dim=-1)
        new_coord_xy = neb_coords[:, 0:2] + offset_xy
        new_coord = torch.cat([new_coord_xy, neb_coords[:, 2:]], dim=-1).int()

        coords_old = coords
        coords[~ego_mask] = new_coord

        neb_feat = self.feat_align_net(torch.cat([neb_xy_embed, neb_feat, offset_prompt[neb_batch_veh]], dim=-1))
        feats[~ego_mask] = feats[~ego_mask] + neb_feat

        # Valid coordinate mask
        valid_mask = (coords >= 0) & (coords < grid_size)
        valid_mask = valid_mask.all(dim=1)
        coords = coords[valid_mask]
        feats = feats[valid_mask]
        batch = batch[valid_mask]
        ego_mask = ego_mask[valid_mask]
        coords_old = coords_old[valid_mask]


        # point["coord"] = coords
        # point["grid_coord"] = coords
        # point["grid_coord_old"] = coords_old
        # point["feat"] = feat
        # point["batch"] = batch
        # point["ego_mask"] = ego_mask

        point_dict = {
            "feat": feats,
            "coord": coords,
            "grid_coord": coords,
            "batch": batch,
            "grid_size": point["grid_size"],
            "lidar_range": point["lidar_range"],
            "voxel_size": point["voxel_size"],
            "scale_factor": point["scale_factor"],
            "ego_mask": ego_mask,
            # "ego_idx": ego_idx,
            "coords_old": coords_old,
        }

        offset_xy_mean = torch_scatter.scatter_mean(offset_xy, neb_sort_idx, dim=0, dim_size=L)

        offset_dict = {
            "pred": offset_xy_mean,
            "grid_size": grid_size,
            "lidar_range": point["lidar_range"],
            "voxel_size": point["voxel_size"],
            "ego_idx": ego_idx_list,
            "neb_idx": neb_unique_idx,
        }

        return point_dict, offset_dict



    def get_2d_occ(self, point_all):
        # feats = point_all["feat"]
        # coords = point_all['coord']  # N*3
        coords = point_all['grid_coord']  # N*3
        batch = point_all['batch']  # N   [0, 0, ..., 1, .., 2]
        grid_size = point_all['grid_size']  # [704, 200, 10]
        ego_mask = point_all['ego_mask'].int()  # N 1

        W, H, _ = grid_size.tolist()
        B = int(batch.max()) + 1
        # linear index for each (x,y) in each batch
        idx = batch * (H * W) + coords[:,1] * W + coords[:,0]
        occ_ego, _ = torch_scatter.scatter_max(ego_mask, idx, dim=0, dim_size=B*H*W)
        occ_neb, _ = torch_scatter.scatter_max(1-ego_mask, idx, dim=0, dim_size=B*H*W)
        # reshape into [B, C, H, W]
        occ_ego = occ_ego.view(B, H, W, -1).permute(0, 3, 1, 2)
        occ_neb = occ_neb.view(B, H, W, -1).permute(0, 3, 1, 2)
        occ_ego = F.max_pool2d(occ_ego.float(), kernel_size=2, stride=2).int()
        occ_neb = F.max_pool2d(occ_neb.float(), kernel_size=2, stride=2).int()
        return occ_ego, occ_neb



    def sinusoidal_position_embedding(self, xy, d_model) -> torch.Tensor:
        """
        xy_norm: [n, 2], values in [0,1]
        d_model: embedding dimension (must be even)
        returns: [n, d_model]
        """
        assert d_model % 2 == 0, "d_model must be even"
        n, _ = xy.shape
        d_half = d_model // 2

        # 构造频率项
        div_term = torch.exp(
            torch.arange(0, d_half, 2, device=xy.device) *
            (-math.log(10000.0) / d_half)
        )  # [d_half/2]

        # X 方向的 sin/cos
        pos_x = xy[:, 0].unsqueeze(1)  # [n,1]
        pe_x = torch.zeros(n, d_half, device=xy.device)
        pe_x[:, 0::2] = torch.sin(pos_x * div_term)
        pe_x[:, 1::2] = torch.cos(pos_x * div_term)

        # Y 方向的 sin/cos
        pos_y = xy[:, 1].unsqueeze(1)
        pe_y = torch.zeros(n, d_half, device=xy.device)
        pe_y[:, 0::2] = torch.sin(pos_y * div_term)
        pe_y[:, 1::2] = torch.cos(pos_y * div_term)

        # 拼接 X 和 Y 的 embedding
        pe = torch.cat([pe_x, pe_y], dim=1)  # [n, d_model]
        return pe










