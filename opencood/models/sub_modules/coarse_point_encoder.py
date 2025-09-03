import torch
import torch.nn as nn
import numpy as np
from torch_scatter import scatter_mean, scatter_max, scatter_sum


class CoarsePointEncoder(nn.Module):
    def __init__(self, in_feat_dim=4, out_feat_dim=32):
        """
        A “coarse point” encoder that aggregates all raw points within each
        integer grid cell into a single representative feature vector.

        Args:
          model_cfg: dict with keys
            - 'use_norm'        (bool): apply BatchNorm in MLP?
            - 'with_distance'   (bool): include XY-plane distance feature?
            - 'use_absolute_xyz'(bool): include mean XYZ as feature?
            - 'num_filters'     (list[int]): MLP output dims, e.g. [64,128]
          in_feat_dim: int, number of raw point features (e.g. 4: x,y,z,intensity)
        """
        super().__init__()
        self.use_norm = True
        self.with_distance = True
        # self.with_distance = False
        self.use_abs_xyz = True

        # compute MLP input dimension
        dim = in_feat_dim  # raw features (e.g. x,y,z,intensity)
        dim += 3 if self.use_abs_xyz else 0  # mean_coord (3) + grid_center (3)
        if self.with_distance:
            dim += 1  # XY-plane distance

        dim += 9  # mean_cluster, mean_center, mean_coord-grid_center
        dim += 1  # density feature
        dim += 1  # max intensity feature

        # build a simple PFN-like MLP: Linear → (BatchNorm) → ReLU layers
        num_filters = [dim, out_feat_dim * 2, out_feat_dim]
        layers = []
        for i in range(len(num_filters) - 1):
            layers.append(nn.Linear(num_filters[i], num_filters[i + 1], bias=not self.use_norm))
            if self.use_norm:
                layers.append(nn.BatchNorm1d(num_filters[i + 1]))
            layers.append(nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(*layers)

    def forward(self, points_input):
        """
        Args:
          points_input: dict with
            'coord'      (FloatTensor[N,3]): raw xyz coords
            'grid_coord' (LongTensor [N,3]): floor(coord)
            'feat'       (FloatTensor[N,4]): raw features (xyz,intensity)
            'batch'      (LongTensor [N, ]): batch idx per point
            'grid_size'  (LongTensor [3, ]): (Gx, Gy, Gz) grid dimensions
        """
        coord = points_input['coord']  # [N,3]
        grid = points_input['grid_coord']  # [N,3]
        feat = points_input['feat']  # [N,4]
        batch_ids = points_input['batch']  # [N,]
        grid_size = points_input['grid_size']
        Gx, Gy, Gz = points_input['grid_size'].tolist()

        # 1) linearize each (batch, x,y,z) to a single id
        stride_z = Gx * Gy
        stride_b = Gx * Gy * Gz
        linear_id = (batch_ids * stride_b
                     + grid[:, 2] * stride_z
                     + grid[:, 1] * Gx
                     + grid[:, 0])  # [N,]

        # 2) find unique cells and inverse mapping
        unique_id, inverse = torch.unique(linear_id, return_inverse=True)
        M = unique_id.size(0)
        device = coord.device

        # 3) aggregate via torch_scatter
        # 3.1 mean raw xyz coords
        mean_coord = scatter_mean(coord, inverse, dim=0, dim_size=M)  # [M,3]
        # 3.2 cluster offset: mean of (coord - mean_coord)
        f_cluster = torch.abs(coord - mean_coord[inverse])  # [N,3]
        mean_cluster = scatter_mean(f_cluster, inverse, dim=0, dim_size=M)  # [M,3]

        # 3.3 cell-center offset
        grid_center = grid.float() + 0.5  # [N,3]
        mean_grid_center = scatter_mean(grid_center, inverse, dim=0, dim_size=M)  # [M,3]
        f_center = torch.abs(coord - grid_center)  # [N,3]
        mean_center = scatter_mean(f_center, inverse, dim=0, dim_size=M)  # [M,3]

        # 3.4 mean raw features
        mean_feat = scatter_mean(feat, inverse, dim=0, dim_size=M)  # [M,4]

        # 3.5 density = count / 400, clipped to 1
        counts = scatter_sum(torch.ones_like(inverse, dtype=torch.float, device=device), inverse, dim=0,
                             dim_size=M).unsqueeze(1)  # [M,1]
        density = (counts / 400.0).clamp(max=1.0)  # [M,1]

        # 3.6 max intensity
        intensity = feat[:, -1]  # [N,]
        max_int, _ = scatter_max(intensity, inverse, dim=0, dim_size=M)  # [M,]
        max_int = max_int.unsqueeze(1)  # [M,1]

        features = [mean_feat, mean_cluster, mean_center, mean_coord - mean_grid_center, density, max_int]

        # 3.7 optional XY-plane distance
        if self.with_distance:
            scene_center = grid_size[:2] / 2
            xy = coord[:, :2]  # [N,2]
            dist_xy_pts = (((xy - scene_center) / scene_center) ** 2).sum(1, keepdim=True).sqrt()  # [N,1]
            mean_dist = scatter_mean(dist_xy_pts, inverse, dim=0, dim_size=M)  # [M,1]
            features.append(mean_dist)

        # 3.8 optional absolute xyz
        if self.use_abs_xyz:
            features.insert(0, mean_coord / grid_size)  # [M,3]

        # 4) concatenate all features → [M, D_in]
        feats = torch.cat(features, dim=1)

        # 5) apply MLP → [M, D_out]
        out_feat = self.mlp(feats)

        # 6) recover coarse_coords and batch ids
        b_id = unique_id // stride_b
        rem = unique_id % stride_b
        z_id = rem // stride_z
        rem2 = rem % stride_z
        y_id = rem2 // Gx
        x_id = rem2 % Gx
        coarse_coords = torch.stack([x_id, y_id, z_id], dim=1)
        coarse_point_batch = b_id



        B1 = int(batch_ids.max()) + 1
        B2 = int(coarse_point_batch.max()) + 1

        if B1 != B2:
            mask = coarse_point_batch < B1
            coarse_point_batch = coarse_point_batch[mask]
            coarse_coords = coarse_coords[mask]
            out_feat = out_feat[mask]


        out_dict = {
            'coord': coarse_coords,  # [N,3]
            'grid_coord': coarse_coords.int(),  # [N,3]
            'feat': out_feat,
            'batch': coarse_point_batch,
            'grid_size': points_input['grid_size'],
            'lidar_range': points_input['lidar_range'],
            'voxel_size': points_input['voxel_size'],
            'scale_factor': points_input['scale_factor'],
        }

        # # 5) recover representative index per voxel
        # idx = torch.arange(inverse.size(0), device=inverse.device)
        # rep_idx, _ = scatter_max(idx, inverse, dim=0, dim_size=M)
        #
        # # recover coarse coords and batch
        # coarse_coords = grid[rep_idx]  # [M,3]
        # coarse_point_batch = batch_ids[rep_idx]  # [M]
        #
        #
        # # assemble output dict
        # out_dict = {
        #     # 'coord': mean_coord,  # [M,3]
        #     'coord': coarse_coords,
        #     'grid_coord': coarse_coords.int(),  # [M,3]
        #     'feat': out_feat,
        #     'batch': coarse_point_batch,  # [M]
        #     'grid_size': points_input['grid_size'],
        #     'lidar_range': points_input['lidar_range'],
        #     'voxel_size': points_input['voxel_size'],
        #     'scale_factor': points_input['scale_factor'],
        # }
        #

        return out_dict



#
# class CoarsePointEncoder(nn.Module):
#     def __init__(self, in_feat_dim=4, out_feat_dim=32):
#         """
#         A “coarse point” encoder that aggregates all raw points within each
#         integer grid cell into a single representative feature vector.
#
#         Args:
#           model_cfg: dict with keys
#             - 'use_norm'        (bool): apply BatchNorm in MLP?
#             - 'with_distance'   (bool): include XY-plane distance feature?
#             - 'use_absolute_xyz'(bool): include mean XYZ as feature?
#             - 'num_filters'     (list[int]): MLP output dims, e.g. [64,128]
#           in_feat_dim: int, number of raw point features (e.g. 4: x,y,z,intensity)
#         """
#         super().__init__()
#         self.use_norm = True
#         self.with_distance = True
#         # self.with_distance = False
#         self.use_abs_xyz = True
#
#         # compute MLP input dimension
#         dim = in_feat_dim  # raw features (e.g. x,y,z,intensity)
#         dim += 3 if self.use_abs_xyz else 0  # mean_coord (3) + grid_center (3)
#         if self.with_distance:
#             dim += 1  # XY-plane distance
#
#         dim += 9  # mean_cluster, mean_center, mean_coord-grid_center
#         dim += 1  # density feature
#         dim += 1  # max intensity feature
#
#         # build a simple PFN-like MLP: Linear → (BatchNorm) → ReLU layers
#         num_filters = [dim, out_feat_dim * 2, out_feat_dim]
#         layers = []
#         for i in range(len(num_filters) - 1):
#             layers.append(nn.Linear(num_filters[i], num_filters[i + 1], bias=not self.use_norm))
#             if self.use_norm:
#                 layers.append(nn.BatchNorm1d(num_filters[i + 1]))
#             layers.append(nn.ReLU(inplace=True))
#         self.mlp = nn.Sequential(*layers)
#
#     def forward(self, points_input):
#         """
#         Args:
#           points_input: dict with
#             'coord'      (FloatTensor[N,3]): raw xyz coords
#             'grid_coord' (LongTensor [N,3]): floor(coord)
#             'feat'       (FloatTensor[N,4]): raw features (xyz,intensity)
#             'batch'      (LongTensor [N, ]): batch idx per point
#             'grid_size'  (LongTensor [3, ]): (Gx, Gy, Gz) grid dimensions
#         """
#         coord = points_input['coord']  # [N,3]
#         grid = points_input['grid_coord']  # [N,3]
#         feat = points_input['feat']  # [N,4]
#         batch_ids = points_input['batch']  # [N,]
#         grid_size = points_input['grid_size']
#         Gx, Gy, Gz = points_input['grid_size'].tolist()
#
#         # 1) linearize each (batch, x,y,z) to a single id
#         stride_z = Gx * Gy
#         stride_b = Gx * Gy * Gz
#         linear_id = (batch_ids * stride_b
#                      + grid[:, 2] * stride_z
#                      + grid[:, 1] * Gx
#                      + grid[:, 0])  # [N,]
#
#         # 2) find unique cells and inverse mapping
#         unique_id, inverse = torch.unique(linear_id, return_inverse=True)
#         M = unique_id.size(0)
#         device = coord.device
#
#         # 3) aggregate via torch_scatter
#         # 3.1 mean raw xyz coords
#         mean_coord = scatter_mean(coord, inverse, dim=0, dim_size=M)  # [M,3]
#         # 3.2 cluster offset: mean of (coord - mean_coord)
#         f_cluster = torch.abs(coord - mean_coord[inverse])  # [N,3]
#         mean_cluster = scatter_mean(f_cluster, inverse, dim=0, dim_size=M)  # [M,3]
#
#         # 3.3 cell-center offset
#         grid_center = grid.float() + 0.5  # [N,3]
#         mean_grid_center = scatter_mean(grid_center, inverse, dim=0, dim_size=M)  # [M,3]
#         f_center = torch.abs(coord - grid_center)  # [N,3]
#         mean_center = scatter_mean(f_center, inverse, dim=0, dim_size=M)  # [M,3]
#
#         # 3.4 mean raw features
#         mean_feat = scatter_mean(feat, inverse, dim=0, dim_size=M)  # [M,4]
#
#         # 3.5 density = count / 400, clipped to 1
#         counts = scatter_sum(torch.ones_like(inverse, dtype=torch.float, device=device), inverse, dim=0,
#                              dim_size=M).unsqueeze(1)  # [M,1]
#         density = (counts / 400.0).clamp(max=1.0)  # [M,1]
#
#         # 3.6 max intensity
#         intensity = feat[:, -1]  # [N,]
#         max_int, _ = scatter_max(intensity, inverse, dim=0, dim_size=M)  # [M,]
#         max_int = max_int.unsqueeze(1)  # [M,1]
#
#         features = [mean_feat, mean_cluster, mean_center, mean_coord - mean_grid_center, density, max_int]
#
#         # 3.7 optional XY-plane distance
#         if self.with_distance:
#             scene_center = grid_size[:2] / 2
#             xy = coord[:, :2]  # [N,2]
#             dist_xy_pts = (((xy - scene_center) / scene_center) ** 2).sum(1, keepdim=True).sqrt()  # [N,1]
#             mean_dist = scatter_mean(dist_xy_pts, inverse, dim=0, dim_size=M)  # [M,1]
#             features.append(mean_dist)
#
#         # 3.8 optional absolute xyz
#         if self.use_abs_xyz:
#             features.insert(0, mean_coord / grid_size)  # [M,3]
#
#         # 4) concatenate all features → [M, D_in]
#         feats = torch.cat(features, dim=1)
#
#         # 5) apply MLP → [M, D_out]
#         out_feat = self.mlp(feats)
#
#         # 6) recover coarse_coords and batch ids
#         b_id = unique_id // stride_b
#         rem = unique_id % stride_b
#         z_id = rem // stride_z
#         rem2 = rem % stride_z
#         y_id = rem2 // Gx
#         x_id = rem2 % Gx
#         coarse_coords = torch.stack([x_id, y_id, z_id], dim=1)
#         coarse_point_batch = b_id
#
#
#
#         B1 = int(batch_ids.max()) + 1
#         B2 = int(coarse_point_batch.max()) + 1
#
#         if B1 != B2:
#             mask = coarse_point_batch < B1
#             coarse_point_batch = coarse_point_batch[mask]
#             coarse_coords = coarse_coords[mask]
#             out_feat = out_feat[mask]
#
#
#         out_dict = {
#             'coord': coarse_coords,  # [N,3]
#             'grid_coord': coarse_coords.int(),  # [N,3]
#             'feat': out_feat,
#             'batch': coarse_point_batch,
#             'grid_size': points_input['grid_size'],
#             'lidar_range': points_input['lidar_range'],
#             'voxel_size': points_input['voxel_size'],
#             'scale_factor': points_input['scale_factor'],
#         }
#
#
#
#         return out_dict








