# -*- coding: utf-8 -*-
# Author: Xiangbo Gao <xiangbogaobarry@gmail.com>
# License: MIT License

# -*- coding: utf-8 -*-

import numpy as np

from opencood.utils import pcd_utils
from opencood.data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor
import torch

from opencood.utils.camera_utils import normalize_img


class PointPreprocessor(BasePreprocessor):
    """
    Lidar Point pre-processor.

    Parameters
    ----------
    preprocess_params : dict
        The dictionary containing all parameters of the preprocessing.

    train : bool
        Train or test mode.
    """

    def __init__(self, preprocess_params, train):
        super(PointPreprocessor, self).__init__(preprocess_params, train)
        self.lidar_range = np.array(self.params['cav_lidar_range'])
        self.voxel_size = np.array(self.params['args']['voxel_size'])
        self.input_dim = 4
        if 'input_dim' in self.params['args']:
            self.input_dim = self.params['args']['input_dim']

        grid_size = (self.lidar_range[3:6] - np.array(self.lidar_range[0:3])) / self.voxel_size
        self.grid_size = np.round(grid_size).astype(np.int64)

        self.scale_factor = 1.0
        if 'scale_factor' in self.params['args']:
            self.scale_factor = self.params['args']['scale_factor']

    def preprocess(self, pcd_np):
        """
        Preprocess the lidar points by simple sampling.

        Parameters
        ----------
        pcd_np : np.ndarray
            The raw lidar.

        Returns
        -------
        data_dict : the output dictionary.
        """
        # data_dict = {}
        # sample_num = self.params['args']['sample_num']

        # pcd_np = pcd_utils.downsample_lidar(pcd_np, sample_num)
        # data_dict['downsample_lidar'] = pcd_np

        x_min, y_min, z_min, x_max, y_max, z_max = self.lidar_range

        # keep_mask = (
        #     (pcd_np[:, 0] >= x_min) & (pcd_np[:, 0] < x_max) &
        #     (pcd_np[:, 1] >= y_min) & (pcd_np[:, 1] < y_max) &
        #     (pcd_np[:, 2] >= z_min) & (pcd_np[:, 2] < z_max)
        # )
        #
        # if keep_mask.sum() != 0:
        #     pcd_np = pcd_np[keep_mask]
        # else:
        #     print(f"No point within the lidar range.  0 / {pcd_np.shape[0]}")

        grid_coords = (pcd_np[:, :3] - self.lidar_range[:3]) / (self.voxel_size / self.scale_factor)

        # feat = np.concatenate([pcd_np[:, :3], pcd_np[:, 3:]],axis=1)
        # feat = np.concatenate([grid_coords[:, :3], pcd_np[:, 3:]])
        if self.input_dim == 4:
            normalized_coords = (pcd_np[:, :3] - self.lidar_range[:3]) / (self.lidar_range[3:] - self.lidar_range[:3])
            feat = np.concatenate([normalized_coords, pcd_np[:, 3:]], axis=-1).astype(np.float32)
        else:
            feat = pcd_np[:, 3:]

        _grid_coords = np.floor(grid_coords)
        mask = np.all((_grid_coords >= 0) & (_grid_coords < self.grid_size), axis=1)
        grid_coords = grid_coords[mask]
        feat = feat[mask]

        data_dict = {
            'feat': torch.from_numpy(feat),
            "coord": torch.from_numpy(grid_coords).float(),
            # "coord": torch.from_numpy(np.floor(grid_coords)),
        }

        return data_dict

    def collate_batch(self, batch):
        """
        Collate the batch data.
        """
        coords = []
        feats = []
        batch_idx = []

        for i in range(len(batch['feat'])):
            coords.append(batch['coord'][i])
            feats.append(batch['feat'][i])
            batch_idx.extend([i] * batch['coord'][i].shape[0])

        batch_idx = torch.tensor(batch_idx)
        coords = torch.concat(coords, axis=0)
        feats = torch.concat(feats, axis=0)

        return {
            'coord': coords,
            "grid_coord": torch.floor(coords).int(),
            'feat': feats,
            'grid_size': torch.from_numpy(self.grid_size),
            'batch': batch_idx,
            'lidar_range': torch.from_numpy(self.lidar_range),
            'voxel_size': torch.from_numpy(self.voxel_size),
            'scale_factor': self.scale_factor
        }



# class PointPreprocessor(BasePreprocessor):
#     """
#     Lidar Point pre-processor.
#
#     Parameters
#     ----------
#     preprocess_params : dict
#         The dictionary containing all parameters of the preprocessing.
#
#     train : bool
#         Train or test mode.
#     """
#
#     def __init__(self, preprocess_params, train):
#         super(PointPreprocessor, self).__init__(preprocess_params,
#                                                 train)
#         self.lidar_range = self.params['cav_lidar_range']
#         self.voxel_size = self.params['args']['voxel_size']
#
#         grid_size = (np.array(self.lidar_range[3:6]) - np.array(self.lidar_range[0:3])) / np.array(self.voxel_size)
#         self.grid_size = np.round(grid_size).astype(np.int64)
#
#     def preprocess(self, pcd_np):
#         """
#         Preprocess the lidar points by simple sampling.
#
#         Parameters
#         ----------
#         pcd_np : np.ndarray
#             The raw lidar.
#
#         Returns
#         -------
#         data_dict : the output dictionary.
#         """
#         # # data_dict = {}
#         # # sample_num = self.params['args']['sample_num']
#         #
#         # # pcd_np = pcd_utils.downsample_lidar(pcd_np, sample_num)
#         # # data_dict['downsample_lidar'] = pcd_np
#         #
#         # x_min, y_min, z_min, x_max, y_max, z_max = self.lidar_range
#         #
#         # mask = (
#         #         (pcd_np[:, 0] >= x_min) & (pcd_np[:, 0] <= x_max) &
#         #         (pcd_np[:, 1] >= y_min) & (pcd_np[:, 1] <= y_max) &
#         #         (pcd_np[:, 2] >= z_min) & (pcd_np[:, 2] <= z_max)
#         # )
#         #
#         # pcd_np = pcd_np[mask]
#         #
#         # normalized_coords = (pcd_np[:, :3] - np.array(self.lidar_range[:3])) / np.array(self.voxel_size)
#         #
#         # feat = np.concatenate([pcd_np[:, :3], pcd_np[:, 3:]], axis=1)
#         # # feat = np.concatenate([normalized_coords[:, :3], pcd_np[:, 3:]])
#
#         data_dict = {
#             # 'feat': torch.from_numpy(feat),
#             # "coord": torch.from_numpy(np.floor(normalized_coords)),
#             "coord": torch.from_numpy(pcd_np),
#         }
#
#         return data_dict
#
#     def collate_batch(self, batch):
#         """
#         Collate the batch data.
#         """
#
#         coords = []
#         # feats = []
#         batch_idx = []
#
#         for i in range(len(batch['coord'])):
#             coords.append(batch['coord'][i])
#             # feats.append(batch['feat'][i])
#             batch_idx.extend([i] * batch['coord'][i].shape[0])
#
#         batch_idx = torch.tensor(batch_idx)
#         coords = torch.cat(coords, axis=0)
#         # feats = torch.concat(feats, axis=0)
#
#         return {
#             'coord': coords,
#             # "grid_coord": torch.floor(coords).int(),
#             # 'feat': feats,
#             'grid_size': torch.from_numpy(self.grid_size),
#             'batch': batch_idx,
#             'lidar_range': torch.tensor(self.lidar_range),
#             'voxel_size': torch.tensor(self.voxel_size)
#         }








