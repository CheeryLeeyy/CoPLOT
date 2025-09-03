

import torch
import torch.nn as nn

from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.models.mamba_2d.vss import MambaFusion

from opencood.models.sub_modules.torch_transformation_utils import warp_affine_simple
from opencood.utils.transformation_utils import normalize_pairwise_tfm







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




##########

class PointPillarComamba(nn.Module):
    def __init__(self, args):
        super(PointPillarComamba, self).__init__()

        # self.max_cav = args['max_cav']
        # PIllar VFE
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])

        self.voxel_size = args['voxel_size']

        self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
        # used to downsample the feature map for efficient computation
        self.shrink_flag = False
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])
        self.compression = False

        if args['compression'] > 0:
            self.compression = True
            self.naive_compressor = NaiveCompressor(256, args['compression'])


        """For feature transformation"""
        self.cav_range = args['lidar_range']
        self.H = (self.cav_range[4] - self.cav_range[1])
        self.W = (self.cav_range[3] - self.cav_range[0])
        self.fake_voxel_size = 1

        self.fusion_net = MambaFusion(256)

        self.cls_head = nn.Conv2d(256, args['anchor_number'], kernel_size=1)
        self.reg_head = nn.Conv2d(256, 7 * args['anchor_number'], kernel_size=1)

        if 'dir_args' in args.keys():
            self.use_dir = True
            self.dir_head = nn.Conv2d(256, args['dir_args']['num_bins'] * args['anchor_number'], kernel_size=1)  # BIN_NUM = 2

        if args['backbone_fix']:
            self.backbone_fix()


        _init_weights(self)



    def backbone_fix(self):
        """
        Fix the parameters of backbone during finetune on timedelay。
        """
        for p in self.pillar_vfe.parameters():
            p.requires_grad = False

        for p in self.scatter.parameters():
            p.requires_grad = False

        for p in self.backbone.parameters():
            p.requires_grad = False

        if self.compression:
            for p in self.naive_compressor.parameters():
                p.requires_grad = False
        if self.shrink_flag:
            for p in self.shrink_conv.parameters():
                p.requires_grad = False

        for p in self.cls_head.parameters():
            p.requires_grad = False
        for p in self.reg_head.parameters():
            p.requires_grad = False



    def regroup(self, x, record_len):
        cum_sum_len = torch.cumsum(record_len, dim=0)
        split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
        return split_x

    def wrapp_affine(self, x, pairwise_t_matrix, record_len, transform_idx=0):
        # calculate pairwise affine transformation matrix
        _, _, H0, W0 = x.shape  # original feature map shape H0, W0
        # affine_matrix = normalize_pairwise_tfm(pairwise_t_matrix, H0, W0, self.voxel_size[0])
        affine_matrix = normalize_pairwise_tfm(pairwise_t_matrix, self.H, self.W, self.fake_voxel_size)
        _, C, H, W = x.shape
        B, L = affine_matrix.shape[:2]
        split_x = self.regroup(x, record_len)
        batch_node_features = split_x
        out = []
        # iterate each batch
        # transform_idx = 0  # default: 0 (ego)
        for b in range(B):
            N = record_len[b]
            t_matrix = affine_matrix[b][:N, :N, :, :]
            # update each node i
            # i = 0 # ego
            neighbor_feature = warp_affine_simple(batch_node_features[b],
                                            t_matrix[transform_idx, :, :, :],
                                            (H, W))
            # out.append(torch.max(neighbor_feature, dim=0)[0])
            out.append(neighbor_feature)
        out = torch.cat(out, dim=0)

        return out



    def forward(self, data_dict):
        voxel_features = data_dict['processed_lidar']['voxel_features']
        voxel_coords = data_dict['processed_lidar']['voxel_coords']
        voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
        record_len = data_dict['record_len']
        # spatial_correction_matrix = data_dict['spatial_correction_matrix']

        pairwise_t_matrix = data_dict['pairwise_t_matrix']  # [B, L, L, 4, 4], B batchsize, L max_cav


        # # B, max_cav, 3(dt dv infra), 1, 1
        # prior_encoding =\
        #     data_dict['prior_encoding'].unsqueeze(-1).unsqueeze(-1)

        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}
        # n, 4 -> n, c
        batch_dict = self.pillar_vfe(batch_dict)
        # n, c -> N, C, H, W
        batch_dict = self.scatter(batch_dict)
        batch_dict = self.backbone(batch_dict)

        spatial_features_2d = batch_dict['spatial_features_2d']

        # S =  4
        # start_idx = 5 - S
        # spatial_features_2d[start_idx:] = 0


        # downsample feature to reduce memory
        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        # compressor
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)




        spatial_features_2d = self.wrapp_affine(spatial_features_2d, pairwise_t_matrix, record_len)


        fused_feature = self.fusion_net(spatial_features_2d, record_len)

        cls_preds = self.cls_head(fused_feature)
        reg_preds = self.reg_head(fused_feature)

        output_dict = {
            'cls_preds': cls_preds,
            'reg_preds': reg_preds,
        }

        if self.use_dir:
            dir_preds = self.dir_head(fused_feature)
            output_dict.update({'dir_preds': dir_preds})


        return output_dict