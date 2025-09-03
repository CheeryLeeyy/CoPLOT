


import torch.nn as nn
import torch
from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.base_bev_backbone_resnet import ResNetBEVBackbone
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.utils.model_utils import check_trainable_module


from opencood.models.sub_modules.point_transformer_v3 import PointTransformerEncoder, PointTransformerFusion


class PointTransformer(nn.Module):
    def __init__(self, args: dict):
        super(PointTransformer, self).__init__()
        self.args = args

        self.lidar_range = args['lidar_range']

        self.encoder = PointTransformerEncoder(args["encoder_args"])

        self.fusion_net = PointTransformerFusion(args["fusion_args"])

        if 'backbone_args' in args:
            self.backbone = ResNetBEVBackbone(args['backbone_args'])
        else:
            self.simple_conv =  nn.Sequential(
                nn.MaxPool2d(kernel_size=2),
                nn.Conv2d(args["fusion_args"]["out_channel"], args["in_head"], 3, 1, 1),
            )
            self.backbone = lambda x: {'spatial_features_2d': self.simple_conv(x["spatial_features"])}

        self.shrink_flag = False
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])


        self.cls_head = nn.Conv2d(args["in_head"], args['anchor_number'], kernel_size=1)
        self.reg_head = nn.Conv2d(args["in_head"], 7 * args['anchor_number'], kernel_size=1)
        self.use_dir = False
        if 'dir_args' in args.keys():
            self.use_dir = True
            self.dir_head = nn.Conv2d(args["in_head"], args['dir_args']['num_bins'] * args['anchor_number'], kernel_size=1)  # BIN_NUM = 2


        check_trainable_module(self)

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

    def forward(self, data_dict):

        record_len = data_dict['record_len']


        pairwise_t_matrix = data_dict['pairwise_t_matrix']

        batch_dict = {}
        batch_dict.update(data_dict['processed_lidar'])     # 'coord', 'grid_coord', 'feat', 'grid_size', 'batch', 'lidar_range', 'voxel_size'

        point_features = self.encoder(batch_dict)

        batch_dict['point_features'] = point_features


        fused_feature_2d = self.fusion_net(point_features, record_len, pairwise_t_matrix)



        batch_dict['spatial_features'] = fused_feature_2d
        batch_dict = self.backbone(batch_dict)
        fused_feature = batch_dict['spatial_features_2d']



        if self.shrink_flag:
            fused_feature = self.shrink_conv(fused_feature)



        # spatial_features_2d is [sum(cav_num), 256, 50, 176]
        # output only contains ego
        # [B, 256, 50, 176]

        # # in: [2, 384, 100, 352]
        # psm_single = self.cls_head(spatial_features_2d)
        # rm_single = self.reg_head(spatial_features_2d)
        # if self.use_dir:
        #     dir_single = self.dir_head(spatial_features_2d)
        #


        # print('fused_feature: ' , fused_feature.shape)


        psm = self.cls_head(fused_feature)
        rm = self.reg_head(fused_feature)

        output_dict = {'cls_preds': psm,
                       'reg_preds': rm}
        if self.use_dir:
            output_dict.update({
                'dir_preds': self.dir_head(fused_feature),
                # 'dir_preds_single': dir_single,
            })



        # output_dict.update({'cls_preds_single': psm_single,
        #                     'reg_preds_single': rm_single,
        #                     'comm_rate': communication_rates
        #                     })
        return output_dict











