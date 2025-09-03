
import torch.nn as nn
import torch

from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.base_bev_backbone_resnet import ResNetBEVBackbone
from opencood.models.fuse_modules.pyramid_fuse import PyramidFusion
from opencood.utils.transformation_utils import normalize_pairwise_tfm
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.utils.model_utils import check_trainable_module


# from opencood.models.sub_modules.point_mamba_v4 import PointMambaEncoder, PointMambaFusionAlign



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




class CoPLOTAblation(nn.Module):
    def __init__(self, args: dict):
        super(CoPLOTAblation, self).__init__()
        self.args = args

        self.lidar_range = args['lidar_range']
        self.voxel_size = args['voxel_size']
        
        
        

        import importlib
        
        
        suffix = args.get('ablation_suffix', None)
        if suffix is not None:
            module_name = f"opencood.models.sub_modules.point_mamba_v4_{suffix}"
        else:
            module_name = "opencood.models.sub_modules.point_mamba_v4"
        
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            raise ImportError(f"Can not import {module_name}: {e}")
        
        # 取出两个类
        PointMambaEncoder = getattr(module, "PointMambaEncoder")
        PointMambaFusionAlign = getattr(module, "PointMambaFusionAlign")

        
        
        

        self.encoder = PointMambaEncoder(args["encoder_args"])

        self.fusion_net = PointMambaFusionAlign(args['fusion_args'])




        # base_bev_backbone
        if 'resnet' in args['base_bev_backbone']:
            self.backbone = ResNetBEVBackbone(args['base_bev_backbone'], 64)
        else:
            self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)



        self.pyramid_backbone = PyramidFusion(args['pyramid_args'])



        """
        Shrink header
        """
        self.shrink_flag = False
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])

        """
        Shared Heads
        """
        self.cls_head = nn.Conv2d(args['in_head'], args['anchor_number'], kernel_size=1)
        self.reg_head = nn.Conv2d(args['in_head'], 7 * args['anchor_number'], kernel_size=1)
        self.dir_head = nn.Conv2d(args['in_head'], args['dir_args']['num_bins'] * args['anchor_number'], kernel_size=1)  # BIN_NUM = 2

        # compressor will be only trainable
        self.compress = False
        if 'compressor' in args:
            self.compress = True
            self.compressor = NaiveCompressor(args['compressor']['input_dim'], args['compressor']['compress_ratio'])



        train_align = args.get('train_align', False)
        if train_align:
            for param in self.parameters():
                param.requires_grad_(False)
            self.fusion_net.train_align_net_only()

        check_trainable_module(self)

        # _init_weights(self)


    def init_weights(self):
        print("=="*50)
        print("init_weights")
        print("==" * 50)
        self.fusion_net.init_weights()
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
        output_dict = {'pyramid': 'semantic_late_single'}
        # output_dict = {'pyramid': 'single'}

        record_len = data_dict['record_len']
        
        if self.training:
            print("record_len", record_len.tolist())

        pairwise_t_matrix = data_dict['pairwise_t_matrix']

        batch_dict = {}
        batch_dict.update(data_dict['processed_lidar'])  # 'coord', 'grid_coord', 'feat', 'grid_size', 'batch', 'lidar_range', 'voxel_size'
        batch_dict["record_len"] = record_len

        point_dict, semantic_outputs_single, comm_vol = self.encoder(batch_dict)
        point_dict_out, result_outputs_collab, align_result = self.fusion_net(point_dict, record_len, pairwise_t_matrix, self.backbone_single)
        feature_2d = self.fusion_net.bev_feat_extract(point_dict_out["feat"], point_dict_out["grid_coord"], point_dict_out["batch"], point_dict_out["grid_size"],)

        batch_dict['spatial_features'] = feature_2d
        batch_dict = self.backbone(batch_dict)
        spatial_features_2d = batch_dict['spatial_features_2d']

        # heter_feature_2d is downsampled 2x
        # add croping information to collaboration module

        n, c, h, w = spatial_features_2d.shape

        feature, occ_outputs = self.pyramid_backbone.forward_single(spatial_features_2d)

        if self.shrink_flag:
            feature = self.shrink_conv(feature)

        cls_preds = self.cls_head(feature)
        reg_preds = self.reg_head(feature)
        dir_preds = self.dir_head(feature)

        output_dict.update({'cls_preds': cls_preds,
                            'reg_preds': reg_preds,
                            'dir_preds': dir_preds,
                            'comm_vol': comm_vol,
                            'comm_rate': comm_vol,
                            })

        output_dict.update({
            'occ_single_list': occ_outputs,
            'semantic_outputs_single': semantic_outputs_single,
            'semantic_outputs': result_outputs_collab,
        })


        if self.training and "pred" in align_result:
            align_result.update({
                'lidar_pose': data_dict['lidar_pose'],
                'lidar_pose_clean': data_dict['lidar_pose_clean'],
                'record_len' : record_len,
            })
            output_dict.update({
                'align_outputs': align_result
            })

        return output_dict



    def backbone_single(self, feat):
        batch_dict = {}
        batch_dict['spatial_features'] = feat
        batch_dict = self.backbone(batch_dict)
        spatial_features_2d = batch_dict['spatial_features_2d']
        feature, occ_outputs = self.pyramid_backbone.forward_single(spatial_features_2d)

        return feature









