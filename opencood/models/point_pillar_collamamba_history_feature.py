import torch
import torch.nn as nn

from opencood.models.collamamba_custom.mamba_fuse import MambaFusion, MambaHistoryFusion
from opencood.models.collamamba_custom.visiom_mamba import VSSBackbone, HistoryEncoder
# from opencood.models.sub_modules.naive_compress import NaiveCompressorSeq
from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from collections import deque

from opencood.models.sub_modules.torch_transformation_utils import warp_affine_simple
from opencood.utils.transformation_utils import normalize_pairwise_tfm


class PointPillarCollaMambaHistoryFeature(nn.Module):
    def __init__(self, args):
        super(PointPillarCollaMambaHistoryFeature, self).__init__()
        print("=-"*100)
        print(self)
        # Pillar VFE
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])

        self.voxel_size = args['voxel_size']

        self.affine = False
        if 'wrapp_affine' in args.keys():
            self.affine = args['wrapp_affine']

        # self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)

        # self.vss_backbone = VSSMEncoder(patch_size=4, in_chans=64, img_size=(self.scatter.ny, self.scatter.nx))
        args['mamba_backbone']['hw'] = [self.scatter.ny, self.scatter.nx]
        self.vss_backbone = VSSBackbone(args['mamba_backbone'])


        # Used to down-sample the feature map for efficient computation

        if 'compression' in args.keys():
            self.compression = True
            # self.naive_compressor = NaiveCompressor(256, args['compression'])
            self.naive_compressor_seq = NaiveCompressorSeq(768, args['compression'])
        else:
            self.compression = False

        # self.fusion_net = Where2comm(args['where2comm_fusion'])
        # self.multi_scale = args['where2comm_fusion']['multi_scale']
        ratio = args['mamba_backbone']['patch_size'] * 2 ** (len(args['mamba_backbone']['encoder']['depths'])-1)
        args['mamba_fusion']['hw'] = [self.scatter.ny // ratio, self.scatter.nx // ratio]
        self.fusion_net = MambaFusion(args['mamba_fusion'])



        self.history_trajectory = deque(maxlen=args['trajectory_encoder']['max_len'])
        self.history_encoder = HistoryEncoder(args['trajectory_encoder'])
        self.history_fusion_net = MambaHistoryFusion(args['mamba_fusion'])


        self.cls_head = nn.Conv2d(args['head_dim'], args['anchor_number'], kernel_size=1)
        self.reg_head = nn.Conv2d(args['head_dim'], 7 * args['anchor_number'], kernel_size=1)

        if 'dir_args' in args.keys():
            self.use_dir = True
            self.dir_head = nn.Conv2d(args['head_dim'], args['dir_args']['num_bins'] * args['anchor_number'], kernel_size=1)  # BIN_NUM = 2


        print(args['backbone_fix'])
        if args['backbone_fix']:
            self.backbone_fix()
            print("=+"*100)
            print("backbone_fix")

        if "enc_dec_fix" in args.keys() and args["enc_dec_fix"]:
            self.enc_dec_fix()
            print("=+" * 100)
            print("enc_dec_fix")

    def enc_dec_fix(self):
        for p in self.pillar_vfe.parameters():
            p.requires_grad = False

        for p in self.scatter.parameters():
            p.requires_grad = False

        for p in self.vss_backbone.parameters():
            p.requires_grad = False

        for p in self.fusion_net.parameters():
            p.requires_grad = False

        for p in self.cls_head.parameters():
            p.requires_grad = False
        for p in self.reg_head.parameters():
            p.requires_grad = False
        if self.use_dir:
            for p in self.dir_head.parameters():
                p.requires_grad = False

    def backbone_fix(self):
        """
        Fix the parameters of backbone during finetune on timedelay.
        """

        for p in self.pillar_vfe.parameters():
            p.requires_grad = False

        for p in self.scatter.parameters():
            p.requires_grad = False

        # for p in self.vss_backbone.parameters():
        #     p.requires_grad = False
        #
        # if self.compression:
        #     for p in self.naive_compressor.parameters():
        #         p.requires_grad = False
        # if self.shrink_flag:
        #     for p in self.shrink_conv.parameters():
        #         p.requires_grad = False

        for p in self.cls_head.parameters():
            p.requires_grad = False
        for p in self.reg_head.parameters():
            p.requires_grad = False

        if self.use_dir:
            for p in self.dir_head.parameters():
                p.requires_grad = False


    def regroup(self, x, record_len):
        cum_sum_len = torch.cumsum(record_len, dim=0)
        split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
        return split_x

    def wrapp_affine(self, batch_dict):
        # calculate pairwise affine transformation matrix
        x = batch_dict['spatial_features']
        batch_dict['spatial_features_old'] = x
        _, _, H0, W0 = batch_dict['spatial_features'].shape  # original feature map shape H0, W0
        affine_matrix = normalize_pairwise_tfm(batch_dict['pairwise_t_matrix'], H0, W0, self.voxel_size[0])
        _, C, H, W = x.shape
        record_len = batch_dict['record_len']
        B, L = affine_matrix.shape[:2]
        split_x = self.regroup(x, record_len)
        batch_node_features = split_x
        out = []
        # iterate each batch
        for b in range(B):
            N = record_len[b]
            t_matrix = affine_matrix[b][:N, :N, :, :]
            # update each node i
            i = 0 # ego
            neighbor_feature = warp_affine_simple(batch_node_features[b],
                                            t_matrix[i, :, :, :],
                                            (H, W))
            # out.append(torch.max(neighbor_feature, dim=0)[0])
            out.append(neighbor_feature)
        out = torch.cat(out, dim=0)
        batch_dict['spatial_features'] = out
        return batch_dict


    def forward(self, data_dict):
        voxel_features = data_dict['processed_lidar']['voxel_features']
        voxel_coords = data_dict['processed_lidar']['voxel_coords']
        voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
        record_len = data_dict['record_len']
        pairwise_t_matrix = data_dict['pairwise_t_matrix']  # [B, L, L, 4, 4], B batchsize, L max_cav
        timestamp_index = data_dict['timestamp'][0]['index']


        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len,
                      'pairwise_t_matrix': pairwise_t_matrix, }


        # n, 4 -> n, c
        batch_dict = self.pillar_vfe(batch_dict)
        # n, c -> N, C, H, W
        batch_dict = self.scatter(batch_dict)
        #

        # if self.affine:
        #     batch_dict = self.wrapp_affine(batch_dict)
        spatial_features = batch_dict['spatial_features']

        batch_dict = self.vss_backbone.encoder(batch_dict)

        spatial_features_seq = batch_dict['spatial_features_seq']

        spatial_features_seq_single = self.vss_backbone.decoder.single(spatial_features_seq)
        psm_single = self.cls_head(spatial_features_seq_single)
        rm_single = self.reg_head(spatial_features_seq_single)
        if self.use_dir:
            dir_single = self.dir_head(spatial_features_seq_single)


        if self.affine:
            batch_dict = self.wrapp_affine(batch_dict)
            spatial_features = batch_dict['spatial_features']
            batch_dict = self.vss_backbone.encoder(batch_dict)
            spatial_features_seq = batch_dict['spatial_features_seq']

        b = len(record_len)
        n, h, w, c = spatial_features_seq.shape
        communication_rates = c * h * w * torch.tensor(1)    # ego车不传输
        # Compressor
        if self.compression:
            # The ego feature is also compressed
            spatial_features_seq = self.naive_compressor_seq(spatial_features_seq)
            communication_rates = communication_rates / self.naive_compressor_seq.compress_raito


        fused_feature, result_dict = self.fusion_net(spatial_features_seq, record_len)

        ######################################################################################
        # 融合历史轨迹序列
        # 存入历史序列 1, 25, 88, 96
        history_features_fused = fused_feature.clone().detach()
        if timestamp_index == 0 or len(self.history_trajectory) < self.history_trajectory.maxlen:
            self.history_trajectory.clear()
            for _ in range(self.history_trajectory.maxlen):
                self.history_trajectory.append(history_features_fused.clone().detach())
            print("\n\n", "new scenario\n", "self.history_trajectory", "clear", self.history_trajectory[-1].shape, "\n\n")
        else:
            self.history_trajectory.append(history_features_fused)
            if self.history_trajectory[-1].shape != self.history_trajectory[-2].shape:
                print("\n\n", "self.history_trajectory",  "clear", self.history_trajectory[-1].shape, "\n\n")
                for _ in range(self.history_trajectory.maxlen-1):
                    self.history_trajectory.append(history_features_fused.clone().detach())

        history_features_encoded = self.history_encoder(list(self.history_trajectory))
        fused_feature = self.history_fusion_net(fused_feature, history_features_encoded)
        ######################################################################################


        batch_dict['fused_feature'] = fused_feature
        batch_dict = self.vss_backbone.decoder(batch_dict)
        decoded_feature = batch_dict['decoded_feature']



        # print('fused_feature: ', fused_feature.shape)
        psm = self.cls_head(decoded_feature)
        rm = self.reg_head(decoded_feature)

        output_dict = {'cls_preds': psm,
                       'reg_preds': rm}
        if self.use_dir:
            output_dict.update({'dir_preds': self.dir_head(decoded_feature),
                                'dir_preds_single': dir_single})

        output_dict.update(result_dict)

        output_dict.update({'cls_preds_single': psm_single,
                            'reg_preds_single': rm_single,
                            'comm_rate': communication_rates
                            })

        output_dict.update({"spatial_features": spatial_features})

        return output_dict
