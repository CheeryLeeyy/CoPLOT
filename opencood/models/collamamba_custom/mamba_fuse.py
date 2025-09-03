import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from opencood.models.collamamba_custom.visiom_mamba import CrossMamba


class MambaFusion(nn.Module):
    def __init__(self, args):
        super(MambaFusion, self).__init__()

        self.feature_dim = args["feature_dim"]
        self.num_swap_mamba = args["num_swap_mamba"]
        self.num_cross_mamba = args["num_cross_mamba"]
        self.L = args["max_cav"]
        # self.h, self.w = args['hw']

        self.cross_mamba_blocks = nn.ModuleList([CrossMamba(self.feature_dim) for _ in range(self.num_cross_mamba)])

    def regroup(self, x, record_len):
        cum_sum_len = torch.cumsum(record_len, dim=0)
        split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
        return split_x

    def forward(self, x, record_len):
        B = len(record_len)

        # split_x: [(L1, H, W, C), (L2, H, W, C), ...]
        batch_node_features = self.regroup(x, record_len)

        x_fused = []
        for b in range(B):
            batch_features = batch_node_features[b]
            num_view = record_len[b]
            x1 = batch_features[0].unsqueeze(0)  # ego
            for l in range(num_view - 1):
                x2 = batch_features[l + 1].unsqueeze(0)
                for layer in self.cross_mamba_blocks:
                    x1 = layer(x1, x2)

            x_fused.append(x1)

        x_fused = torch.cat(x_fused, dim=0)
        return x_fused, {}

class MambaHistoryFusion(nn.Module):
    def __init__(self, args):
        super(MambaHistoryFusion, self).__init__()

        self.feature_dim = args["feature_dim"]
        self.num_history_mamba = args["num_history_mamba"]

        self.layers = nn.ModuleList([CrossMamba(self.feature_dim) for _ in range(self.num_history_mamba)])

    def regroup(self, x, record_len):
        cum_sum_len = torch.cumsum(record_len, dim=0)
        split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
        return split_x

    def forward(self, x, x_his):
        for layer in self.layers:
            x = layer(x, x_his)
        return x


class MambaHistoryFusionNeb(nn.Module):
    def __init__(self, args):
        super(MambaHistoryFusionNeb, self).__init__()

        self.feature_dim = args["feature_dim"]
        self.num_history_mamba = args["num_history_mamba"]

        self.layers = nn.ModuleList([CrossMamba(self.feature_dim) for _ in range(self.num_history_mamba)])

    def regroup(self, x, record_len):
        cum_sum_len = torch.cumsum(record_len, dim=0)
        split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
        return split_x

    def forward(self, x, neb_x_his):
        ego_x = x[:1, ...]
        neb_x = x[1:, ...]
        for layer in self.layers:
            neb_x = layer(neb_x, neb_x_his)
        x = torch.stack([ego_x, neb_x], dim=0)
        return x
