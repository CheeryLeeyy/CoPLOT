# -*- coding: utf-8 -*-
# Author: Yifan Lu <yifan_lu@sjtu.edu.cn>
# License: TDG-Attribution-NonCommercial-NoDistrib

import torch
import torch.nn as nn
import torch.nn.functional as F
from opencood.loss.point_pillar_loss import PointPillarLoss
from opencood.loss.point_pillar_pyramid_loss import PointPillarPyramidLoss
from opencood.models.sub_modules.torch_transformation_utils import get_transformation_matrix
from opencood.pcdet_utils.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_gpu




class SigmoidFocalClassificationLoss(nn.Module):
    """
    Sigmoid focal cross entropy loss.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        """
        Args:
            gamma: Weighting parameter to balance loss for hard and easy examples.
            alpha: Weighting parameter to balance loss for positive and negative examples.
        """
        super(SigmoidFocalClassificationLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    @staticmethod
    def sigmoid_cross_entropy_with_logits(input: torch.Tensor, target: torch.Tensor):
        """ PyTorch Implementation for tf.nn.sigmoid_cross_entropy_with_logits:
            max(x, 0) - x * z + log(1 + exp(-abs(x))) in
            https://www.tensorflow.org/api_docs/python/tf/nn/sigmoid_cross_entropy_with_logits

        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets

        Returns:
            loss: (B, #anchors, #classes) float tensor.
                Sigmoid cross entropy loss without reduction
        """
        loss = torch.clamp(input, min=0) - input * target + \
               torch.log1p(torch.exp(-torch.abs(input)))
        return loss

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor):
        """
        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets
            weights: (B, #anchors) float tensor.
                Anchor-wise weights.

        Returns:
            weighted_loss: (B, #anchors, #classes) float tensor after weighting.
        """
        pred_sigmoid = torch.sigmoid(input)
        alpha_weight = target * self.alpha + (1 - target) * (1 - self.alpha)
        pt = target * (1.0 - pred_sigmoid) + (1.0 - target) * pred_sigmoid
        focal_weight = alpha_weight * torch.pow(pt, self.gamma)

        bce_loss = self.sigmoid_cross_entropy_with_logits(input, target)

        loss = focal_weight * bce_loss

        # if weights.shape.__len__() == 2 or  (weights.shape.__len__() == 1 and target.shape.__len__() == 2):
        #     weights = weights.unsqueeze(-1)

        assert weights.shape.__len__() == loss.shape.__len__()

        return loss * weights





class CoPLOTLoss(PointPillarPyramidLoss):
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self.semantic_fg_weight = args.get("semantic_fg_weight", 0)
        self.pos_weight = args.get("pos_cls_weight", 2.0)

        self.align_weight = args.get("align_weight", 10.0)

        self.focal_loss = SigmoidFocalClassificationLoss()


    def forward(self, output_dict, target_dict, suffix="", val=False):
        if val:
            total_loss = PointPillarLoss.forward(self, output_dict, target_dict, suffix)
            return total_loss

        total_loss = 0
        if 'pyramid' in output_dict:
            if 'semantic' in output_dict['pyramid']:
                if suffix=="":      ##  目标检测相关 只监督全局 不监督单车
                    total_loss = super().forward_single(output_dict, target_dict, suffix)
            else:
                total_loss = super().forward(output_dict, target_dict, suffix)
        else:
            total_loss = PointPillarLoss.forward(output_dict, target_dict, suffix)

        if f"semantic_outputs{suffix}" in output_dict:
            semantic_loss = self.calc_semantic_loss(output_dict[f"semantic_outputs{suffix}"], target_dict, suffix)
            total_loss += semantic_loss
            self.loss_dict.update({
                'semantic_loss': semantic_loss.item(),
            })


        if f"align_outputs{suffix}" in output_dict:
            align_loss = self.calc_align_loss(output_dict[f"align_outputs{suffix}"]) * self.align_weight
            total_loss += align_loss
            self.loss_dict.update({
                'align_loss': align_loss.item(),
            })

        self.loss_dict.update({
            'total_loss': total_loss.item()
        })

        return total_loss

    def calc_semantic_loss(self, output_dict, target_dict, suffix=""):
        total_loss = 0

        batch_size = target_dict['pos_equal_one'].shape[0]
        gt_boxes = target_dict[f"object_bbx_center{suffix}"]
        gt_mask = target_dict[f"object_bbx_mask{suffix}"].bool()

        outputs = output_dict["outputs"]
        grid_size = output_dict["args"]["grid_size"]
        lidar_range = output_dict["args"]["lidar_range"]
        range_min = lidar_range[:3]  # [x_min, y_min, z_min]
        range_max = lidar_range[3:]  # [x_max, y_max, z_max]
        range_sizes = range_max - range_min  # [Δx, Δy, Δz]

        gt_boxes = gt_boxes[..., [0, 1, 2, 5, 4, 3, 6]] # hwl -> dx dy dz
        centers = gt_boxes[..., :3]  # [B, N, 3]
        dims = gt_boxes[..., 3:6] + 0.3 # [B, N, 3]
        heads = gt_boxes[..., 6:]  # [B, N, 1]

        # 归一化 → 映射到网格
        # (centers - range_min) / range_sizes   张量广播：range_min/range_sizes 会自动对齐到 [...,3]
        centers_norm = (centers - range_min) / range_sizes  # [B, N, 3] in [0,1]
        centers_bev = centers_norm * grid_size  # [B, N, 3] in [0..G]

        dims_grid = (dims / range_sizes) * grid_size  # [B, N, 3]

        # 拼回 [BxN×(xg,yg,zg, dxg,dyg,dzg, θ)]
        gt_boxes_grid = torch.cat([centers_bev, dims_grid, heads], dim=-1).float()  # [B, N, 7]

        grid_coord = None
        group_idx = None

        for k in outputs.keys():
            semantic_output = outputs[k]
            # if grid_coord is None:
            grid_coord = semantic_output["grid_coord"].float()      # [N, 3]
            batch = semantic_output["batch"]        # [N]
            group_idx = torch.empty_like(batch).int()
            B = int(batch.max()) + 1
            assert batch_size == B, f"[{batch_size=}] != [{B=}]"
            for b in range(B):
                mask = (batch == b)
                if not mask.any():
                    continue

                batch_coord = grid_coord[mask]

                gt_boxes = gt_boxes_grid[b]
                _mask = gt_mask[b]
                gt_boxes = gt_boxes[_mask]

                box_idxs_of_pts = points_in_boxes_gpu(batch_coord.unsqueeze(0), gt_boxes.unsqueeze(0))
                # // params boxes: (B, N, 7) [x, y, z, dx, dy, dz, heading] (x, y, z) is the box center
                group_idx[mask] = box_idxs_of_pts.squeeze(0)
                # box_fg_flag = (box_idxs_of_pts >= 0)
                # ...

            fg_gt = (group_idx >= 0).int().view(-1, 1) # [N]     #
            # weights = torch.ones_like(fg_gt)
            # total_loss += self.focal_loss(semantic_output["fg_score"], fg_gt.view(-1, 1), weights).sum() / fg_gt.shape[0] * 10.0

            positives = (fg_gt == 1)  # BoolTensor [N,1]
            negatives = (fg_gt == 0)  # BoolTensor [N,1]

            # print(f"{positives.sum()=}, {negatives.sum()=}")

            weights = positives.float() * self.pos_weight + negatives.float() * 1.0  # [N,1]

            # 计算每帧正样本数
            pos_norm = positives.sum(dim=0, keepdim=True).float()  # [1,1]
            # 防止除零
            pos_norm = torch.clamp(pos_norm, min=1.0)
            weights = weights / pos_norm  # [N, 1]

            cls_preds = semantic_output["fg_score"].view(-1, 1)  # [N, 1]

            loss = self.focal_loss(cls_preds, fg_gt, weights)  # [N, 1]
            total_loss += loss.sum() / batch_size * self.semantic_fg_weight      # scalar


            if 'fg_score_2d' in semantic_output.keys() and semantic_output['fg_score_2d'] is not None:
                fg_score_2d = semantic_output['fg_score_2d'].permute(0, 2, 3, 1)
                positives = target_dict['pos_equal_one']
                negatives = target_dict['neg_equal_one']
                occ_positives = torch.logical_or(positives[..., 0], positives[..., 1]).unsqueeze(-1).float()  # [b 100 352 1]
                occ_negatives = torch.logical_and(negatives[..., 0], negatives[..., 1]).unsqueeze(-1).float()  # [b 100 352 1]

                pred_H, pred_W = fg_score_2d.shape[1], fg_score_2d.shape[2]
                gt_H, gt_W = positives.shape[1], positives.shape[2]
                if pred_H != gt_H or pred_W != gt_W:
                    occ_positives = F.interpolate(occ_positives.permute(0, 3, 1, 2), size=(pred_H, pred_W), mode='bilinear', align_corners=False).permute(0, 2, 3, 1).int()
                    occ_negatives = F.interpolate(occ_negatives.permute(0, 3, 1, 2), size=(pred_H, pred_W), mode='bilinear', align_corners=False).permute(0, 2, 3, 1).int()

                occ_positives = occ_positives.view(batch_size, -1, 1)
                occ_negatives = occ_negatives.view(batch_size, -1, 1)
                pos_norm = occ_positives.sum(1, keepdim=True).float()

                occ_preds = fg_score_2d.view(batch_size, -1, 1)
                occ_gt = occ_positives

                occ_weights = occ_positives * self.pos_weight + occ_negatives * 1.0
                occ_weights /= torch.clamp(pos_norm, min=1.0)
                occ_loss = self.focal_loss(occ_preds, occ_gt, occ_weights)
                total_loss += occ_loss.sum() / batch_size * self.semantic_fg_weight


        return total_loss


    def calc_align_loss(self, align_outputs):
        offset_pred = align_outputs["pred"]

        # print(offset_pred.tolist())
        offset_pred = offset_pred * align_outputs["voxel_size"][:2]

        neb_idx = align_outputs["neb_idx"]

        offset_loss = 0


        if len(neb_idx) > 0:
            offsets = align_outputs['lidar_pose'] - align_outputs['lidar_pose_clean']
            offsets = offsets[:, :2]

            ### offset{neb->ego} = (neb_noise - neb_true) + (ego_true - ego_noise)
            ###                  = (neb_noise - neb_true) - (ego_noise - ego_true)
            ###                  = neb{noise->ego} - ego{noise->ego}

            diffs = []
            start = 0
            for cnt in align_outputs["record_len"].tolist():
                # slice out this batch's offsets
                batch_off = offsets[start:start + cnt]  # [cnt,2]
                # assume first is ego, rest are neb
                ego_off = batch_off[0]  # [2]
                neb_off = batch_off[1:]  # [cnt-1,2]
                # compute neb - ego
                diffs.append(0 * batch_off[0].unsqueeze(0))
                if cnt > 1:  # has at least 1 neb
                    diffs.append(neb_off - ego_off)  # [cnt-1,2]
                start += cnt

            neb_offset_gt = torch.cat(diffs, dim=0)[neb_idx]
            offset_loss += torch.nn.functional.mse_loss(offset_pred, neb_offset_gt)

        return offset_loss




    def logging(self, epoch, batch_id, batch_len, writer=None, suffix=""):
        """
        Print out  the loss function for current iteration.

        Parameters
        ----------
        epoch : int
            Current epoch for training.
        batch_id : int
            The current batch.
        batch_len : int
            Total batch length in one iteration of training,
        writer : SummaryWriter
            Used to visualize on tensorboard
        """
        total_loss = self.loss_dict.get('total_loss', 0)
        reg_loss = self.loss_dict.get('reg_loss', 0)
        cls_loss = self.loss_dict.get('cls_loss', 0)
        dir_loss = self.loss_dict.get('dir_loss', 0)
        iou_loss = self.loss_dict.get('iou_loss', 0)
        pyramid_loss = self.loss_dict.get('pyramid_loss', 0)
        semantic_loss = self.loss_dict.get('semantic_loss', 0)
        align_loss = self.loss_dict.get('align_loss', 0)
        self.loss_dict = {}

        print("[epoch %d][%d/%d]%s || Loss: %.4f || Conf Loss: %.4f"
              " || Loc Loss: %.4f || Dir Loss: %.4f || IoU Loss: %.4f || Pyramid Loss: %.4f || Semantic Loss: %.4f || Extra Loss: %.4f" % (
                  epoch, batch_id + 1, batch_len, suffix,
                  total_loss, cls_loss, reg_loss, dir_loss, iou_loss, pyramid_loss, semantic_loss, align_loss))

        if not writer is None:
            writer.add_scalar('Regression_loss' + suffix, reg_loss,
                              epoch * batch_len + batch_id)
            writer.add_scalar('Confidence_loss' + suffix, cls_loss,
                              epoch * batch_len + batch_id)
            writer.add_scalar('Dir_loss' + suffix, dir_loss,
                              epoch * batch_len + batch_id)
            writer.add_scalar('Iou_loss' + suffix, iou_loss,
                              epoch * batch_len + batch_id)
            writer.add_scalar('Pyramid_loss' + suffix, pyramid_loss,
                              epoch * batch_len + batch_id)
            writer.add_scalar('Semantic_loss' + suffix, semantic_loss,
                              epoch * batch_len + batch_id)
            writer.add_scalar('align_loss' + suffix, align_loss,
                              epoch * batch_len + batch_id)
