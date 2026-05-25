# Copyright (c) OpenMMLab. All rights reserved.
import warnings

import torch

from ..builder import DETECTORS, build_backbone, build_head, build_neck
from .my_base import MyBaseDetector

import torch.nn.functional as F
from mmdet.core import bbox2roi


@DETECTORS.register_module()
class MyTwoStageDetector(MyBaseDetector):
    """Base class for two-stage detectors.

    Two-stage detectors typically consisting of a region proposal network and a
    task-specific regression head.
    """

    def __init__(self,
                 backbone,
                 neck=None,
                 rpn_head=None,
                 roi_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(MyTwoStageDetector, self).__init__(init_cfg)
        if pretrained:
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            backbone.pretrained = pretrained
        self.backbone = build_backbone(backbone)

        if neck is not None:
            self.neck = build_neck(neck)

        if rpn_head is not None:
            rpn_train_cfg = train_cfg.rpn if train_cfg is not None else None
            rpn_head_ = rpn_head.copy()
            rpn_head_.update(train_cfg=rpn_train_cfg, test_cfg=test_cfg.rpn)
            self.rpn_head = build_head(rpn_head_)

        if roi_head is not None:
            # update train and test cfg here for now
            # TODO: refactor assigner & sampler
            rcnn_train_cfg = train_cfg.rcnn if train_cfg is not None else None
            roi_head.update(train_cfg=rcnn_train_cfg)
            roi_head.update(test_cfg=test_cfg.rcnn)
            roi_head.pretrained = pretrained
            self.roi_head = build_head(roi_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    @property
    def with_rpn(self):
        """bool: whether the detector has RPN"""
        return hasattr(self, 'rpn_head') and self.rpn_head is not None

    @property
    def with_roi_head(self):
        """bool: whether the detector has a RoI head"""
        return hasattr(self, 'roi_head') and self.roi_head is not None

    def extract_feat(self, img):
        """Directly extract features from the backbone+neck."""
        x = self.backbone(img)
        if self.with_neck:
            x = self.neck(x)
        return x

    def forward_dummy(self, img):
        """Used for computing network flops.

        See `mmdetection/tools/analysis_tools/get_flops.py`
        """
        outs = ()
        # backbone
        x = self.extract_feat(img)
        # rpn
        if self.with_rpn:
            rpn_outs = self.rpn_head(x)
            outs = outs + (rpn_outs, )
        proposals = torch.randn(1000, 4).to(img.device)
        # roi_head
        roi_outs = self.roi_head.forward_dummy(x, proposals)
        outs = outs + (roi_outs, )
        return outs

    def forward_train(self,
                      img,
                      img_metas,
                      gt_bboxes,
                      gt_labels,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      proposals=None,
                      **kwargs):
        """
        Args:
            img (Tensor): of shape (N, C, H, W) encoding input images.
                Typically these should be mean centered and std scaled.

            img_metas (list[dict]): list of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmdet/datasets/pipelines/formatting.py:Collect`.

            gt_bboxes (list[Tensor]): Ground truth bboxes for each image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.

            gt_labels (list[Tensor]): class indices corresponding to each box

            gt_bboxes_ignore (None | list[Tensor]): specify which bounding
                boxes can be ignored when computing the loss.

            gt_masks (None | Tensor) : true segmentation masks for each box
                used if the architecture supports a segmentation task.

            proposals : override rpn proposals with custom proposals. Use when
                `with_rpn` is False.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        x = self.extract_feat(img)

        losses = dict()

        # RPN forward and loss
        if self.with_rpn:
            proposal_cfg = self.train_cfg.get('rpn_proposal',
                                              self.test_cfg.rpn)
            rpn_losses, proposal_list = self.rpn_head.forward_train(
                x,
                img_metas,
                gt_bboxes,
                gt_labels=None,
                gt_bboxes_ignore=gt_bboxes_ignore,
                proposal_cfg=proposal_cfg,
                **kwargs)
            losses.update(rpn_losses)
        else:
            proposal_list = proposals

        roi_losses = self.roi_head.forward_train(x, img_metas, proposal_list,
                                                 gt_bboxes, gt_labels,
                                                 gt_bboxes_ignore, gt_masks,
                                                 **kwargs)
        losses.update(roi_losses)

        return losses

    async def async_simple_test(self,
                                img,
                                img_meta,
                                proposals=None,
                                rescale=False):
        """Async test without augmentation."""
        assert self.with_bbox, 'Bbox head must be implemented.'
        x = self.extract_feat(img)

        if proposals is None:
            proposal_list = await self.rpn_head.async_simple_test_rpn(
                x, img_meta)
        else:
            proposal_list = proposals

        return await self.roi_head.async_simple_test(
            x, proposal_list, img_meta, rescale=rescale)

    def simple_test(self, img, img_metas, proposals=None, rescale=False):
        """Test without augmentation."""

        assert self.with_bbox, 'Bbox head must be implemented.'
        x = self.extract_feat(img)
        if proposals is None:
            proposal_list = self.rpn_head.simple_test_rpn(x, img_metas)
        else:
            proposal_list = proposals

        return self.roi_head.simple_test(
            x, proposal_list, img_metas, rescale=rescale)

    def aug_test(self, imgs, img_metas, rescale=False):
        """Test with augmentations.

        If rescale is False, then returned bboxes and masks will fit the scale
        of imgs[0].
        """
        x = self.extract_feats(imgs)
        proposal_list = self.rpn_head.aug_test_rpn(x, img_metas)
        return self.roi_head.aug_test(
            x, proposal_list, img_metas, rescale=rescale)

    def onnx_export(self, img, img_metas):

        img_shape = torch._shape_as_tensor(img)[2:]
        img_metas[0]['img_shape_for_onnx'] = img_shape
        x = self.extract_feat(img)
        proposals = self.rpn_head.onnx_export(x, img_metas)
        if hasattr(self.roi_head, 'onnx_export'):
            return self.roi_head.onnx_export(x, proposals, img_metas)
        else:
            raise NotImplementedError(
                f'{self.__class__.__name__} can not '
                f'be exported to ONNX. Please refer to the '
                f'list of supported models,'
                f'https://mmdetection.readthedocs.io/en/latest/tutorials/pytorch2onnx.html#list-of-supported-models-exportable-to-onnx'  # noqa E501
            )

    
    ######################################################## 新增 ########################################################
    def inference_feature(self, imgs, img_metas, **kwargs):
        for var, name in [(imgs, 'imgs'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError(f'{name} must be a list, but got {type(var)}')

        num_augs = len(imgs)
        if num_augs != len(img_metas):
            raise ValueError(f'num of augmentations ({len(imgs)}) '
                             f'!= num of image meta ({len(img_metas)})')

        for img, img_meta in zip(imgs, img_metas):
            batch_size = len(img_meta)
            for img_id in range(batch_size):
                img_meta[img_id]['batch_input_shape'] = tuple(img.size()[-2:])

        if num_augs == 1:
            if 'proposals' in kwargs:
                kwargs['proposals'] = kwargs['proposals'][0]
            return self.inference_feature_core(imgs[0], img_metas[0], **kwargs)
        
    def inference_feature_core(self, img, img_metas, proposals=None, rescale=False):
        assert self.with_bbox, 'Bbox head must be implemented.'
        x = self.extract_feat(img)
        return x


    def inference_head(self, x, imgs, img_metas, **kwargs):
        for var, name in [(imgs, 'imgs'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError(f'{name} must be a list, but got {type(var)}')

        num_augs = len(imgs)
        if num_augs != len(img_metas):
            raise ValueError(f'num of augmentations ({len(imgs)}) '
                             f'!= num of image meta ({len(img_metas)})')

        for img, img_meta in zip(imgs, img_metas):
            batch_size = len(img_meta)
            for img_id in range(batch_size):
                img_meta[img_id]['batch_input_shape'] = tuple(img.size()[-2:])

        if num_augs == 1:
            if 'proposals' in kwargs:
                kwargs['proposals'] = kwargs['proposals'][0]
            return self.inference_head_core(x, imgs[0], img_metas[0], **kwargs)
        
    def inference_head_core(self, x, img, img_metas, proposals=None, rescale=False):
        """Test without augmentation."""
        assert self.with_bbox, 'Bbox head must be implemented.'

        # get origin input shape to onnx dynamic input shape
        if torch.onnx.is_in_onnx_export():
            img_shape = torch._shape_as_tensor(img)[2:]
            img_metas[0]['img_shape_for_onnx'] = img_shape

        if proposals is None:
            proposal_list = self.rpn_head.simple_test_rpn(x, img_metas)
        else:
            proposal_list = proposals

        return self.roi_head.simple_test(
            x, proposal_list, img_metas, rescale=rescale)

    

    def train_jnd_pred_head(
        self, x_clean, x_noisy, imgs, img_metas, rescale=False, T=1.0,
        lambda_cfg=None, topk_proposals=None):
        """
        x_clean/x_noisy: FPN输出list[P3..]，与 self.neck 的输出对齐
        imgs / img_metas: 与 inference_head 保持一致的列表风格（外层已做了形状填充）
        rescale: 传给 simple_test 用
        T: 蒸馏温度
        lambda_cfg: 各损失权重 dict，缺省则取默认值
        topk_proposals: 可选，对每图仅取前K个proposal用于蒸馏ROI以节省显存
        """
                
            # ---- helpers ----
        def _rpn_two_class_probs(logits):
            """把 RPN 的 1-logit/anchor 映射成两类概率 [bg, fg]，返回 [N, A, 2, H, W]"""
            N, C, H, W = logits.shape          # C = A * 1
            A = C                               
            l = logits.view(N, A, 1, H, W)     # [N,A,1,H,W]
            p_fg = l.sigmoid()
            p_bg = 1.0 - p_fg
            return torch.cat([p_bg, p_fg], dim=2)  # [N,A,2,H,W]

        def _kl_div_logits(student, teacher, T=1.0):
            # student/teacher: [..., C]
            return F.kl_div(
                F.log_softmax(student / T, dim=-1),
                F.softmax(teacher / T, dim=-1).detach(),
                reduction='batchmean'
            ) * (T * T)

        # ---- weights ----
        if lambda_cfg is None:
            lambda_cfg = dict(rpn_cls=1.0, rpn_reg=1.0, roi_cls=1.0, roi_reg=1.0, mask=1.0)

        # ---- batch/meta 约定：与你的 inference_* 保持一致 ----
        assert isinstance(imgs, list) and len(imgs) == 1
        assert isinstance(img_metas, list) and len(img_metas) == 1
        meta_list = img_metas[0]  # 这是一个长度为 batch 的 list[dict]

        # ---------- Teacher（干净） ----------
        with torch.no_grad():
            # RPN logits（list over FPN levels）
            rpn_cls_c, rpn_reg_c = self.rpn_head(x_clean)

            # proposals（注意传入整个 batch 的 meta_list）
            proposal_list = self.rpn_head.get_bboxes(
                rpn_cls_c, rpn_reg_c, img_metas=meta_list,
                cfg=self.test_cfg.rpn, rescale=False)

            # 选 Top-K（按每张图的 score 截断）
            if topk_proposals is not None:
                new_prop = []
                for props in proposal_list:             # props: [num, 5] (x1,y1,x2,y2,score)
                    if props.size(0) > topk_proposals:
                        scores = props[:, -1]
                        k = min(topk_proposals, scores.numel())
                        idx = scores.topk(k).indices
                        new_prop.append(props[idx])
                    else:
                        new_prop.append(props)
                proposal_list = new_prop

            # ROI 预 logits
            rois = bbox2roi(proposal_list)              # (sum_R, 5)
            if rois.numel() == 0:
                # 可能极端情况下无 proposals：返回 0 loss，避免 NaN
                return dict(
                    loss_rpn_cls=torch.zeros([], device=x_clean[0].device),
                    loss_rpn_reg=torch.zeros([], device=x_clean[0].device),
                    loss_roi_cls=torch.zeros([], device=x_clean[0].device),
                    loss_roi_reg=torch.zeros([], device=x_clean[0].device),
                )

            bbox_feats_c = self.roi_head.bbox_roi_extractor(x_clean, rois)
            cls_c, reg_c = self.roi_head.bbox_head(bbox_feats_c)   # [R,C], [R,4] or [R,C*4]

            have_mask = getattr(self.roi_head, 'with_mask', False)
            if have_mask:
                mask_feats_c = self.roi_head.mask_roi_extractor(x_clean, rois)
                mask_logits_c = self.roi_head.mask_head(mask_feats_c)  # [R,num_classes,14,14] (通常)

        # ---------- Student（加噪，仅回传到 JND） ----------
        rpn_cls_n, rpn_reg_n = self.rpn_head(x_noisy)
        bbox_feats_n = self.roi_head.bbox_roi_extractor(x_noisy, rois)
        cls_n, reg_n = self.roi_head.bbox_head(bbox_feats_n)
        if have_mask:
            mask_feats_n = self.roi_head.mask_roi_extractor(x_noisy, rois)
            mask_logits_n = self.roi_head.mask_head(mask_feats_n)

        # ---------- 损失：RPN ----------
        loss_rpn_cls = 0.0
        loss_rpn_reg = 0.0
        for lc, ln, rc, rn in zip(rpn_cls_c, rpn_cls_n, rpn_reg_c, rpn_reg_n):
            # 分类一致性（把 1-logit/anchor 映射到 2 类概率，再做 KL）
            pc = _rpn_two_class_probs(lc.float())   # [N,A,2,H,W]
            pn = _rpn_two_class_probs(ln.float())   # [N,A,2,H,W]
            pc_f = pc.permute(0,1,3,4,2).reshape(-1, 2)
            pn_f = pn.permute(0,1,3,4,2).reshape(-1, 2)
            loss_rpn_cls += _kl_div_logits(pn_f, pc_f, T=T)

            # 回归一致性（SmoothL1 到 teacher）
            loss_rpn_reg += F.smooth_l1_loss(rn, rc.detach(), reduction='mean')

        loss_rpn_cls /= len(rpn_cls_c)
        loss_rpn_reg /= len(rpn_cls_c)

        # ---------- 损失：ROI ----------
        loss_roi_cls = _kl_div_logits(cls_n.float(), cls_c.float().detach(), T=T)
        loss_roi_reg = F.smooth_l1_loss(reg_n, reg_c.detach(), reduction='mean')

        losses = dict(
            loss_rpn_cls = lambda_cfg.get('rpn_cls', 1.0) * loss_rpn_cls,
            loss_rpn_reg = lambda_cfg.get('rpn_reg', 1.0) * loss_rpn_reg,
            loss_roi_cls = lambda_cfg.get('roi_cls', 1.0) * loss_roi_cls,
            loss_roi_reg = lambda_cfg.get('roi_reg', 1.0) * loss_roi_reg,
        )
        if have_mask:
            loss_mask = F.mse_loss(mask_logits_n, mask_logits_c.detach(), reduction='mean')
            losses['loss_mask'] = lambda_cfg.get('mask', 1.0) * loss_mask

        return losses
