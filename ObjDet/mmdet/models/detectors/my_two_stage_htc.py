import torch
import torch.nn as nn

# from mmdet.core import bbox2result, bbox2roi, build_assigner, build_sampler
from ..builder import DETECTORS, build_backbone, build_head, build_neck
from .my_base import MyBaseDetector

import torch.nn.functional as F
from mmdet.core import bbox2roi

@DETECTORS.register_module()
class MyTwoStageDetectorHTC(MyBaseDetector):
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
                 pretrained=None):
        super(MyTwoStageDetectorHTC, self).__init__()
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
            self.roi_head = build_head(roi_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.init_weights(pretrained=pretrained)

    @property
    def with_rpn(self):
        """bool: whether the detector has RPN"""
        return hasattr(self, 'rpn_head') and self.rpn_head is not None

    @property
    def with_roi_head(self):
        """bool: whether the detector has a RoI head"""
        return hasattr(self, 'roi_head') and self.roi_head is not None

    def init_weights(self, pretrained=None):
        """Initialize the weights in detector.

        Args:
            pretrained (str, optional): Path to pre-trained weights.
                Defaults to None.
        """
        super(MyTwoStageDetectorHTC, self).init_weights(pretrained)
        self.backbone.init_weights(pretrained=pretrained)
        if self.with_neck:
            if isinstance(self.neck, nn.Sequential):
                for m in self.neck:
                    m.init_weights()
            else:
                self.neck.init_weights()
        if self.with_rpn:
            self.rpn_head.init_weights()
        if self.with_roi_head:
            self.roi_head.init_weights(pretrained)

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
                proposal_cfg=proposal_cfg)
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

    def aug_test(self, imgs, img_metas, rescale=False):
        """Test with augmentations.

        If rescale is False, then returned bboxes and masks will fit the scale
        of imgs[0].
        """
        x = self.extract_feats(imgs)
        proposal_list = self.rpn_head.aug_test_rpn(x, img_metas)
        return self.roi_head.aug_test(
            x, proposal_list, img_metas, rescale=rescale)

    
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
        lambda_cfg=None, topk_proposals=None, stage_policy='avg'):
        """Task-discrepancy head used to train the JND predictor (two-stage / cascade friendly).

        This function compares the detector outputs produced from clean vs noisy *features*.
        It supports both standard RoIHeads (single bbox_head) and CascadeRoIHead
        (bbox_head / bbox_roi_extractor are ModuleList).

        Args:
            x_clean/x_noisy: list of FPN features.
            imgs/img_metas: same wrapper style as inference_head (outer list length 1).
            rescale: unused here, kept for interface compatibility.
            T: temperature for KL.
            lambda_cfg: weight dict.
            topk_proposals: keep top-k proposals per image.
            stage_policy: for cascade, how to aggregate stage losses: 'avg' or 'last'.
        """

        # ---- helpers ----
        def _rpn_two_class_probs(logits: torch.Tensor) -> torch.Tensor:
            """Map 1-logit/anchor into 2-class probs [bg, fg], return [N, A, 2, H, W]."""
            N, C, H, W = logits.shape
            A = C
            l = logits.view(N, A, 1, H, W)
            p_fg = l.sigmoid()
            p_bg = 1.0 - p_fg
            return torch.cat([p_bg, p_fg], dim=2)

        def _kl_div_logits(student: torch.Tensor, teacher: torch.Tensor, T: float = 1.0) -> torch.Tensor:
            return F.kl_div(
                F.log_softmax(student / T, dim=-1),
                F.softmax(teacher / T, dim=-1).detach(),
                reduction='batchmean'
            ) * (T * T)

        def _get_stage_module(mod, stage: int):
            """Return stage-specific module if mod is a (Module)List; otherwise return mod."""
            if isinstance(mod, (nn.ModuleList, list, tuple)):
                if len(mod) == 0:
                    return None
                stage = min(stage, len(mod) - 1)
                return mod[stage]
            return mod

        # ---- weights ----
        if lambda_cfg is None:
            lambda_cfg = dict(rpn_cls=1.0, rpn_reg=1.0, roi_cls=1.0, roi_reg=1.0, mask=1.0)

        # ---- batch/meta convention ----
        assert isinstance(imgs, list) and len(imgs) == 1
        assert isinstance(img_metas, list) and len(img_metas) == 1
        meta_list = img_metas[0]  # list[dict], length = batch

        # ---- detect cascade ----
        bbox_heads = getattr(self.roi_head, 'bbox_head', None)
        is_cascade = isinstance(bbox_heads, (nn.ModuleList, list, tuple))
        num_stages = len(bbox_heads) if is_cascade else 1
        if not is_cascade:
            bbox_heads = [bbox_heads]

        bbox_roi_extractor_all = getattr(self.roi_head, 'bbox_roi_extractor', None)
        mask_roi_extractor_all = getattr(self.roi_head, 'mask_roi_extractor', None)
        mask_head_all = getattr(self.roi_head, 'mask_head', None)
        have_mask = getattr(self.roi_head, 'with_mask', False) and (mask_roi_extractor_all is not None) and (mask_head_all is not None)

        # which stage to use for ROI/mask discrepancy
        if stage_policy == 'last':
            stage_ids = [num_stages - 1]
        else:
            stage_ids = list(range(num_stages))

        # ---------- Teacher (clean) ----------
        with torch.no_grad():
            rpn_cls_c, rpn_reg_c = self.rpn_head(x_clean)
            proposal_list = self.rpn_head.get_bboxes(
                rpn_cls_c, rpn_reg_c, img_metas=meta_list,
                cfg=self.test_cfg.rpn, rescale=False)

            if topk_proposals is not None:
                new_prop = []
                for props in proposal_list:
                    if props.size(0) > topk_proposals:
                        scores = props[:, -1]
                        k = min(int(topk_proposals), scores.numel())
                        idx = scores.topk(k).indices
                        new_prop.append(props[idx])
                    else:
                        new_prop.append(props)
                proposal_list = new_prop

            rois = bbox2roi(proposal_list)
            if rois.numel() == 0:
                dev = x_clean[0].device
                return dict(
                    loss_rpn_cls=torch.zeros([], device=dev),
                    loss_rpn_reg=torch.zeros([], device=dev),
                    loss_roi_cls=torch.zeros([], device=dev),
                    loss_roi_reg=torch.zeros([], device=dev),
                )

            cls_c_list, reg_c_list = [], []
            for s in stage_ids:
                bbox_roi_extractor = _get_stage_module(bbox_roi_extractor_all, s)
                bbox_head = _get_stage_module(bbox_heads, s)
                bbox_feats_c = bbox_roi_extractor(x_clean, rois)
                cls_c, reg_c = bbox_head(bbox_feats_c)
                cls_c_list.append(cls_c)
                reg_c_list.append(reg_c)

            if have_mask:
                ms = num_stages - 1
                mask_roi_extractor = _get_stage_module(mask_roi_extractor_all, ms)
                mask_head = _get_stage_module(mask_head_all, ms)
                mask_feats_c = mask_roi_extractor(x_clean, rois)
                mask_logits_c = mask_head(mask_feats_c)

        # ---------- Student (noisy, backprop only to JND) ----------
        rpn_cls_n, rpn_reg_n = self.rpn_head(x_noisy)

        cls_n_list, reg_n_list = [], []
        for s in stage_ids:
            bbox_roi_extractor = _get_stage_module(bbox_roi_extractor_all, s)
            bbox_head = _get_stage_module(bbox_heads, s)
            bbox_feats_n = bbox_roi_extractor(x_noisy, rois)
            cls_n, reg_n = bbox_head(bbox_feats_n)
            cls_n_list.append(cls_n)
            reg_n_list.append(reg_n)

        if have_mask:
            ms = num_stages - 1
            mask_roi_extractor = _get_stage_module(mask_roi_extractor_all, ms)
            mask_head = _get_stage_module(mask_head_all, ms)
            mask_feats_n = mask_roi_extractor(x_noisy, rois)
            mask_logits_n = mask_head(mask_feats_n)

        # ---------- Loss: RPN ----------
        loss_rpn_cls = 0.0
        loss_rpn_reg = 0.0
        for lc, ln, rc, rn in zip(rpn_cls_c, rpn_cls_n, rpn_reg_c, rpn_reg_n):
            pc = _rpn_two_class_probs(lc.float())
            pn = _rpn_two_class_probs(ln.float())
            pc_f = pc.permute(0, 1, 3, 4, 2).reshape(-1, 2)
            pn_f = pn.permute(0, 1, 3, 4, 2).reshape(-1, 2)
            loss_rpn_cls += _kl_div_logits(pn_f, pc_f, T=T)
            loss_rpn_reg += F.smooth_l1_loss(rn, rc.detach(), reduction='mean')

        loss_rpn_cls /= max(len(rpn_cls_c), 1)
        loss_rpn_reg /= max(len(rpn_cls_c), 1)

        # ---------- Loss: ROI (single or cascade) ----------
        loss_roi_cls = 0.0
        loss_roi_reg = 0.0
        for cls_n, cls_c, reg_n, reg_c in zip(cls_n_list, cls_c_list, reg_n_list, reg_c_list):
            loss_roi_cls += _kl_div_logits(cls_n.float(), cls_c.float().detach(), T=T)
            loss_roi_reg += F.smooth_l1_loss(reg_n, reg_c.detach(), reduction='mean')

        denom = max(len(cls_n_list), 1)
        loss_roi_cls /= denom
        loss_roi_reg /= denom

        losses = dict(
            loss_rpn_cls=lambda_cfg.get('rpn_cls', 1.0) * loss_rpn_cls,
            loss_rpn_reg=lambda_cfg.get('rpn_reg', 1.0) * loss_rpn_reg,
            loss_roi_cls=lambda_cfg.get('roi_cls', 1.0) * loss_roi_cls,
            loss_roi_reg=lambda_cfg.get('roi_reg', 1.0) * loss_roi_reg,
        )

        if have_mask:
            # HTC may return a list/tuple of mask logits (e.g., per-stage refinement).
            # Make the discrepancy robust to list outputs and to tuple(outputs, feats) patterns.
            def _as_logits(x):
                # unwrap common patterns
                if isinstance(x, (list, tuple)):
                    if len(x) == 0:
                        return x
                    # if it's like (logits, aux) where aux is not Tensor, take logits only
                    if torch.is_tensor(x[0]) and not all(torch.is_tensor(t) for t in x):
                        return x[0]
                    # otherwise treat as multi-stage logits
                    if all(torch.is_tensor(t) for t in x):
                        return list(x)
                return x
        
            mc = _as_logits(mask_logits_c)
            mn = _as_logits(mask_logits_n)
        
            # skip if logits missing / empty rois
            if mc is None or mn is None:
                pass
            elif torch.is_tensor(mc) and torch.is_tensor(mn):
                loss_mask = F.mse_loss(mn, mc.detach(), reduction='mean')
                losses['loss_mask'] = lambda_cfg.get('mask', 1.0) * loss_mask
            else:
                if torch.is_tensor(mc):
                    mc = [mc]
                if torch.is_tensor(mn):
                    mn = [mn]
                L = min(len(mn), len(mc))
                if L > 0:
                    loss_mask = 0.0
                    for i in range(L):
                        loss_mask = loss_mask + F.mse_loss(mn[i], mc[i].detach(), reduction='mean')
                    loss_mask = loss_mask / float(L)
                    losses['loss_mask'] = lambda_cfg.get('mask', 1.0) * loss_mask

        return losses
