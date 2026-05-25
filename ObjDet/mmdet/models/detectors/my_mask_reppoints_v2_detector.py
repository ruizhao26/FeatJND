import numpy as np

import torch

from mmdet.core import bbox2result, bbox_mapping_back, multiclass_nms, merge_aug_masks, bbox_flip
from ..builder import DETECTORS
from .single_stage import SingleStageDetector
import torch.nn.functional as F
from mmdet.models.roi_heads.mask_heads.condconv_mask_head import aligned_bilinear
import copy
from PIL import Image 
@DETECTORS.register_module()
class MyRepPointsV2MaskDetector(SingleStageDetector):

    def __init__(self,
                 backbone,
                 neck,
                 bbox_head,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 mask_inbox=False):
        self.mask_inbox = mask_inbox
        super(MyRepPointsV2MaskDetector, self).__init__(backbone, neck, bbox_head, train_cfg,
                                                test_cfg, pretrained)

    def forward_train(self,
                      img,
                      img_metas,
                      gt_bboxes,
                      gt_labels,
                      gt_bboxes_ignore=None,
                      gt_sem_map=None,
                      gt_sem_weights=None,
                      gt_masks=None):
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

            gt_masks (None | list[BitmapMasks]) : true segmentation masks for each box
                used if the architecture supports a segmentation task.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        masks = []
        for mask in gt_masks:
            mask_tensor = img.new_tensor(mask.masks)
            mask_tensor = F.pad(mask_tensor, pad=(0, img.size(-1)-mask_tensor.size(-1), 0, img.size(-2)-mask_tensor.size(-2)))
            masks.append(mask_tensor)
        x = self.extract_feat(img)
        losses = self.bbox_head.forward_train(x, img_metas, gt_bboxes,
                                              gt_labels, gt_bboxes_ignore, gt_sem_map, gt_sem_weights, masks)
        return losses
        
    def merge_aug_results(self, aug_bboxes, aug_scores, img_metas):
        """Merge augmented detection bboxes and scores.

        Args:
            aug_bboxes (list[Tensor]): shape (n, 4*#class)
            aug_scores (list[Tensor] or None): shape (n, #class)
            img_shapes (list[Tensor]): shape (3, ).

        Returns:
            tuple: (bboxes, scores)
        """
        recovered_bboxes = []
        for bboxes, img_info in zip(aug_bboxes, img_metas):
            img_shape = img_info[0]['img_shape']
            scale_factor = img_info[0]['scale_factor']
            flip = img_info[0]['flip']
            flip_direction = img_info[0]['flip_direction']
            bboxes = bbox_mapping_back(bboxes, img_shape, scale_factor, flip,
                                       flip_direction)
            recovered_bboxes.append(bboxes)
        bboxes = torch.cat(recovered_bboxes, dim=0)
            
        if aug_scores is None:
            return bboxes
        else:
            scores = torch.cat(aug_scores, dim=0)
            return bboxes, scores

    def mask2result(self, x, det_labels, inst_inds, img_meta, det_bboxes, pred_instances=None, rescale=True, return_score=False):
        resized_im_h, resized_im_w = img_meta['img_shape'][:2]
        ori_h, ori_w = img_meta['ori_shape'][:2]
        if pred_instances is not None:
            pred_instances = pred_instances[inst_inds]
        else:
            pred_instances = self.bbox_head.pred_instances[inst_inds]

        scale_factor = img_meta['scale_factor'] if rescale else [1, 1, 1, 1]
        pred_instances.boxsz = torch.stack((det_bboxes[:, 2] * scale_factor[2] - det_bboxes[:, 0] * scale_factor[0],
            det_bboxes[:, 3] * scale_factor[3] - det_bboxes[:, 1] * scale_factor[1]), axis=-1)
        mask_logits = self.bbox_head.mask_head(x, pred_instances)
        if len(pred_instances) > 0:
            mask_logits = aligned_bilinear(mask_logits, self.bbox_head.mask_head.head.mask_out_stride)
            mask_logits = mask_logits[:, :, :resized_im_h, :resized_im_w]
            mask_logits = F.interpolate(
                mask_logits,
                size=(ori_h, ori_w),
                mode="bilinear", align_corners=False
            ).squeeze(1)
            mask_pred = (mask_logits > 0.5)
            flip = img_meta['flip']
            flip_direction = img_meta['flip_direction']
            if flip:
                if flip_direction == 'horizontal':
                    mask_pred = mask_pred.cpu().numpy()[:, :, ::-1]
                elif flip_direction == 'vertical':
                    mask_pred = mask_pred.cpu().numpy()[:, ::-1, :]
                else:
                    raise ValueError
            else:
               mask_pred = mask_pred.cpu().numpy()
        else:
            mask_pred = torch.zeros((self.bbox_head.num_classes, *img_meta['ori_shape'][:2]), dtype=torch.int)
        cls_segms = [[] for _ in range(self.bbox_head.num_classes)]  # BG is not included in num_classes
        cls_scores =[[] for _ in range(self.bbox_head.num_classes)]

        for i, label in enumerate(det_labels):
            score = det_bboxes[i][-1]
            if self.mask_inbox:
                mask_pred_ = torch.zeros_like(mask_pred[i])
                det_bbox_ = det_bboxes[i, :-1].clone()
                det_bbox_[[0, 1]], det_bbox_[[2, 3]] = det_bbox_[[0, 1]].floor(), det_bbox_[[2, 3]].ceil()
                det_bbox_ = det_bbox_.int()
                mask_pred_[det_bbox_[1]:det_bbox_[3], det_bbox_[0]:det_bbox_[2]] = mask_pred[i][det_bbox_[1]:det_bbox_[3], det_bbox_[0]:det_bbox_[2]]
                cls_segms[label].append(mask_pred_.cpu().numpy())
            else:
                cls_segms[label].append(mask_pred[i].cpu().numpy() if isinstance(mask_pred[i], torch.Tensor) else mask_pred[i])
            cls_scores[label].append(score.cpu().numpy())
        
        if return_score:
            return cls_segms,cls_scores
        return cls_segms

    def simple_test(self, img, img_metas, rescale=False):
        """Test function without test time augmentation

        Args:
            imgs (list[torch.Tensor]): List of multiple images
            img_metas (list[dict]): List of image information.
            rescale (bool, optional): Whether to rescale the results.
                Defaults to False.
            [We all use True]
        Returns:
            np.ndarray: proposals
        """
        x = self.extract_feat(img)
        outs = self.bbox_head(x)
        bbox_list = self.bbox_head.get_bboxes(
            *outs, img_metas, rescale=rescale)
        if not self.bbox_head.mask_head: # detection only
            bbox_results = [
                bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
                for det_bboxes, det_labels in bbox_list
            ]
            return bbox_results
        else:
            bbox_results = [
                bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
                for det_bboxes, det_labels, _ in bbox_list
            ]
            cls_segms = [
                self.mask2result([xl[[i]] for xl in x], det_labels, inst_inds, img_metas[i], det_bboxes) 
                for i, (det_bboxes, det_labels, inst_inds) in enumerate(bbox_list)
            ]
            
            return list(zip(bbox_results, cls_segms))

    def aug_test_simple(self, imgs, img_metas, rescale=False):
        """Test function with test time augmentation

        Args:
            imgs (list[torch.Tensor]): List of multiple images
            img_metas (list[dict]): List of image information.
            rescale (bool, optional): Whether to rescale the results.
                Defaults to False.

        Returns:
            list[ndarray]: bbox results of each class
        """
        raise NotImplementedError

    def aug_test(self, imgs, img_metas, rescale=False):
        return self.aug_test_simple(imgs, img_metas, rescale)

    # -------------------- JND training / feature-interface helpers --------------------
    def forward(self,
                img,
                img_metas,
                mode=None,
                feature=None,
                feature_noisy=None,
                return_loss=True,
                **kwargs):
        """Extended forward for Feat-JND pipeline.

        This keeps full compatibility with the standard MMDet forward when ``mode is None``.
        When ``mode`` is provided, it follows the interface used by your JND scripts:

          - mode='test_all'        : regular test (calls forward_test)
          - mode='test_feature'    : return extracted features (after neck)
          - mode='test_head'       : run head given an external feature
          - mode='train_jnd_pred_head' : compute task discrepancy between clean/noisy features
        """
        if mode is None:
            # Standard MMDet behavior (train/test) remains unchanged.
            return super().forward(img, img_metas, return_loss=return_loss, **kwargs)

        if mode == 'test_all':
            return self.forward_test(img, img_metas, **kwargs)

        if mode == 'test_feature':
            return self.inference_feature(img, img_metas, **kwargs)

        if mode == 'test_head':
            if feature is None:
                raise ValueError('mode="test_head" requires ``feature``.')
            return self.inference_head(img, img_metas, feature=feature, **kwargs)

        if mode == 'train_jnd_pred_head':
            if feature is None or feature_noisy is None:
                raise ValueError('mode="train_jnd_pred_head" requires ``feature`` and ``feature_noisy``.')
            return self.train_jnd_pred_head(feature, feature_noisy, img, img_metas, **kwargs)

        raise ValueError(f'Unsupported mode: {mode}')

    @staticmethod
    def _as_feat_list(feature):
        """Normalize external feature to a list of tensors."""
        if isinstance(feature, (list, tuple)):
            return list(feature)
        return [feature]

    def inference_feature(self, imgs, img_metas, **kwargs):
        """Extract features given the MMDet test-time batching style (list with one tensor)."""
        assert isinstance(imgs, list) and isinstance(img_metas, list), \
            f'Expect imgs/img_metas to be list. got {type(imgs)}, {type(img_metas)}'
        assert len(imgs) == 1 and len(img_metas) == 1, \
            'Feat-JND interface assumes single-scale (no aug) inference. got len(imgs)=%d len(img_metas)=%d' % (len(imgs), len(img_metas))

        img = imgs[0]
        meta_list = img_metas[0]
        for m in meta_list:
            m['batch_input_shape'] = tuple(img.size()[-2:])
        # after neck: list of feature levels
        x = self.extract_feat(img)
        return x

    def inference_head(self, imgs, img_metas, feature, rescale=False, **kwargs):
        """Run detection (and mask if exists) using an externally provided feature."""
        assert isinstance(imgs, list) and isinstance(img_metas, list)
        assert len(imgs) == 1 and len(img_metas) == 1, \
            'Feat-JND interface assumes single-scale (no aug) inference.'
        img = imgs[0]
        meta_list = img_metas[0]
        for m in meta_list:
            m['batch_input_shape'] = tuple(img.size()[-2:])

        x = self._as_feat_list(feature)
        return self._simple_test_from_feat(x, meta_list, rescale=rescale)

    def _simple_test_from_feat(self, x, img_metas, rescale=False):
        """Like ``simple_test`` but takes already-extracted features ``x``."""
        outs = self.bbox_head(x)
        bbox_list = self.bbox_head.get_bboxes(*outs, img_metas, rescale=rescale)
        bbox_results = [
            bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels, *_ in bbox_list
        ]

        # With mask head: bbox_list is (det_bboxes, det_labels, inst_inds)
        if getattr(self.bbox_head, 'mask_head', None) is not None:
            cls_segms = [
                self.mask2result([xl[[i]] for xl in x], det_labels, inst_inds,
                                 img_metas[i], det_bboxes)
                for i, (det_bboxes, det_labels, inst_inds) in enumerate(bbox_list)
            ]
            return list(zip(bbox_results, cls_segms))
        return bbox_results

    @staticmethod
    def _kl_logits(student_logits: torch.Tensor,
                   teacher_logits: torch.Tensor,
                   T: float = 1.0) -> torch.Tensor:
        """Temperature-scaled KL( teacher || student ) with T^2 factor."""
        if T <= 0:
            raise ValueError('Temperature T must be positive.')
        s = F.log_softmax(student_logits / T, dim=-1)
        t = F.softmax(teacher_logits / T, dim=-1)
        return F.kl_div(s, t, reduction='batchmean') * (T ** 2)

    def _reshape_cls_logits(self, cls_score: torch.Tensor, num_classes: int):
        """[B,C,H,W] -> [B*P*H*W, num_classes] where C=P*num_classes."""
        B, C, H, W = cls_score.shape
        if num_classes is None or num_classes <= 0 or C % num_classes != 0:
            # fallback: treat channel dim as class dim
            return cls_score.permute(0, 2, 3, 1).reshape(-1, C)
        P = C // num_classes
        return cls_score.view(B, P, num_classes, H, W).permute(0, 1, 3, 4, 2).reshape(-1, num_classes)

    def train_jnd_pred_head(self,
                            x_clean,
                            x_noisy,
                            imgs,
                            img_metas,
                            T: float = 1.0,
                            lambda_cfg=None,
                            mask_topk: int = 50,
                            use_mask: bool = True,
                            rescale: bool = False,
                            **kwargs):
        """Task discrepancy between clean/noisy features for JND training.

        Notes (important for stability with RepPointsV2+CondConv mask head):
          - ``bbox_head`` caches ``pred_instances`` during forward; ``get_bboxes`` returns ``inst_inds`` that index
            into that cache.
          - If we run ``bbox_head`` twice (clean then noisy), the cache gets overwritten and ``inst_inds`` can become
            invalid -> CUDA index out-of-bounds.
          - Therefore we compute the *mask* discrepancy **using the clean cache** BEFORE running the noisy forward.
            This isolates the effect of feature perturbation on the mask head while keeping indexing consistent.
        """
        if lambda_cfg is None:
            lambda_cfg = dict(cls=1.0, reg_init=1.0, reg_refine=1.0, mask=1.0)

        x_c = self._as_feat_list(x_clean)
        x_n = self._as_feat_list(x_noisy)

        assert isinstance(imgs, list) and isinstance(img_metas, list) and len(imgs) == 1 and len(img_metas) == 1,             'Feat-JND interface assumes single-scale (no aug) inputs.'
        meta_list = img_metas[0]

        have_mask = use_mask and (getattr(self.bbox_head, 'mask_head', None) is not None)

        # ---------------- Teacher (clean) ----------------
        with torch.no_grad():
            outs_c = self.bbox_head(x_c)

        # ---------------- Optional mask discrepancy (use clean cache) ----------------
        loss_mask_all = None
        if have_mask:
            # IMPORTANT: call get_bboxes right after clean forward so that inst_inds correspond to the clean cache.
            bbox_list_c = self.bbox_head.get_bboxes(*outs_c, meta_list, rescale=rescale)
            pred_instances_clean = getattr(self.bbox_head, 'pred_instances', None)

            if bbox_list_c is not None and pred_instances_clean is not None:
                loss_mask_sum = 0.0
                num_used = 0

                for i, item in enumerate(bbox_list_c):
                    if len(item) >= 3:
                        det_bboxes, det_labels, inst_inds = item[0], item[1], item[2]
                    else:
                        det_bboxes, det_labels = item[0], item[1]
                        inst_inds = None

                    if det_bboxes is None or det_bboxes.numel() == 0:
                        continue

                    scores = det_bboxes[:, -1]
                    k = min(int(mask_topk), scores.numel())
                    topk = torch.topk(scores, k=k, largest=True).indices
                    det_bboxes_k = det_bboxes[topk]

                    if inst_inds is None:
                        inst_inds_k = topk
                    else:
                        inst_inds_k = inst_inds[topk]

                    # Guard only for the common 1D index case to avoid CUDA assert.
                    if torch.is_tensor(inst_inds_k):
                        inst_inds_k = inst_inds_k.long()
                        if inst_inds_k.dim() == 1:
                            n_inst = len(pred_instances_clean)
                            valid = (inst_inds_k >= 0) & (inst_inds_k < n_inst)
                            if valid.sum() == 0:
                                continue
                            inst_inds_k = inst_inds_k[valid]

                    # Slice instances using the SAME semantics as mask2result
                    try:
                        pred_instances_k = pred_instances_clean[inst_inds_k]
                    except Exception:
                        # If the instance container has unexpected indexing semantics, skip safely.
                        continue

                    # Avoid in-place mutation on the cached container
                    pred_instances_k = copy.deepcopy(pred_instances_k)

                    # RepPointsV2 mask head expects ``boxsz`` in pred_instances
                    scale_factor = meta_list[i]['scale_factor'] if rescale else [1, 1, 1, 1]
                    if det_bboxes_k.numel() > 0:
                        pred_instances_k.boxsz = torch.stack(
                            (det_bboxes_k[:, 2] * scale_factor[2] - det_bboxes_k[:, 0] * scale_factor[0],
                             det_bboxes_k[:, 3] * scale_factor[3] - det_bboxes_k[:, 1] * scale_factor[1]),
                            axis=-1
                        )

                    xci = [xl[[i]] for xl in x_c]
                    xni = [xl[[i]] for xl in x_n]

                    with torch.no_grad():
                        mask_c = self.bbox_head.mask_head(xci, pred_instances_k)
                    mask_n = self.bbox_head.mask_head(xni, pred_instances_k)

                    loss_mask_sum = loss_mask_sum + F.mse_loss(mask_n, mask_c.detach(), reduction='mean')
                    num_used += 1

                if num_used > 0:
                    loss_mask_all = loss_mask_sum / float(num_used)

        # ---------------- Student (noisy) for cls/reg ----------------
        outs_n = self.bbox_head(x_n)

        # ---------- Classification discrepancy ----------
        cls_c = outs_c[0]
        cls_n = outs_n[0]
        if not isinstance(cls_c, (list, tuple)) or not isinstance(cls_n, (list, tuple)):
            raise RuntimeError('Expected outs[0] to be a list/tuple of cls feature maps.')

        num_classes = getattr(self.bbox_head, 'num_classes', None)
        loss_cls = 0.0
        for lc, ln in zip(cls_c, cls_n):
            lc2d = self._reshape_cls_logits(lc, num_classes).detach()
            ln2d = self._reshape_cls_logits(ln, num_classes)
            loss_cls = loss_cls + self._kl_logits(ln2d, lc2d, T=T)
        loss_cls = loss_cls / max(len(cls_c), 1)

        # ---------- Regression / points discrepancy ----------
        reg_terms = []
        for k in range(1, min(len(outs_c), len(outs_n))):
            reg_c = outs_c[k]
            reg_n = outs_n[k]
            if isinstance(reg_c, (list, tuple)) and isinstance(reg_n, (list, tuple)):
                loss_reg_k = 0.0
                for rc, rn in zip(reg_c, reg_n):
                    loss_reg_k = loss_reg_k + F.smooth_l1_loss(rn, rc.detach(), reduction='mean')
                loss_reg_k = loss_reg_k / max(len(reg_c), 1)
                reg_terms.append(loss_reg_k)
            elif torch.is_tensor(reg_c) and torch.is_tensor(reg_n):
                reg_terms.append(F.smooth_l1_loss(reg_n, reg_c.detach(), reduction='mean'))

        loss_reg_init = reg_terms[0] if len(reg_terms) >= 1 else torch.tensor(0.0, device=loss_cls.device)
        loss_reg_ref = reg_terms[1] if len(reg_terms) >= 2 else torch.tensor(0.0, device=loss_cls.device)

        losses = {
            'loss_cls': lambda_cfg.get('cls', 1.0) * loss_cls,
            'loss_reg_init': lambda_cfg.get('reg_init', 1.0) * loss_reg_init,
            'loss_reg_refine': lambda_cfg.get('reg_refine', 1.0) * loss_reg_ref,
        }

        if have_mask:
            if loss_mask_all is None:
                losses['loss_mask'] = torch.zeros([], device=loss_cls.device)
            else:
                losses['loss_mask'] = lambda_cfg.get('mask', 1.0) * loss_mask_all

        return losses
