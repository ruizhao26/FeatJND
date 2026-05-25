import argparse
import os
import os.path as osp
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import mmcv
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

from mmdet.datasets import (build_dataloader, build_dataset,
                            replace_ImageToTensor)
from mmdet.models import build_detector

### for single gpu test
from mmcv.image import tensor2imgs
from mmcv.runner import get_dist_info
from mmdet.core import encode_mask_results

from utils import AverageMeter, set_seed
from train_dataset import make_coco2017_train_loader

import pprint
import datetime
from tensorboardX import SummaryWriter

from model_jnd.noiser import NonstructralNoise
import sys, io


parser = argparse.ArgumentParser(
    description='MMDet test (and eval) a model')
parser.add_argument('config', help='test config file path')
parser.add_argument('checkpoint', help='checkpoint file')
parser.add_argument('--eval', type=str, nargs='+', default=['bbox', 'segm'], help='evaluation metrics, which depends on the dataset, e.g., "bbox", "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')

parser.add_argument('--data-root', type=str, default='/data2/rzhao/coco')

parser.add_argument('--model_det_name', type=str)
parser.add_argument('--noise_model', type=str, default='NonStructural')
############################# for jnd #############################
parser.add_argument("--batch_size", type=int, default=2)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-5)
parser.add_argument("--seed", type=int, default=2728)
parser.add_argument("--epochs", type=int, default=20)

parser.add_argument("--lambda_mag", type=float, default=1.0)
parser.add_argument("--lambda_det", type=float, default=1.0)
parser.add_argument("--noise_clip", type=int, default=10)
parser.add_argument("--grad_clip", type=float, default=1.0)
parser.add_argument("--logs_file_name", type=str, default='out')
parser.add_argument("--preq_freq", type=int, default=200, help="print frequency (iterations)")
parser.add_argument("--tb_freq", type=int, default=10)

parser.add_argument("--save_dir", type=str, default="./outputs")
parser.add_argument("--cls_ckpt", type=str, default="", help="optional classifier checkpoint path")
############################# for jnd #############################

parser.add_argument('--out', help='output result file in pickle format')
parser.add_argument('--fuse-conv-bn', action='store_true', help='Whether to fuse conv and bn, this will slightly increase the inference speed')
parser.add_argument('--format-only', action='store_true', help='Format the output results without perform evaluation. It is useful when you want to format the result to a specific format and submit it to the test server')
parser.add_argument('--show', action='store_true', help='show results')
parser.add_argument('--show-dir', help='directory where painted images will be saved')
parser.add_argument('--show-score-thr', type=float, default=0.3, help='score threshold (default: 0.3)')
parser.add_argument('--gpu-collect', action='store_true', help='whether to use gpu to collect results.')
parser.add_argument('--tmpdir', help='tmp directory used for collecting results from multiple workers, available when gpu-collect is not specified')
parser.add_argument('--cfg-options', nargs='+', action=DictAction, help='override some settings in the used config, the key-value pair in xxx=yyy format will be merged into config file. If the value to be overwritten is a list, it should be like key="[a,b]" or key=a,b It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" Note that the quotation marks are necessary and that no white space is allowed.')
parser.add_argument('--options', nargs='+', action=DictAction, help='custom options for evaluation, the key-value pair in xxx=yyy format will be kwargs for dataset.evaluate() function (deprecate), change to --eval-options instead.')
parser.add_argument('--eval-options', nargs='+', action=DictAction, help='custom options for evaluation, the key-value pair in xxx=yyy format will be kwargs for dataset.evaluate() function')
parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'], default='none', help='job launcher')
parser.add_argument('--local_rank', type=int, default=0)
args = parser.parse_args()


set_seed(args.seed)
device = "cuda"

################ txt writer and tensorboard writer
## configs
writer_root = args.logs_file_name
os.makedirs(writer_root, exist_ok=True)
writer_path = writer_root + '{:s}_{:s}.txt'.format(args.model_det_name, args.noise_model)
writer = open(writer_path, 'a')

for k, v in vars(args).items():
    vv = pprint.pformat(v)
    ostr = '{:s} : {:s}'.format(k, vv)
    print(ostr)
    writer.write(ostr + '\n')
writer.write('\n')

class Tee(io.TextIOBase):
    def __init__(self, *files): self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s); f.flush()
        return len(s)
    def flush(self):
        for f in self.files: f.flush()

sys.stdout = Tee(sys.stdout, writer)
sys.stderr = Tee(sys.stderr, writer)


# Create save path and logs
timestamp1 = datetime.datetime.now().strftime('%m-%d')
timestamp2 = datetime.datetime.now().strftime('%H%M%S')
save_folder_name = 'a_{:s}_{:s}_b{:d}_{:s}'.format(args.model_det_name, args.noise_model, args.batch_size, timestamp2)
save_path = osp.join(args.save_dir, timestamp1, save_folder_name)
os.makedirs(save_path, exist_ok=True)
tb_writer = SummaryWriter(save_path)    

writer.write('save_path:  ' + save_path + '\n')
writer.write('\n')

n_iter = 0
global_step = 1
################ txt writer and tensorboard writer


@torch.no_grad()
def single_gpu_test(data_loader, model_jnd, model_det, show=False, out_dir=None, show_score_thr=0.3):
    model_det.eval()
    model_jnd.eval()
    names = ["mag", "nmse", "cossim"]
    meters = AverageMeter(i=len(names), precision=4, names=names)

    results = []
    dataset = data_loader.dataset
    for i, data in enumerate(data_loader):
        with torch.no_grad():

            feature = model_det(mode='test_feature', return_loss=False, rescale=True, **data)
            
            feature_noisy = []
            mag_list = []
            nmse_list = []
            cos_sim_list = []
            for ii in range(len(feature)):
                e = model_jnd(feature[ii])
                feature_noisy.append(feature[ii].clone() + e)

                ###### compute mag
                loss_mag = - (e.flatten(1).norm(p=2, dim=1).mean())      # maximize ||e||
                mag_list.append((-loss_mag).item())

                ###### compute nmse
                feature_norm = feature[ii].flatten(1).norm(p=2, dim=1)
                diff_norm = (feature_noisy[ii] - feature[ii]).flatten(1).norm(p=2, dim=1)
                nmse = (diff_norm / (feature_norm + 1e-12)).mean().item()
                nmse_list.append(nmse)

                ###### compute cos sim
                z_normed = F.normalize(feature[ii].flatten(1), p=2, dim=1)
                z_noisy_normed = F.normalize(feature_noisy[ii].flatten(1), p=2, dim=1)
                cos_sim = (z_normed * z_noisy_normed).sum(dim=1).mean().item()
                cos_sim_list.append(cos_sim)
            ######################################################################################

            result = model_det(mode='test_head', feature=tuple(feature_noisy), return_loss=False, rescale=True, **data)

            bs = feature[0].shape[0]
            meters.update(
            val=[np.mean(np.array(mag_list)),
                 np.mean(np.array(nmse_list)),
                 np.mean(np.array(cos_sim_list)),
                 ],
            n=[bs, bs, bs]
            )

        batch_size = len(result)
        if show or out_dir:
            if batch_size == 1 and isinstance(data['img'][0], torch.Tensor):
                img_tensor = data['img'][0]
            else:
                img_tensor = data['img'][0].data[0]
            img_metas = data['img_metas'][0].data[0]
            imgs = tensor2imgs(img_tensor, **img_metas[0]['img_norm_cfg'])
            assert len(imgs) == len(img_metas)

            for i, (img, img_meta) in enumerate(zip(imgs, img_metas)):
                h, w, _ = img_meta['img_shape']
                img_show = img[:h, :w, :]

                ori_h, ori_w = img_meta['ori_shape'][:-1]
                img_show = mmcv.imresize(img_show, (ori_w, ori_h))

                if out_dir:
                    out_file = osp.join(out_dir, img_meta['ori_filename'])
                else:
                    out_file = None

                model_det.module.show_result(
                    img_show,
                    result[i],
                    show=show,
                    out_file=out_file,
                    score_thr=show_score_thr)

        # encode mask results
        if isinstance(result[0], tuple):
            result = [(bbox_results, encode_mask_results(mask_results))
                      for bbox_results, mask_results in result]
        results.extend(result)

    return results, meters




def train_one_epoch(train_loader, test_loader, test_dataset, model_det, model_jnd, optimizer, device, epoch, cfg):
    model_det.eval()
    model_jnd.train()
    global global_step

    names = ["loss", "nmse", "cos_sim", "loss_mag", "loss_det", "loss_rpn_cls", "loss_rpn_reg", "loss_roi_cls", "loss_roi_reg", "loss_mask"]
    meters = AverageMeter(i=len(names), precision=3, names=names)

    for iter, data in enumerate(train_loader):
        imgs = data['img'].data[0]            # Tensor [B,3,H,W]
        img_metas = data['img_metas'].data[0] # list[dict], len=B

        test_inputs = dict(img=[imgs], img_metas=[img_metas])

        ## forward
        with torch.no_grad():
            feature = model_det(mode='test_feature', return_loss=False, rescale=True, **test_inputs)
        
        e_list = []
        feature_noisy = []
        for ii in range(len(feature)):
            cur_e = model_jnd(feature[ii])
            cur_e = torch.clip(cur_e, -args.noise_clip, args.noise_clip)
            e_list.append(cur_e)
            feature_noisy.append(cur_e + feature[ii].clone())
        losses_dict = model_det(mode='train_jnd_pred_head', feature=feature, feature_noisy=feature_noisy, rescale=True, T=4, topk_proposals=256, **test_inputs)

        ## --- loss ---
        loss_mag = 0.0
        for e in e_list:
            loss_mag += - (e.norm(p=2, dim=1).mean()) / len(e_list)      # maximize ||e||

        loss_rpn_cls = losses_dict['loss_rpn_cls']
        loss_rpn_reg = losses_dict['loss_rpn_reg']
        loss_roi_cls = losses_dict['loss_roi_cls']
        loss_roi_reg = losses_dict['loss_roi_reg']
        loss_mask = losses_dict['loss_mask']

        loss_det = loss_rpn_cls + loss_rpn_reg + loss_roi_cls + loss_roi_reg + loss_mask

        loss = args.lambda_mag * loss_mag + args.lambda_det * (loss_det)
        
        ## --- back prop ---
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model_jnd.parameters(), args.grad_clip)
        optimizer.step()

        ## --- statistics and print ---
        bs = data['img'].data[0].size(0)

        nmse_list = []
        cos_sim_list = []
        for ii in range(len(feature)):
            ###### compute nmse
            feature_norm = feature[ii].flatten(1).norm(p=2, dim=1)
            diff_norm = (feature_noisy[ii] - feature[ii]).flatten(1).norm(p=2, dim=1)
            nmse = (diff_norm / (feature_norm + 1e-12)).mean().item()
            nmse_list.append(nmse)

            ###### compute cos sim
            z_normed = F.normalize(feature[ii].flatten(1), p=2, dim=1)
            z_noisy_normed = F.normalize(feature_noisy[ii].flatten(1), p=2, dim=1)
            cos_sim = (z_normed * z_noisy_normed).sum(dim=1).mean().item()
            cos_sim_list.append(cos_sim)

        nmse = np.mean(np.array(nmse_list))
        cos_sim = np.mean(np.array(cos_sim_list))
        
        meters.update(
            val=[loss.item(), nmse, cos_sim,
                 (-loss_mag).item(), loss_det.item(),
                 loss_rpn_cls.item(), loss_rpn_reg.item(), 
                 loss_roi_cls.item(), loss_roi_reg.item(), loss_mask.item()
                 ],
            n=[bs]*len(names)
        )


        if (iter + 1) % args.preq_freq == 0 or iter == 0:
            ostr = "Epoch {:03d} | Iter [{:05d}/{:05d}] | {}".format(epoch, iter+1, len(train_loader), meters)
            print(ostr)
        
        if tb_writer is not None and args.tb_freq > 0 and ((iter + 1) % args.tb_freq == 0 or iter == 0):
            tb_writer.add_scalar("train/loss_iter",     loss.item(),           global_step)
            tb_writer.add_scalar("train/nmse_iter",     nmse,                  global_step)
            tb_writer.add_scalar("train/cos_sim_iter",  cos_sim,               global_step)
            tb_writer.add_scalar("train/loss_mag",      (-loss_mag).item(),    global_step)
            tb_writer.add_scalar("train/loss_det",      loss_det.item(),       global_step)
            tb_writer.add_scalar("train/loss_rpn_cls",  loss_rpn_cls.item(),   global_step)
            tb_writer.add_scalar("train/loss_rpn_reg",  loss_rpn_reg.item(),   global_step)
            tb_writer.add_scalar("train/loss_roi_cls",  loss_roi_cls.item(),   global_step)
            tb_writer.add_scalar("train/loss_roi_reg",  loss_roi_reg.item(),   global_step)
            tb_writer.add_scalar("train/loss_mask",     loss_mask.item(),      global_step)

            # avg until current epoch
            tb_writer.add_scalar("train/loss_avg",          meters.avg[0], global_step)
            tb_writer.add_scalar("train/nmse_avg",          meters.avg[1], global_step)
            tb_writer.add_scalar("train/cos_sim_avg",       meters.avg[2], global_step)
            tb_writer.add_scalar("train/loss_mag_avg",      meters.avg[3], global_step)
            tb_writer.add_scalar("train/loss_det_avg",      meters.avg[4], global_step)
            tb_writer.add_scalar("train/loss_rpn_cls_avg",  meters.avg[5], global_step)
            tb_writer.add_scalar("train/loss_rpn_reg_avg",  meters.avg[6], global_step)
            tb_writer.add_scalar("train/loss_roi_cls_avg",  meters.avg[7], global_step)
            tb_writer.add_scalar("train/loss_roi_reg_avg",  meters.avg[8], global_step)
            tb_writer.add_scalar("train/loss_mask_avg",     meters.avg[9], global_step)
        
        global_step += 1

        if iter > 0 and iter % 30000 == 0:
            eval_interface(test_loader=test_loader, test_dataset=test_dataset, 
                           model_jnd=model_jnd, model_det=model_det, cfg=cfg)
            model_jnd.train()
                
            ckpt_save_path = os.path.join(save_path, f"{args.noise_model}_global_step{global_step}.pth")
            torch.save(model_jnd.state_dict(), ckpt_save_path)


    return


def eval_interface(test_loader, test_dataset, model_jnd, model_det, cfg):
    
        outputs, eval_metrics = single_gpu_test(data_loader=test_loader,
                                                 model_jnd=model_jnd, model_det=model_det, 
                                                 show=args.show, out_dir=args.show_dir, show_score_thr=args.show_score_thr
                                                 )

        avg_mag = eval_metrics.avg[0]
        avg_nmse = eval_metrics.avg[1]
        avg_cos_sim = eval_metrics.avg[2]
        print("################################")
        ostr = "|e|: {:.3f},  nmse: {:.3f},  cossim: {:.3f}".format(
            avg_mag, avg_nmse, avg_cos_sim)
        print(ostr)
        print("################################")

        rank, _ = get_dist_info()
        if rank == 0:
            if args.out:
                print(f'\nwriting results to {args.out}')
                mmcv.dump(outputs, args.out)
            kwargs = {} if args.eval_options is None else args.eval_options
            if args.format_only:
                test_dataset.format_results(outputs, **kwargs)
            if args.eval:
                eval_kwargs = cfg.get('evaluation', {}).copy()
                # hard-code way to remove EvalHook args
                for key in [
                        'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                        'rule'
                ]:
                    eval_kwargs.pop(key, None)
                eval_kwargs.update(dict(metric=args.eval, **kwargs))
                print(test_dataset.evaluate(outputs, **eval_kwargs))


def main():

    ##################### set cfg #####################
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    cfg.model.pretrained = None
    if cfg.model.get('neck'):
        if isinstance(cfg.model.neck, list):
            for neck_cfg in cfg.model.neck:
                if neck_cfg.get('rfp_backbone'):
                    if neck_cfg.rfp_backbone.get('pretrained'):
                        neck_cfg.rfp_backbone.pretrained = None
        elif cfg.model.neck.get('rfp_backbone'):
            if cfg.model.neck.rfp_backbone.get('pretrained'):
                cfg.model.neck.rfp_backbone.pretrained = None


    # RPN proposals limit (only for training)
    if hasattr(cfg.model.train_cfg, 'rpn_proposal'):
        cfg.model.train_cfg.rpn_proposal.nms_pre = 400
        cfg.model.train_cfg.rpn_proposal.max_per_img = 300

    # RPN proposals limit
    if hasattr(cfg.model.test_cfg, 'rpn'):
        cfg.model.test_cfg.rpn.nms_pre = 400
        cfg.model.test_cfg.rpn.max_per_img = 300

    
    # ROI sampling number
    if hasattr(cfg.model.train_cfg, 'rcnn'):
        if hasattr(cfg.model.train_cfg.rcnn, 'sampler'):
            cfg.model.train_cfg.rcnn.sampler.num = 128

    # ROIAlign output size, 7 is by default
    if hasattr(cfg.model, 'roi_head'):
        cfg.model.roi_head.bbox_roi_extractor.roi_layer['output_size'] = 7
    ##################### set cfg #####################


    ##################### set gpu-related things #####################
    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
    ##################### set gpu-related things #####################


    ##################### build the dataloader
    train_loader = make_coco2017_train_loader(args.data_root, batch_size=args.batch_size, num_workers=4)
    
    test_dataset = build_dataset(cfg.data.test)
    test_loader = build_dataloader(
        test_dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False)
    ##################### build the dataloader


    ############################## defind models ######################################
    model_det = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    model_jnd = NonstructralNoise().to(device)
    
    optimizer = torch.optim.Adam(model_jnd.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model_det)
    checkpoint = load_checkpoint(model_det, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model_det = fuse_conv_bn(model_det)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model_det.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model_det.CLASSES = test_dataset.CLASSES
    model_det = MMDataParallel(model_det, device_ids=[0])
    ############################## defind models ######################################
    
    os.makedirs(args.save_dir, exist_ok=True)



    #################################################################################################
    for epoch in range(1, args.epochs+1):
        train_one_epoch(train_loader=train_loader, test_loader=test_loader, test_dataset=test_dataset,
                        model_det=model_det, model_jnd=model_jnd,
                         optimizer=optimizer, device=device, epoch=epoch, cfg=cfg)
    

        outputs, eval_metrics = single_gpu_test(data_loader=test_loader,
                                                 model_jnd=model_jnd, model_det=model_det, 
                                                 show=args.show, out_dir=args.show_dir, show_score_thr=args.show_score_thr
                                                 )

        avg_mag = eval_metrics.avg[0]
        avg_nmse = eval_metrics.avg[1]
        avg_cos_sim = eval_metrics.avg[2]
        print("################################")
        ostr = "|e|: {:.3f},  nmse: {:.3f},  cossim: {:.3f}".format(
            avg_mag, avg_nmse, avg_cos_sim)
        print(ostr)
        print("################################")

        rank, _ = get_dist_info()
        if rank == 0:
            if args.out:
                print(f'\nwriting results to {args.out}')
                mmcv.dump(outputs, args.out)
            kwargs = {} if args.eval_options is None else args.eval_options
            if args.format_only:
                test_dataset.format_results(outputs, **kwargs)
            if args.eval:
                eval_kwargs = cfg.get('evaluation', {}).copy()
                # hard-code way to remove EvalHook args
                for key in [
                        'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                        'rule'
                ]:
                    eval_kwargs.pop(key, None)
                eval_kwargs.update(dict(metric=args.eval, **kwargs))
                print(test_dataset.evaluate(outputs, **eval_kwargs))
                
        ckpt_save_path = os.path.join(save_path, f"{args.noise_model}_epoch{epoch}.pth")
        torch.save(model_jnd.state_dict(), ckpt_save_path)

    #################################################################################################



if __name__ == '__main__':
    main()

