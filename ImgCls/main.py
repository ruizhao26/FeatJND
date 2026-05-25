import os, math, argparse
import os.path as osp
from typing import Tuple
import datetime
import pprint
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils import *
from model_jnd.noiser import NonstructralNoise
from model_cls.resnet import make_resnet18, make_resnet34, make_resnet50
from model_cls.swin import make_swin_b, make_swin_s, make_swin_t


parser = argparse.ArgumentParser()

parser.add_argument("--model_cls", type=str, default="resnet18")
parser.add_argument("--dataset", type=str, default="imagenet")
parser.add_argument("--noise_model", type=str, default="NonstructralNoise")

parser.add_argument("--imagenet_data_dir", type=str, default="/data2/rzhao/cls/imagenet", help="Can change to your own path")
parser.add_argument("--data_save_dir", type=str, default="/data2/rzhao/cls", help="Can change to your own path")
parser.add_argument("--save_dir", type=str, default="./outputs")

parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--epochs", type=int, default=150)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-5)
parser.add_argument("--seed", type=int, default=2728)
parser.add_argument("--grad_clip", type=float, default=1.0)

parser.add_argument("--lambda_mag", type=float, default=1.0)
parser.add_argument("--lambda_ce", type=float, default=1.0)
parser.add_argument("--mag_spatial_norm", type=int, default=0)
parser.add_argument("--noise_clip", type=int, default=10)

parser.add_argument("--logs_file_name", type=str, default='out')
parser.add_argument("--preq_freq", type=int, default=100, help="print frequency (iterations)")
parser.add_argument("--tb_freq", type=int, default=10)

parser.add_argument("--cls_ckpt", type=str, default="", help="optional classifier checkpoint path")
args = parser.parse_args()

set_seed(args.seed)
device = "cuda"


################ txt writer and tensorboard writer
## configs
writer_root = args.logs_file_name
os.makedirs(writer_root, exist_ok=True)
writer_path = writer_root + '{:s}_{:s}_{:s}.txt'.format(args.model_cls, args.dataset, args.noise_model)
writer = open(writer_path, 'a')

for k, v in vars(args).items():
    vv = pprint.pformat(v)
    ostr = '{:s} : {:s}'.format(k, vv)
    print(ostr)
    writer.write(ostr + '\n')
writer.write('\n')

# Create save path and logs
timestamp1 = datetime.datetime.now().strftime('%m-%d')
timestamp2 = datetime.datetime.now().strftime('%H%M%S')
save_folder_name = 'a_{:s}_{:s}_b{:d}_{:s}'.format(args.model_cls, args.noise_model, args.batch_size, timestamp2)
save_path = osp.join(args.save_dir, timestamp1, save_folder_name)
os.makedirs(save_path, exist_ok=True)
tb_writer = SummaryWriter(save_path)    

writer.write('save_path:  ' + ostr + '\n')
writer.write('\n')

n_iter = 0


# ---------------------------
# Classifier builder
# ---------------------------
def build_classifier(model_name, dataset, pretrained_path=None):
    if model_name.lower() == 'resnet18':
        if dataset.lower() == "imagenet":
            model = make_resnet18(dataset='imagenet')
    elif model_name.lower() == 'resnet34':
        if dataset.lower() == "imagenet":
            model = make_resnet34(dataset='imagenet')
    elif model_name.lower() == 'resnet50':
        if dataset.lower() == "imagenet":
            model = make_resnet50(dataset='imagenet')
    elif model_name.lower() == 'swin_t':
        if dataset.lower() == "imagenet":
            model = make_swin_t()
    elif model_name.lower() == 'swin_s':
        if dataset.lower() == "imagenet":
            model = make_swin_s()
    elif model_name.lower() == 'swin_b':
        if dataset.lower() == "imagenet":
            model = make_swin_b()
    return model


cross_entropy_loss = nn.CrossEntropyLoss()
global_step = 1


def train_one_epoch(loader, model_cls, model_jnd, optimizer, device, epoch, test_loader):
    model_cls.eval()
    model_jnd.train()
    global global_step
    
    names = ["loss", "CE", "mag", "nmse", "cossim", "clean_acc", "noisy_acc", "acc_keep"]
    meters = AverageMeter(i=len(names), precision=2, names=names)

    for iter, (imgs, gt) in enumerate(loader):
        imgs = imgs.to(device)
        gt = gt.to(device)

        with torch.no_grad():
            z = model_cls.feature(imgs)          # [B,C,H,W]
            logits_clean = model_cls.head(z)
        
        if args.model_cls in ['vit_b', 'vit_l']:
            e = model_jnd(z[:,:,1:])
            e = torch.clip(e, -args.noise_clip, args.noise_clip)
            z_noisy = torch.cat((z[:,:,0:1], z[:,:,1:]+e), dim=2)
        else:
            e = model_jnd(z)
            e = torch.clip(e, -args.noise_clip, args.noise_clip)
            z_noisy = z + e 

        logits_noisy = model_cls.head(z_noisy)

        T = 4.0

        with torch.no_grad():
            p_t = F.softmax(logits_clean / T, dim=1)

        log_p_s = F.log_softmax(logits_noisy / T, dim=1)
        loss_ce = F.kl_div(log_p_s, p_t, reduction='batchmean') * (T * T)

        if args.mag_spatial_norm:
            loss_mag = - (e.norm(p=2, dim=1).mean())
        else:
            loss_mag = - (e.flatten(1).norm(p=2, dim=1).mean())

        loss = args.lambda_mag * loss_mag + args.lambda_ce * loss_ce

        if args.mag_spatial_norm:
            loss_mag = - (e.norm(p=2, dim=1).mean())       # maximize ||e||
        else:
            loss_mag = - (e.flatten(1).norm(p=2, dim=1).mean())       # maximize ||e||
        loss     = args.lambda_mag*loss_mag + args.lambda_ce*loss_ce

        # --- 反传 ---
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model_jnd.parameters(), args.grad_clip)
        optimizer.step()

        bs = imgs.size(0)
        # 1. acc
        pred_clean = logits_clean.argmax(dim=1)
        pred_noisy = logits_noisy.argmax(dim=1)
        clean_acc = (pred_clean == gt).float().mean().item() * 100.0
        noisy_acc = (pred_noisy == gt).float().mean().item() * 100.0
        
        # 2. keep@top1
        keep_top1 = (pred_noisy == pred_clean).float().mean().item() * 100.0
        z_norm = z.flatten(1).norm(p=2, dim=1)
        diff_norm = (z_noisy - z).flatten(1).norm(p=2, dim=1)
        nmse = (diff_norm / (z_norm + 1e-12)).mean().item()
                
        z_normed = F.normalize(z.flatten(1), p=2, dim=1)
        z_noisy_normed = F.normalize(z_noisy.flatten(1), p=2, dim=1)
        cos_sim = (z_normed * z_noisy_normed).sum(dim=1).mean().item()
        
        # --- update metrics ---
        meters.update(
            val=[loss.item(), loss_ce.item(), (-loss_mag).item(), nmse, cos_sim, 
                 clean_acc, noisy_acc, keep_top1],
            n=[bs, bs, bs, bs, bs, bs, bs, bs]  # average based on batch size
        )

        if (iter + 1) % args.preq_freq == 0 or iter == 0:
            ostr = "Epoch {:03d} | Iter [{:04d}/{:04d}] | {}".format(epoch, iter+1, len(loader), meters)
            writer.write(ostr + '\n')
            print(ostr)
        
        if tb_writer is not None and args.tb_freq > 0 and ((iter + 1) % args.tb_freq == 0 or iter == 0):
            tb_writer.add_scalar("train/loss_iter",      loss.item(),        global_step)
            tb_writer.add_scalar("train/ce_iter",        loss_ce.item(),     global_step)
            tb_writer.add_scalar("train/mag_iter",       (-loss_mag).item(), global_step)
            tb_writer.add_scalar("train/cos_sim_iter",       cos_sim,        global_step)
            tb_writer.add_scalar("train/clean_acc_iter", clean_acc,          global_step)
            tb_writer.add_scalar("train/noisy_acc_iter", noisy_acc,          global_step)
            tb_writer.add_scalar("train/keep_top1_iter", keep_top1,          global_step)

            # avg until current epoch
            tb_writer.add_scalar("train/loss_avg",      meters.avg[0], global_step)
            tb_writer.add_scalar("train/ce_avg",        meters.avg[1], global_step)
            tb_writer.add_scalar("train/mag_avg",       meters.avg[2], global_step)
            tb_writer.add_scalar("train/cos_sim_avg",       meters.avg[3], global_step)
            tb_writer.add_scalar("train/clean_acc_avg", meters.avg[4], global_step)
            tb_writer.add_scalar("train/noisy_acc_avg", meters.avg[5], global_step)
            tb_writer.add_scalar("train/keep_top1_avg", meters.avg[6], global_step)

        if args.dataset.lower() == "imagenet" and (iter > 0) and (iter % 20000 == 0) and (len(loader) - iter > 3000):
            print(f"\n--- Evaluation at epoch {epoch}, iteration {global_step} ---")
            eval_meters = eval_epoch(test_loader, model_cls, model_jnd, device, epoch)
            val_log = (
                f"[Val]   Loss: {eval_meters.avg[0]:.4f} | "
                f"CE: {eval_meters.avg[1]:.4f} | "
                f"|e|: {eval_meters.avg[2]:.4f} | "
                f"NMSE: {eval_meters.avg[3]:.2f} | "
                f"CosSim: {eval_meters.avg[4]:.2f} | "
                f"Clean Acc: {eval_meters.avg[5]:.2f}% | "
                f"Noisy Acc: {eval_meters.avg[6]:.2f}% | "
                f"Acc Keep: {eval_meters.avg[7]:.2f}%"
            )
            print(val_log)
            print()
            writer.write(val_log + '\n\n')
            
            model_jnd.train()
        # ##########################################


        global_step += 1

    return meters


@torch.no_grad()
def eval_epoch(loader, model_cls, model_jnd, device, epoch):
    model_cls.eval()
    model_jnd.eval()

    names = ["loss", "CE", "mag", "nmse", "cossim", "clean_acc", "noisy_acc", "acc_keep"]
    meters = AverageMeter(i=len(names), precision=2, names=names)

    for it, (imgs, gt) in enumerate(loader):
        imgs = imgs.to(device)
        gt = gt.to(device)

        with torch.no_grad():
            z = model_cls.feature(imgs)
            logits_clean = model_cls.head(z)

        if args.model_cls in ['vit_b', 'vit_l']:
            e = model_jnd(z[:,:,1:])
            e = torch.clip(e, -args.noise_clip, args.noise_clip)
            z_noisy = torch.cat((z[:,:,0:1], z[:,:,1:]+e), dim=2)
        else:
            e = model_jnd(z)
            e = torch.clip(e, -args.noise_clip, args.noise_clip)
            z_noisy = z + e 

        logits_noisy = model_cls.head(z_noisy)

        
        T = 4.0

        with torch.no_grad():
            p_t = F.softmax(logits_clean / T, dim=1)

        log_p_s = F.log_softmax(logits_noisy / T, dim=1)
        loss_ce = F.kl_div(log_p_s, p_t, reduction='batchmean') * (T * T)

        if args.mag_spatial_norm:
            loss_mag = - (e.norm(p=2, dim=1).mean())
        else:
            loss_mag = - (e.flatten(1).norm(p=2, dim=1).mean())

        loss = args.lambda_mag * loss_mag + args.lambda_ce * loss_ce


        loss_mag = - (e.flatten(1).norm(p=2, dim=1).mean())      # maximize ||e||
        loss     = args.lambda_mag*loss_mag + args.lambda_ce*loss_ce

        bs = imgs.size(0)
        
        pred_clean = logits_clean.argmax(dim=1)
        pred_noisy = logits_noisy.argmax(dim=1)
        clean_acc = (pred_clean == gt).float().mean().item() * 100.0
        noisy_acc = (pred_noisy == gt).float().mean().item() * 100.0
        
        keep_top1 = (pred_noisy == pred_clean).float().mean().item() * 100.0
        
        z_norm = z.flatten(1).norm(p=2, dim=1)
        diff_norm = (z_noisy - z).flatten(1).norm(p=2, dim=1)
        nmse = (diff_norm / (z_norm + 1e-12)).mean().item()
        
        z_normed = F.normalize(z.flatten(1), p=2, dim=1)
        z_noisy_normed = F.normalize(z_noisy.flatten(1), p=2, dim=1)
        cos_sim = (z_normed * z_noisy_normed).sum(dim=1).mean().item()
        
        meters.update(
            val=[loss.item(), loss_ce.item(), (-loss_mag).item(), nmse, cos_sim, 
                 clean_acc, noisy_acc, keep_top1],
            n=[bs, bs, bs, bs, bs, bs, bs, bs]
        )

        if (it + 1) % args.preq_freq == 0 or it == 0:
            ostr = f"[VAL] Iter [{it+1}/{len(loader)}] | {meters}"
            writer.write(ostr+'\n')
        
    tb_writer.add_scalar("val/loss_avg",      meters.avg[0], global_step)
    tb_writer.add_scalar("val/ce_avg",        meters.avg[1], global_step)
    tb_writer.add_scalar("val/mag_avg",       meters.avg[2], global_step)
    tb_writer.add_scalar("val/cos_sim_avg",       meters.avg[3], global_step)
    tb_writer.add_scalar("val/clean_acc_avg", meters.avg[4], global_step)
    tb_writer.add_scalar("val/noisy_acc_avg", meters.avg[5], global_step)
    tb_writer.add_scalar("val/keep_top1_avg", meters.avg[6], global_step)

    return meters

# ---------------------------
# Data 
# ---------------------------
def get_data_loaders(dataset, data_dir, batch_size, workers=4):
    if dataset.lower() == "imagenet":
        # 5. ImageNet Preprocessing
        tf_train = T.Compose([
            T.RandomResizedCrop(224),  # ImageNet standard transform
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Image mean and std
        ])
        tf_test = T.Compose([
            T.Resize(256),  # ImageNet standard transform（resize to 256，then central crop to 224）
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        # ImageNet folder in data path
        trainset = datasets.ImageFolder(root=osp.join(args.imagenet_data_dir, "train"), transform=tf_train)
        testset = datasets.ImageFolder(root=osp.join(args.imagenet_data_dir, "val"), transform=tf_test)
        num_classes = 1000 

    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=False)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=False)
    return train_loader, test_loader, num_classes


# ---------------------------
# Main
# ---------------------------
def main():
    # Classifier (frozen)
    model_cls = build_classifier(args.model_cls, args.dataset).to(device)
    # model_cls = load_classifier(model_cls, args.cls_ckpt, device=device)

    train_loader, test_loader, num_classes = get_data_loaders(args.dataset, args.data_save_dir, args.batch_size)

    # Noise predictor
    model_jnd = NonstructralNoise(model=args.model_cls).to(device)
    optimizer = torch.optim.Adam(model_jnd.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    os.makedirs(args.save_dir, exist_ok=True)

    best_keep = -1.0
    for epoch in range(1, args.epochs+1):
        tr_meters = train_one_epoch(train_loader, model_cls, model_jnd, optimizer, device, epoch, test_loader)
        eval_meters = eval_epoch(test_loader, model_cls, model_jnd, device, epoch)

        train_log = (
            f"[Train] Loss: {tr_meters.avg[0]:.4f} | "
            f"CE: {tr_meters.avg[1]:.4f} | "
            f"|e|: {tr_meters.avg[2]:.4f} | "
            f"NMSE: {tr_meters.avg[3]:.2f} | "
            f"CosSim: {tr_meters.avg[4]:.2f} | "
            f"Clean Acc: {tr_meters.avg[5]:.2f}% | "
            f"Noisy Acc: {tr_meters.avg[6]:.2f}% | "
            f"Acc Keep: {tr_meters.avg[7]:.2f}%"
        )
        val_log = (
            f"[Val]   Loss: {eval_meters.avg[0]:.4f} | "
            f"CE: {eval_meters.avg[1]:.4f} | "
            f"|e|: {eval_meters.avg[2]:.4f} | "
            f"NMSE: {eval_meters.avg[3]:.2f} | "
            f"CosSim: {eval_meters.avg[4]:.2f} | "
            f"Clean Acc: {eval_meters.avg[5]:.2f}% | "
            f"Noisy Acc: {eval_meters.avg[6]:.2f}% | "
            f"Acc Keep: {eval_meters.avg[7]:.2f}%"
        )
        print(val_log)
        print()
        writer.write(val_log + '\n\n')

        if epoch > 0 and epoch % 2 == 0:
            best_keep = eval_meters.avg[6]
            ckpt_save_path = os.path.join(save_path, f"G_{args.noise_model}_epoch{epoch}_keep{best_keep:.2f}.pth")
            torch.save(model_jnd.state_dict(), ckpt_save_path)

    print("Training done. Best keep@top1: %.2f%%" % best_keep)


if __name__ == "__main__":
    main()