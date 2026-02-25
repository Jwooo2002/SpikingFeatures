from __future__ import print_function
import os
import random
import torch
import torch.optim as optim
import torch.backends.cudnn as cudnn
import argparse
import torch.utils.data as data
from data import WiderFaceDetection, detection_collate, preproc, cfg_mnet, cfg_re50
from layers.modules import MultiBoxLoss
from layers.functions.prior_box import PriorBox
import time
import datetime
import math
import cv2
import numpy as np
from models.retinaface import RetinaFace
import wandb


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


rgb_mean = (104, 117, 123)  # bgr order
num_classes = 2


class val_preproc(object):
    """Validation preprocessing: pad to square, resize, and subtract mean. No augmentation."""

    def __init__(self, img_dim, rgb_means):
        self.img_dim = img_dim
        self.rgb_means = rgb_means

    def __call__(self, image, targets):
        assert targets.shape[0] > 0, "this image does not have gt"

        boxes = targets[:, :4].copy()
        labels = targets[:, -1].copy()
        landm = targets[:, 4:-1].copy()

        # Pad to square
        height, width, _ = image.shape
        long_side = max(width, height)
        image_t = np.empty((long_side, long_side, 3), dtype=image.dtype)
        image_t[:, :] = self.rgb_means
        image_t[0:0 + height, 0:0 + width] = image

        # Resize and subtract mean
        image_t = cv2.resize(image_t, (self.img_dim, self.img_dim), interpolation=cv2.INTER_LINEAR)
        image_t = image_t.astype(np.float32)
        image_t -= self.rgb_means
        image_t = image_t.transpose(2, 0, 1)

        # Normalize box and landmark coordinates
        boxes[:, 0::2] /= long_side
        boxes[:, 1::2] /= long_side
        landm[:, 0::2] /= long_side
        landm[:, 1::2] /= long_side

        labels = np.expand_dims(labels, 1)
        targets_t = np.hstack((boxes, landm, labels))

        return image_t, targets_t


def adjust_learning_rate(optimizer, gamma, epoch, step_index, iteration, epoch_size, initial_lr):
    """Sets the learning rate
    # Adapted from PyTorch Imagenet example:
    # https://github.com/pytorch/examples/blob/master/imagenet/main.py
    """
    warmup_epoch = -1
    if epoch <= warmup_epoch:
        lr = 1e-6 + (initial_lr-1e-6) * iteration / (epoch_size * warmup_epoch)
    else:
        lr = initial_lr * (gamma ** (step_index))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def run_training(config):
    """
    Programmatic entry point for training. Accepts a config dict.

    Required config keys:
        training_dataset, val_dataset, save_folder, network
    Optional config keys (with defaults):
        num_workers(10), batch_size(160), lr(1e-3), momentum(0.9),
        max_epoch(None->cfg default), resume_net(None), resume_epoch(0),
        weight_decay(5e-4), gamma(0.1),
        wandb_project('retinaface'), wandb_run_name(None)
    """
    # Extract config with defaults
    training_dataset = config['training_dataset']
    val_dataset_path = config['val_dataset']
    save_folder = config['save_folder']
    network = config.get('network', 'mobile0.25')
    num_workers = config.get('num_workers', 10)
    batch_size_cfg = config.get('batch_size', 160)
    initial_lr = config.get('lr', 1e-3)
    momentum = config.get('momentum', 0.9)
    max_epoch_cfg = config.get('max_epoch', None)
    resume_net = config.get('resume_net', None)
    resume_epoch = config.get('resume_epoch', 0)
    weight_decay = config.get('weight_decay', 5e-4)
    gamma = config.get('gamma', 0.1)
    wandb_project = config.get('wandb_project', 'retinaface')
    wandb_run_name = config.get('wandb_run_name', None)
    seed = config.get('seed', 42)

    set_seed(seed)

    if wandb_run_name is None:
        wandb_run_name = f"{network}_{datetime.date.today().strftime('%Y%m%d')}"

    os.makedirs(save_folder, exist_ok=True)

    cfg = None
    if network == "mobile0.25":
        cfg = cfg_mnet
    elif network == "resnet50":
        cfg = cfg_re50

    img_dim = cfg['image_size']
    num_gpu = cfg['ngpu']
    batch_size = batch_size_cfg if batch_size_cfg is not None else cfg['batch_size']
    max_epoch = max_epoch_cfg if max_epoch_cfg is not None else cfg['epoch']
    gpu_train = cfg['gpu_train']

    # Scale decay points proportionally to max_epoch
    cfg_epoch = cfg['epoch']
    decay1 = int(cfg['decay1'] * max_epoch / cfg_epoch)
    decay2 = int(cfg['decay2'] * max_epoch / cfg_epoch)

    # Initialize WandB
    wandb.init(
        project=wandb_project,
        name=wandb_run_name,
        config={
            "network": network,
            "learning_rate": initial_lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "gamma": gamma,
            "batch_size": batch_size,
            "max_epoch": max_epoch,
            "image_size": img_dim,
            "num_gpu": num_gpu,
            "resume_epoch": resume_epoch,
            "seed": seed,
        }
    )

    net = RetinaFace(cfg=cfg)
    print("Printing net...")
    print(net)

    if resume_net is not None:
        print('Loading resume network...')
        state_dict = torch.load(resume_net)
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            head = k[:7]
            if head == 'module.':
                name = k[7:]
            else:
                name = k
            new_state_dict[name] = v
        net.load_state_dict(new_state_dict)

    if num_gpu > 1 and gpu_train:
        net = torch.nn.DataParallel(net).cuda()
    else:
        net = net.cuda()

    cudnn.benchmark = True

    optimizer = optim.SGD(net.parameters(), lr=initial_lr, momentum=momentum, weight_decay=weight_decay)
    criterion = MultiBoxLoss(num_classes, 0.35, True, 0, True, 7, 0.35, False)

    priorbox = PriorBox(cfg, image_size=(img_dim, img_dim))
    with torch.no_grad():
        priors = priorbox.forward()
        priors = priors.cuda()

    # --- validate helper (closure over net, criterion, priors, cfg) ---
    def validate(val_loader):
        """Run validation and return average losses."""
        net.eval()
        val_loss_l_sum = 0.0
        val_loss_c_sum = 0.0
        val_loss_landm_sum = 0.0
        val_loss_total_sum = 0.0
        num_batches = 0

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.cuda()
                targets = [anno.cuda() for anno in targets]

                out = net(images)
                loss_l, loss_c, loss_landm = criterion(out, priors, targets)
                loss = cfg['loc_weight'] * loss_l + loss_c + loss_landm

                val_loss_l_sum += loss_l.item()
                val_loss_c_sum += loss_c.item()
                val_loss_landm_sum += loss_landm.item()
                val_loss_total_sum += loss.item()
                num_batches += 1

        net.train()

        if num_batches == 0:
            return 0.0, 0.0, 0.0, 0.0

        return (val_loss_total_sum / num_batches,
                val_loss_l_sum / num_batches,
                val_loss_c_sum / num_batches,
                val_loss_landm_sum / num_batches)

    # --- training loop ---
    net.train()
    epoch = 0 + resume_epoch
    print('Loading Dataset...')

    dataset = WiderFaceDetection(training_dataset, preproc(img_dim, rgb_mean))

    # Load validation dataset
    val_ds = WiderFaceDetection(val_dataset_path, val_preproc(img_dim, rgb_mean))
    val_loader = data.DataLoader(val_ds, batch_size, shuffle=False, num_workers=num_workers, collate_fn=detection_collate, pin_memory=True)
    print('Validation dataset loaded: {} images'.format(len(val_ds)))

    epoch_size = math.ceil(len(dataset) / batch_size)
    max_iter = max_epoch * epoch_size

    stepvalues = (decay1 * epoch_size, decay2 * epoch_size)
    step_index = 0

    best_val_loss = float('inf')

    if resume_epoch > 0:
        start_iter = resume_epoch * epoch_size
    else:
        start_iter = 0

    for iteration in range(start_iter, max_iter):
        if iteration % epoch_size == 0:
            batch_iterator = iter(data.DataLoader(dataset, batch_size, shuffle=True, num_workers=num_workers, collate_fn=detection_collate, pin_memory=True))
            if (epoch % 10 == 0 and epoch > 0) or (epoch % 5 == 0 and epoch > cfg['decay1']):
                torch.save(net.state_dict(), save_folder + cfg['name'] + '_epoch_' + str(epoch) + '.pth')
                wandb.save(save_folder + cfg['name'] + '_epoch_' + str(epoch) + '.pth')
            epoch += 1

        load_t0 = time.time()
        if iteration in stepvalues:
            step_index += 1
        lr = adjust_learning_rate(optimizer, gamma, epoch, step_index, iteration, epoch_size, initial_lr)

        # load train data
        images, targets = next(batch_iterator)
        images = images.cuda()
        targets = [anno.cuda() for anno in targets]

        # forward
        out = net(images)

        # backprop
        optimizer.zero_grad()
        loss_l, loss_c, loss_landm = criterion(out, priors, targets)
        loss = cfg['loc_weight'] * loss_l + loss_c + loss_landm
        loss.backward()
        optimizer.step()
        load_t1 = time.time()
        batch_time = load_t1 - load_t0
        eta = int(batch_time * (max_iter - iteration))

        # Log training metrics to WandB
        wandb.log({
            "epoch": epoch,
            "iteration": iteration,
            "loss/total": loss.item(),
            "loss/loc": loss_l.item(),
            "loss/cls": loss_c.item(),
            "loss/landm": loss_landm.item(),
            "lr": lr,
            "batch_time": batch_time,
        })

        print('Epoch:{}/{} || Epochiter: {}/{} || Iter: {}/{} || Loc: {:.4f} Cla: {:.4f} Landm: {:.4f} || LR: {:.8f} || Batchtime: {:.4f} s || ETA: {}'
              .format(epoch, max_epoch, (iteration % epoch_size) + 1,
              epoch_size, iteration + 1, max_iter, loss_l.item(), loss_c.item(), loss_landm.item(), lr, batch_time, str(datetime.timedelta(seconds=eta))))

        # Run validation at end of each epoch
        if (iteration + 1) % epoch_size == 0:
            print('Running validation...')
            val_total, val_loc, val_cls, val_landm = validate(val_loader)
            wandb.log({
                "epoch": epoch,
                "val_loss/total": val_total,
                "val_loss/loc": val_loc,
                "val_loss/cls": val_cls,
                "val_loss/landm": val_landm,
            })
            print('Validation || Epoch:{}/{} || Total: {:.4f} Loc: {:.4f} Cls: {:.4f} Landm: {:.4f}'
                  .format(epoch, max_epoch, val_total, val_loc, val_cls, val_landm))

            # Save best model
            if val_total < best_val_loss:
                best_val_loss = val_total
                best_path = save_folder + cfg['name'] + '_Best.pth'
                torch.save(net.state_dict(), best_path)
                print(f'  ** Best model saved (val_loss={val_total:.4f}) -> {best_path}')

    torch.save(net.state_dict(), save_folder + cfg['name'] + '_Final.pth')
    wandb.save(save_folder + cfg['name'] + '_Final.pth')
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Retinaface Training')
    parser.add_argument('--training_dataset', default='./data/train/label.txt', help='Training dataset directory')
    parser.add_argument('--val_dataset', default='./data/val/label.txt', help='Validation dataset directory')
    parser.add_argument('--network', default='mobile0.25', help='Backbone network mobile0.25 or resnet50')
    parser.add_argument('--num_workers', default=10, type=int, help='Number of workers used in dataloading')
    parser.add_argument('--batch_size', default=160, type=int, help='Batch size (default: from config)')
    parser.add_argument('--lr', '--learning-rate', default=1e-3, type=float, help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    parser.add_argument('--max_epoch', default=None, type=int, help='Max epochs (default: from config)')
    parser.add_argument('--resume_net', default=None, help='resume net for retraining')
    parser.add_argument('--resume_epoch', default=0, type=int, help='resume iter for retraining')
    parser.add_argument('--weight_decay', default=5e-4, type=float, help='Weight decay for SGD')
    parser.add_argument('--gamma', default=0.1, type=float, help='Gamma update for SGD')
    parser.add_argument('--save_folder', default='./weights/', help='Location to save checkpoint models')
    parser.add_argument('--wandb_project', default='retinaface', help='WandB project name')
    parser.add_argument('--wandb_run_name', default="vgg_top2", help='WandB run name (default: {network}_{YYYYMMDD})')

    args = parser.parse_args()

    run_training({
        'training_dataset': args.training_dataset,
        'val_dataset': args.val_dataset,
        'save_folder': args.save_folder,
        'network': args.network,
        'num_workers': args.num_workers,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'momentum': args.momentum,
        'max_epoch': args.max_epoch,
        'resume_net': args.resume_net,
        'resume_epoch': args.resume_epoch,
        'weight_decay': args.weight_decay,
        'gamma': args.gamma,
        'wandb_project': args.wandb_project,
        'wandb_run_name': args.wandb_run_name,
    })
