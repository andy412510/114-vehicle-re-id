# -*- coding: utf-8 -*-
"""ViT attention-map visualization for a given checkpoint.

Saves, per image: the (de-normalized) input, the class-token attention of the
last block averaged over heads as a jet overlay, and a per-head strip.

Requires -a vit_small_heatmap: that module is identical to vit_small except
that it can return the last block's attention, so an ordinary vit_small
checkpoint loads into it unchanged.

Example -- alpha = 0 (L_tok off) vs. alpha = 0.4, same images:

  IMGS=$(ls /home/andy/ICASSP_data/data/VeRi/image_query/*.jpg | head -4 | paste -sd,)
  python train/evaluate_heatmap.py -a vit_small_heatmap -d VeRi \
      --resume log/veri_stage2/pr0.0/VeRi/pass_imagenet_lup/model_best.pth.tar \
      --vis-images "$IMGS" --out-dir figs/attn/alpha0.0
"""
from __future__ import print_function, absolute_import
import argparse
import os
import os.path as osp
import random
import sys
import time
from datetime import timedelta

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.backends import cudnn

from TCMM import datasets, models
from TCMM.evaluators_heatmap import vis_attention
from TCMM.utils.data import transforms as T
from TCMM.utils.logging import Logger
from TCMM.utils.serialization import load_checkpoint


def build_transform(args):
    if args.self_norm:
        normalizer = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    else:
        normalizer = T.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
    return T.Compose([
        T.Resize((args.height, args.width), interpolation=3),
        T.ToTensor(),
        normalizer,
    ])


def create_model(args):
    if 'resnet' in args.arch:
        model = models.create(args.arch, num_features=args.features, norm=True,
                              dropout=args.dropout, num_classes=0,
                              pooling_type=args.pooling_type,
                              pretrained_path=args.pretrained_path)
    else:
        model = models.create(args.arch, img_size=(args.height, args.width),
                              drop_path_rate=args.drop_path_rate,
                              pretrained_path=args.pretrained_path,
                              hw_ratio=args.hw_ratio, conv_stem=args.conv_stem,
                              feat_fusion=args.feat_fusion,
                              multi_neck=args.multi_neck)
    model.cuda()
    if len([g for g in args.gpu.split(',') if g.strip() != '']) > 1:
        # NOTE: forward() constructs a fresh cuda BatchNorm1d per call, which
        # can deadlock inside DataParallel's replica threads.  Visualization
        # runs are tiny, so a single GPU is both faster and safe.
        model = nn.DataParallel(model)
    return model

def load_weights(model, resume):
    """Load a checkpoint into `model`, which may or may not be DataParallel."""
    checkpoint = load_checkpoint(resume)
    state_dict = checkpoint['state_dict']
    wrapped = isinstance(model, nn.DataParallel)
    has_prefix = any(k.startswith('module.') for k in state_dict)
    if wrapped and not has_prefix:
        model.module.load_state_dict(state_dict)
    elif not wrapped and has_prefix:
        model.load_state_dict({k[len('module.'):]: v for k, v in state_dict.items()})
    else:
        model.load_state_dict(state_dict)
    return model



def resolve_images(args):
    """Explicit --vis-images, else the first --num-images queries of the set."""
    if args.vis_images:
        paths = [p.strip() for p in args.vis_images.split(',') if p.strip()]
        missing = [p for p in paths if not osp.isfile(p)]
        if missing:
            raise SystemExit('image not found: {}'.format(missing))
        return paths

    dataset = datasets.create(args.dataset, args.data_dir)
    query = sorted(dataset.query)
    step = max(1, len(query) // args.num_images)
    return [query[i * step][0] for i in range(args.num_images)]


def main_worker(args):
    start_time = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    cudnn.benchmark = True

    os.makedirs(args.out_dir, exist_ok=True)
    sys.stdout = Logger(osp.join(args.out_dir, 'log.txt'), append=True)
    print("==========\nArgs:{}\n==========".format(args))

    paths = resolve_images(args)
    print('==> {} image(s) to visualize'.format(len(paths)))

    transform = build_transform(args)
    imgs = torch.stack([transform(Image.open(p).convert('RGB')) for p in paths]).cuda()

    model = create_model(args)
    print('==> Load checkpoint: {}'.format(args.resume))
    load_weights(model, args.resume)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    print('==> Visualizing attention into {}'.format(args.out_dir))
    vis_attention(imgs, paths, model, out_dir=args.out_dir,
                  self_norm=args.self_norm, save_heads=not args.no_heads,
                  alpha=args.alpha)

    print('Total running time: ',
          timedelta(seconds=time.monotonic() - start_time))


def main():
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
    main_worker(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ViT attention-map visualization")
    # data
    parser.add_argument('-d', '--dataset', type=str, default='VeRi',
                        choices=datasets.names())
    parser.add_argument('--data-dir', type=str, metavar='PATH',
                        default='/home/andy/ICASSP_data/data/')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--height', type=int, default=256, help="input height")
    parser.add_argument('--width', type=int, default=128, help="input width")
    # visualization
    parser.add_argument('--resume', type=str, metavar='PATH', required=True,
                        help="checkpoint to visualize")
    parser.add_argument('--out-dir', type=str, default='figs/attn')
    parser.add_argument('--vis-images', type=str, default=None,
                        help="comma-separated image paths")
    parser.add_argument('--num-images', type=int, default=4,
                        help="when --vis-images is absent, sample this many queries")
    parser.add_argument('--alpha', type=float, default=0.5,
                        help="overlay blend weight for the attention map")
    parser.add_argument('--no-heads', action='store_true',
                        help="skip the per-head strip")
    # model
    parser.add_argument('-a', '--arch', type=str, default='vit_small_heatmap',
                        choices=models.names())
    parser.add_argument('-pp', '--pretrained-path', type=str, default=None)
    parser.add_argument('--features', type=int, default=0)
    parser.add_argument('--dropout', type=float, default=0)
    parser.add_argument('--drop-path-rate', type=float, default=0.3)
    parser.add_argument('--hw-ratio', type=int, default=2)
    parser.add_argument('--self-norm', default=True)
    parser.add_argument('--conv-stem', action="store_true")
    parser.add_argument('--pooling-type', type=str, default='gem')
    parser.add_argument('--feat-fusion', type=str, default='cat')
    parser.add_argument('--multi-neck', action="store_true")
    parser.add_argument('--seed', type=int, default=1)
    main()
