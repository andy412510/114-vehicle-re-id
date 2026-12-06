# -*- coding: utf-8 -*-
from __future__ import print_function, absolute_import
import argparse
import os.path as osp
import random
import numpy as np
import sys
import time
from datetime import timedelta
import os
import torch
from torch import nn
from torch.backends import cudnn
from torch.utils.data import DataLoader
from TCMM import datasets, models
from TCMM.evaluators import Evaluator, extract_features, pairwise_distance, evaluate_all
from TCMM.utils.data import IterLoader
from TCMM.utils.data import transforms as T
from TCMM.utils.data.sampler import RandomMultipleGallerySampler
from TCMM.utils.data.preprocessor import Preprocessor
from TCMM.utils.logging import Logger
from TCMM.utils.serialization import load_checkpoint

start_epoch = best_mAP = 0


def get_data(name, data_dir):
    dataset = datasets.create(name, data_dir)
    return dataset


def get_train_loader(args, dataset, height, width, batch_size, workers,
                     num_instances, iters, trainset=None):
    if args.self_norm:
        normalizer = T.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5])
    else:
        normalizer = T.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

    train_transformer = T.Compose([
        T.Resize((height, width), interpolation=3),
        T.RandomHorizontalFlip(p=0.5),
        T.Pad(10),
        T.RandomCrop((height, width)),
        T.ToTensor(),
        normalizer,
        T.RandomErasing(probability=0.5, mean=[0.485, 0.456, 0.406])
    ])

    train_set = sorted(dataset.train) if trainset is None else sorted(trainset)
    rmgs_flag = num_instances > 0
    if rmgs_flag:
        sampler = RandomMultipleGallerySampler(train_set, num_instances)
    else:
        sampler = None
    train_loader = IterLoader(
        DataLoader(Preprocessor(train_set, root=dataset.images_dir, nv_root=dataset.images_dir, transform=train_transformer),
                   batch_size=batch_size, num_workers=workers, sampler=sampler,
                   shuffle=not rmgs_flag, pin_memory=True, drop_last=True), length=iters)  # shuffle=not rmgs_flag
    return train_loader


def get_test_loader(args, dataset, height, width, batch_size, workers, testset=None):
    if args.self_norm:
        normalizer = T.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5])
    else:
        normalizer = T.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

    test_transformer = T.Compose([
        T.Resize((height, width), interpolation=3),
        T.ToTensor(),
        normalizer
    ])

    if testset is None:
        testset = list(set(dataset.query) | set(dataset.gallery))

    test_loader = DataLoader(
        Preprocessor(testset, root=dataset.images_dir, transform=test_transformer),
        batch_size=batch_size, num_workers=workers,
        shuffle=False, pin_memory=True)

    return test_loader


def create_model(args):
    if 'resnet' in args.arch:
        model = models.create(args.arch, num_features=args.features, norm=True, dropout=args.dropout,
                num_classes=0, pooling_type=args.pooling_type,pretrained_path=args.pretrained_path)
    else:
        model = models.create(args.arch,img_size=(args.height,args.width),drop_path_rate=args.drop_path_rate
                , pretrained_path = args.pretrained_path,hw_ratio=args.hw_ratio, conv_stem=args.conv_stem, feat_fusion=args.feat_fusion, multi_neck=args.multi_neck)
    # use CUDA

    model.cuda()
    model = nn.DataParallel(model)
    return model


def main():
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True

    main_worker(args)


def main_worker(args):
    global start_epoch, best_mAP
    start_time = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    cudnn.benchmark = True

    # append so evaluating into an existing run dir never wipes its train log
    sys.stdout = Logger(osp.join(args.logs_dir, 'log.txt'), append=True)
    print("==========\nArgs:{}\n==========".format(args))

    # Create model
    model = create_model(args)
    print('==> Test with the best model:')
    checkpoint = load_checkpoint(args.resume)
    state_dict = checkpoint['state_dict']
    if any(k.startswith('module.') for k in state_dict):
        model.load_state_dict(state_dict)
    else:
        model.module.load_state_dict(state_dict)

    if args.dataset == 'VehicleID':
        # official VehicleID protocol (as in CLIP-ReID): for each test size,
        # gallery = one random image per id / query = the rest, averaged over
        # 10 random gallery draws
        for test_size in (800, 1600, 2400):
            print('\n==> VehicleID official protocol, test size: {}'.format(test_size))
            dataset = datasets.create(args.dataset, args.data_dir,
                                      test_size=test_size, official_split=True)
            test_loader = get_test_loader(args, dataset, args.height, args.width,
                                          args.batch_size, args.workers)
            # the query/gallery union is the whole test list on every trial;
            # only the split changes, so features are extracted once per size
            features, _ = extract_features(model, test_loader)
            rank1_list, rank5_list, mAP_list = [], [], []
            for trial in range(10):
                if trial > 0:
                    dataset.resplit_official()
                distmat, query_features, gallery_features = \
                    pairwise_distance(features, dataset.query, dataset.gallery)
                cmc_scores, mAP = evaluate_all(query_features, gallery_features, distmat,
                                               query=dataset.query, gallery=dataset.gallery,
                                               cmc_flag=True)
                print(' * trial {}: rank-1: {:4.1%}  rank-5: {:4.1%}  mAP: {:4.1%}'
                      .format(trial, cmc_scores[0], cmc_scores[4], mAP))
                rank1_list.append(cmc_scores[0])
                rank5_list.append(cmc_scores[4])
                mAP_list.append(mAP)
            print('\n * test{} average over 10 trials: rank-1: {:4.1%}  rank-5: {:4.1%}  mAP: {:4.1%}\n'
                  .format(test_size, np.mean(rank1_list), np.mean(rank5_list), np.mean(mAP_list)))
    else:
        print("==> Load unlabeled dataset")
        dataset = get_data(args.dataset, args.data_dir)
        test_loader = get_test_loader(args, dataset, args.height, args.width, args.batch_size, args.workers)
        evaluator = Evaluator(model)

        vis_rank_indices = None
        if args.vis_rank:
            if args.vis_rank_indices:
                vis_rank_indices = set(int(i) for i in args.vis_rank_indices.split(',')
                                       if i.strip() != '')
            else:
                # evenly spaced across the query list so the sample is not all
                # from one identity, and identical for every checkpoint
                vis_rank_indices = set(
                    np.linspace(0, len(dataset.query) - 1,
                                args.vis_rank_num).astype(int).tolist())
            print('==> rank-list visualization for {} queries -> {}'
                  .format(len(vis_rank_indices), args.vis_rank_dir))

        evaluator.evaluate(test_loader, dataset.query, dataset.gallery, cmc_flag=True,
                           vis_rank=args.vis_rank,
                           vis_rank_indices=vis_rank_indices,
                           vis_rank_dir=args.vis_rank_dir)

    end_time = time.monotonic()
    print('Total running time: ', timedelta(seconds=end_time - start_time))


if __name__ == '__main__':
    working_dir = osp.dirname(osp.abspath(__file__))
    parser = argparse.ArgumentParser(description="contrastive learning on unsupervised re-ID")
    # data
    parser.add_argument('-d', '--dataset', type=str, default='VeRi',  # market1501, VeRi, VehicleID
                        choices=datasets.names())
    parser.add_argument('--logs-dir', type=str, metavar='PATH',
                        default='/home/andy/main_code/log/VeRi/pass_imagenet_lup')
    parser.add_argument('--resume', type=str, metavar='PATH',
                        default='/home/andy/main_code/log/VeRi/pass_imagenet_lup/model_best.pth.tar')
    parser.add_argument('--gpu', type=str, default='0,1,2,3')
    parser.add_argument('-b', '--batch-size', type=int, default=2048)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('-pp', '--pretrained-path', type=str,
                        default=None)
    parser.add_argument('--data-dir', type=str, metavar='PATH',
                        default='/home/andy/ICASSP_data/data/')
    parser.add_argument('-j', '--workers', type=int, default=4)
    parser.add_argument('--height', type=int, default=256, help="input height")
    parser.add_argument('--width', type=int, default=128, help="input width")
    parser.add_argument('--num-instances', type=int, default=8,
                        help="each minibatch consist of "
                             "(batch_size // num_instances) identities, and "
                             "each i dentity has num_instances instances, "
                             "default: 0 (NOT USE)")
    # model
    parser.add_argument('-a', '--arch', type=str, default='vit_small',
                        choices=models.names())
    parser.add_argument('--features', type=int, default=0)
    parser.add_argument('--dropout', type=float, default=0)
    #vit
    parser.add_argument('--drop-path-rate', type=float, default=0.3)
    parser.add_argument('--hw-ratio', type=int, default=2)
    parser.add_argument('--self-norm', default=True)
    parser.add_argument('--conv-stem', action="store_true")
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--print-freq', type=int, default=20)
    parser.add_argument('--eval-step', type=int, default=10)
    parser.add_argument('--pooling-type', type=str, default='gem')
    parser.add_argument('--feat-fusion', type=str, default='cat')
    parser.add_argument('--multi-neck', action="store_true")
    parser.add_argument('--use-hard', default=True)
    # ranking-list visualization
    parser.add_argument('--vis-rank', action='store_true',
                        help="save top-5 ranking lists (green border = match)")
    parser.add_argument('--vis-rank-num', type=int, default=10,
                        help="how many queries to plot, spread evenly over the query list")
    parser.add_argument('--vis-rank-indices', type=str, default=None,
                        help="comma-separated query indices, overrides --vis-rank-num")
    parser.add_argument('--vis-rank-dir', type=str, default='figs/rank',
                        help="output directory for the ranking lists")
    main()
