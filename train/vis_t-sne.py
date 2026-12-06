# -*- coding: utf-8 -*-
"""t-SNE of the learned embeddings for a given checkpoint.

--group-by decides what a colour means:

  pid      ground-truth identity.  The --num-groups identities with the most
           images are embedded (or --pid-select spread for an unbiased sample).
  cluster  the DBSCAN pseudo label the method assigns itself.  Clustering runs
           over the WHOLE split with the training recipe (k-reciprocal Jaccard
           distance, eps, min_samples=4), then the --num-groups largest clusters
           are embedded.  Anything less would invent clusters the model never
           trained on.
  both     emits <out>_gt.* and <out>_cluster.* from a single feature pass.

A silhouette score on the raw 768-d features is printed for each panel, so a
caption need not rest on eyeballing the scatter.

Group selection depends on the dataset and the checkpoint only, never on the
plot, so two checkpoints stay comparable side by side.

--split train embeds the split DBSCAN actually clusters, and is where the
effect of L_anc shows up: on the VeRi test subset the full model and the run
without L_anc score 0.207 vs 0.200 silhouette (indistinguishable), on the train
split 0.410 vs 0.353.

Ground truth vs. the model's own pseudo labels, one feature pass:

  python train/vis_t-sne.py -d VeRi --split train --group-by both \
      --num-groups 10 --eps 0.8 \
      --resume log/VeRi/pass_imagenet_lup/mAP39_k8.pth.tar \
      --out figs/tsne_pseudo.pdf

Full model vs. the run without L_anc, ground truth only:

  python train/vis_t-sne.py -d VeRi --split train --pid-select spread \
      --num-groups 10 \
      --resume log/veri_stage1/K8/VeRi/pass_imagenet_lup/model_best.pth.tar \
      --out figs/tsne_train_full.pdf
"""
from __future__ import print_function, absolute_import
import argparse
import os
import os.path as osp
import random
import numpy as np
import sys
import time
from datetime import timedelta
from collections import Counter

import torch
from torch import nn
from torch.backends import cudnn
from torch.utils.data import DataLoader
from sklearn.cluster import DBSCAN

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openTSNE import TSNE

from TCMM import datasets, models
from TCMM.evaluators import extract_features
from TCMM.utils.data import transforms as T
from TCMM.utils.data.preprocessor import Preprocessor
from TCMM.utils.logging import Logger
from TCMM.utils.serialization import load_checkpoint
from TCMM.utils.faiss_rerank import compute_jaccard_distance

# tab10-like, readable in print and distinguishable in greyscale ordering
PID_COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd',
              '#8c564b', '#e377c2', '#17becf', '#bcbd22', '#000000',
              '#393b79', '#843c39']
NOISE_COLOR = '#bbbbbb'  # the 'other' bucket for groups too rare to colour


def get_data(name, data_dir):
    return datasets.create(name, data_dir)


def get_test_loader(args, dataset, height, width, batch_size, workers, testset=None):
    if args.self_norm:
        normalizer = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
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

    return DataLoader(
        Preprocessor(testset, root=dataset.images_dir, transform=test_transformer),
        batch_size=batch_size, num_workers=workers,
        shuffle=False, pin_memory=True)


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
                              feat_fusion=args.feat_fusion, multi_neck=args.multi_neck)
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


def select_pids(testset, args):
    """Pick the identities to plot.  Depends on the dataset only."""
    if args.vis_pids:
        pids = [int(p) for p in args.vis_pids.split(',') if p.strip() != '']
        return pids

    counts = Counter(pid for _, pid, _ in testset)
    # most images first; ties broken by pid so the choice is deterministic
    if args.pid_select == 'spread':
        # every k-th identity by pid, so the sample is not biased towards the
        # best-photographed vehicles the way "most images" is
        ordered = sorted(counts)
        step = max(1, len(ordered) // args.num_groups)
        return [ordered[i * step] for i in range(args.num_groups)]
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [pid for pid, _ in ranked[:args.num_groups]]


def plot_embedding(embedding, colour_ids, legend_ids, out_path, title=None):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    unique = sorted(set(colour_ids))
    for k in unique:
        mask = np.array([c == k for c in colour_ids])
        colour = NOISE_COLOR if k == -1 else PID_COLORS[unique.index(k) % len(PID_COLORS)]
        label = 'other' if k == -1 else str(legend_ids[k])
        ax.scatter(embedding[mask, 0], embedding[mask, 1], s=6, alpha=0.75,
                   c=colour, label=label, rasterized=True, linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=11)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), frameon=False,
              fontsize=7, ncol=min(6, len(unique)), markerscale=2,
              columnspacing=0.8, handletextpad=0.1)

    os.makedirs(osp.dirname(out_path) or '.', exist_ok=True)
    base, ext = osp.splitext(out_path)
    for e in {ext.lstrip('.') or 'pdf', 'png'}:
        path = '{}.{}'.format(base, e)
        fig.savefig(path, bbox_inches='tight', dpi=300)
        print('saved {}'.format(path))
    plt.close(fig)


def embed(feat, args):
    print('Running t-SNE on {} features...'.format(len(feat)))
    # NOTE: openTSNE's parallel Barnes-Hut gradient thrashes at this problem
    # size -- n_jobs=1 measured 15x faster than n_jobs=4 on 1462x768 features.
    tsne = TSNE(perplexity=args.perplexity, metric="euclidean",
                n_jobs=args.n_jobs, random_state=args.seed, verbose=True)
    return np.asarray(tsne.fit(feat.numpy()))


def colour_from_groups(group_ids, max_colours=None):
    """Map arbitrary group ids to colour slots; rare groups fall into `other`."""
    if max_colours is None or len(set(group_ids)) <= max_colours:
        order = sorted(set(group_ids))
    else:
        counts = Counter(group_ids)
        order = sorted(g for g, _ in sorted(counts.items(),
                                            key=lambda kv: (-kv[1], kv[0]))[:max_colours])
    remap = {g: i for i, g in enumerate(order)}
    colour_ids = [remap.get(g, -1) for g in group_ids]
    legend_ids = {i: g for g, i in remap.items()}
    return colour_ids, legend_ids


def run_panel(feat, group_ids, out_path, args, title=None, embedding=None,
              max_colours=None):
    """t-SNE the given features and colour them by `group_ids`."""
    colour_ids, legend_ids = colour_from_groups(group_ids, max_colours)

    # an objective handle on how separated the groups are, so the figure's
    # caption does not have to rest on eyeballing the scatter
    from sklearn.metrics import silhouette_score
    sil = silhouette_score(feat.numpy(), np.array(group_ids), metric='cosine')
    print('==> silhouette score on the 768-d features: {:.4f}'.format(sil))

    if embedding is None:
        embedding = embed(feat, args)
    plot_embedding(embedding, colour_ids, legend_ids, out_path, title=title)
    return embedding


def main_worker(args):
    start_time = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    cudnn.benchmark = True

    os.makedirs(args.logs_dir, exist_ok=True)
    sys.stdout = Logger(osp.join(args.logs_dir, 'log.txt'), append=True)
    print("==========\nArgs:{}\n==========".format(args))

    print("==> Load unlabeled dataset")
    dataset = get_data(args.dataset, args.data_dir)
    if args.split == 'train':
        # the split DBSCAN actually clusters, and the one the cluster-count
        # argument in the paper is about
        items = list(dataset.train)
    else:
        items = list(set(dataset.query) | set(dataset.gallery))

    model = create_model(args)
    print('==> Load checkpoint: {}'.format(args.resume))
    load_weights(model, args.resume)

    want_gt = args.group_by in ('pid', 'both')
    want_cluster = args.group_by in ('cluster', 'both', 'paired')
    base, ext = osp.splitext(args.out)
    ext = ext or '.pdf'

    if want_cluster:
        # Pseudo labels must come from clustering the WHOLE split, exactly as
        # training does -- DBSCAN over a hand-picked subset would invent
        # different clusters and say nothing about the labels the model trained
        # on.  This is the expensive path: all 37,778 VeRi train images.
        loader = get_test_loader(args, dataset, args.height, args.width,
                                 args.batch_size, args.workers, testset=sorted(items))
        features, labels = extract_features(model, loader, cluster_features=False)
        order = [f for f, _, _ in sorted(items)]
        all_feat = torch.cat([features[f].unsqueeze(0) for f in order], 0)
        all_pids = np.array([int(labels[f]) for f in order])

        print('Clustering criterion: eps: {:.3f}'.format(args.eps))
        rerank_dist = compute_jaccard_distance(all_feat, k1=args.k1, k2=args.k2)
        cluster = DBSCAN(eps=args.eps, min_samples=4, metric='precomputed', n_jobs=-1)
        pseudo = cluster.fit_predict(rerank_dist)
        del rerank_dist
        n_cluster = len(set(pseudo)) - (1 if -1 in pseudo else 0)
        n_outlier = int((pseudo == -1).sum())
        print('==> DBSCAN over the whole {} split: {} clusters, {} outliers'
              .format(args.split, n_cluster, n_outlier))

        if args.group_by == 'paired':
            # Same points in both panels, same t-SNE layout: the left is what
            # the labels should be, the right is what the method inferred.  Any
            # colour that breaks apart or merges between the two panels is a
            # pseudo-label error, readable point by point.
            counts = Counter(all_pids.tolist())
            top_pids = [p for p, _ in sorted(counts.items(),
                                             key=lambda kv: (-kv[1], kv[0]))
                        [:args.num_groups]]
            print('==> top {} ground-truth identities (id: size): {}'
                  .format(len(top_pids), [(p, counts[p]) for p in top_pids]))
            gmask = np.isin(all_pids, top_pids)
            sub = all_feat[torch.from_numpy(gmask)]
            print('==> {} images across those identities'.format(int(gmask.sum())))

            emb = run_panel(sub, [int(p) for p in all_pids[gmask]],
                            base + '_gt' + ext, args, title=args.title)
            sub_pseudo = [int(c) for c in pseudo[gmask]]
            print('==> those images carry {} distinct pseudo labels'
                  .format(len(set(sub_pseudo))))
            # keep the full labelling so merge/fragmentation statements in the
            # paper can be counted rather than read off the scatter
            np.savez(base + '_labels.npz', pids=all_pids, pseudo=pseudo,
                     plotted=gmask)
            run_panel(sub, sub_pseudo, base + '_pseudo' + ext, args,
                      title=args.title, embedding=emb,
                      max_colours=args.num_groups)
            print('Total running time: ',
                  timedelta(seconds=time.monotonic() - start_time))
            return

        sizes = Counter(int(c) for c in pseudo if c != -1)
        top = [c for c, _ in sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0]))
               [:args.num_groups]]
        print('==> top {} clusters (id: size): {}'
              .format(len(top), [(c, sizes[c]) for c in top]))
        mask = np.isin(pseudo, top)
        print('==> {} images across those clusters'.format(int(mask.sum())))
        run_panel(all_feat[torch.from_numpy(mask)],
                  [int(c) for c in pseudo[mask]],
                  base + '_cluster' + ext, args, title=args.title)

        if want_gt:
            # reuse the features already extracted
            counts = Counter(all_pids.tolist())
            top_pids = [p for p, _ in sorted(counts.items(),
                                             key=lambda kv: (-kv[1], kv[0]))
                        [:args.num_groups]]
            print('==> top {} ground-truth identities (id: size): {}'
                  .format(len(top_pids), [(p, counts[p]) for p in top_pids]))
            gmask = np.isin(all_pids, top_pids)
            print('==> {} images across those identities'.format(int(gmask.sum())))
            run_panel(all_feat[torch.from_numpy(gmask)],
                      [int(p) for p in all_pids[gmask]],
                      base + '_gt' + ext, args, title=args.title)
        print('Total running time: ',
              timedelta(seconds=time.monotonic() - start_time))
        return

    # ground-truth only: embed just the selected identities, which is cheap
    pids = select_pids(items, args)
    print('==> visualising {} identities: {}'.format(len(pids), pids))
    subset = [item for item in items if item[1] in set(pids)]
    print('==> {} images across those identities'.format(len(subset)))

    loader = get_test_loader(args, dataset, args.height, args.width,
                             args.batch_size, args.workers, testset=subset)
    features, labels = extract_features(model, loader, cluster_features=False)
    fnames = list(features.keys())
    feat = torch.stack([features[f] for f in fnames])
    run_panel(feat, [int(labels[f]) for f in fnames], args.out, args,
              title=args.title)
    print('Total running time: ',
          timedelta(seconds=time.monotonic() - start_time))


def main():
    args = parser.parse_args()
    if args.num_vis_pids is not None:
        args.num_groups = args.num_vis_pids
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
    main_worker(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="t-SNE of test-set embeddings")
    # data
    parser.add_argument('-d', '--dataset', type=str, default='VeRi',
                        choices=datasets.names())
    parser.add_argument('--data-dir', type=str, metavar='PATH',
                        default='/home/andy/ICASSP_data/data/')
    parser.add_argument('--logs-dir', type=str, metavar='PATH', default='figs')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('-b', '--batch-size', type=int, default=256)
    parser.add_argument('-j', '--workers', type=int, default=4)
    parser.add_argument('--height', type=int, default=256, help="input height")
    parser.add_argument('--width', type=int, default=128, help="input width")
    # visualization
    parser.add_argument('--resume', type=str, metavar='PATH', required=True,
                        help="checkpoint to visualize")
    parser.add_argument('--out', type=str, default='figs/tsne.pdf')
    parser.add_argument('--title', type=str, default=None)
    parser.add_argument('--split', type=str, default='test',
                        choices=['test', 'train'],
                        help="embed the test split (query+gallery) or the train split")
    parser.add_argument('--group-by', type=str, default='pid',
                        choices=['pid', 'cluster', 'both', 'paired'],
                        help="colour by ground-truth identity, by the DBSCAN "
                             "pseudo label the method itself produces, or emit "
                             "both panels from one feature extraction; "
                             "'paired' plots the same points twice in one "
                             "layout, by identity and by pseudo label")
    parser.add_argument('--num-groups', type=int, default=10,
                        help="how many identities / clusters to plot")
    parser.add_argument('--num-vis-pids', type=int, default=None,
                        help="deprecated alias of --num-groups")
    parser.add_argument('--vis-pids', type=str, default=None,
                        help="comma-separated identities, overrides --num-vis-pids")
    parser.add_argument('--pid-select', type=str, default='most-images',
                        choices=['most-images', 'spread'],
                        help="how --num-vis-pids identities are chosen")
    parser.add_argument('--perplexity', type=float, default=30)
    parser.add_argument('--n-jobs', type=int, default=1,
                        help="openTSNE threads; >1 is much slower at this scale")
    # model
    parser.add_argument('-a', '--arch', type=str, default='vit_small',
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
    # DBSCAN (used by --group-by cluster/both)
    parser.add_argument('--eps', type=float, default=0.8,
                        help="max neighbor distance for DBSCAN")
    parser.add_argument('--k1', type=int, default=30,
                        help="hyperparameter for jaccard distance")
    parser.add_argument('--k2', type=int, default=6,
                        help="hyperparameter for jaccard distance")
    main()
