# -*- coding: utf-8 -*-
"""Stack top-5 ranking lists from several runs into one comparison figure.

Each --run is "label:directory", where the directory is a --vis-rank-dir
produced by train/evaluate.py.  One block per query, one row per run inside it,
so the same query can be read across models.  A green border marks a correct
match, red an incorrect one.

  python train/vis_rank_grid.py --out figs/rank_compare.pdf \
      --run 'Full:figs/rank/full' --run 'w/o L_anc:figs/rank/wo_anc' \
      --queries 0402_c012_00017695_0,0663_c010_00038475_0
"""
from __future__ import print_function, absolute_import
import argparse
import glob
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def stems(run_dir):
    return sorted(osp.splitext(osp.basename(p))[0]
                  for p in glob.glob(osp.join(run_dir, '*.png')))


def main():
    parser = argparse.ArgumentParser(description='ranking-list comparison grid')
    parser.add_argument('--run', action='append', required=True,
                        help='"label:dir", repeatable')
    parser.add_argument('--out', type=str, default='figs/rank_compare.pdf')
    parser.add_argument('--queries', type=str, default=None,
                        help='comma-separated query stems; default: all shared')
    parser.add_argument('--max-queries', type=int, default=4)
    args = parser.parse_args()

    runs = []
    for spec in args.run:
        label, _, run_dir = spec.rpartition(':')
        if not label:
            raise SystemExit('--run must be "label:dir", got {!r}'.format(spec))
        runs.append((label, run_dir))

    if args.queries:
        names = [q.strip() for q in args.queries.split(',') if q.strip()]
    else:
        common = set(stems(runs[0][1]))
        for _, d in runs[1:]:
            common &= set(stems(d))
        names = sorted(common)[:args.max_queries]
    if not names:
        raise SystemExit('no query is present in every run directory')
    print('{} queries x {} runs'.format(len(names), len(runs)))

    rows = len(names) * len(runs)
    fig, axes = plt.subplots(rows, 1, figsize=(9, 2.4 * rows), squeeze=False)

    r = 0
    for name in names:
        for label, run_dir in runs:
            ax = axes[r][0]
            ax.imshow(mpimg.imread(osp.join(run_dir, name + '.png')))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_ylabel(label, fontsize=9)
            for s in ax.spines.values():
                s.set_visible(False)
            r += 1

    fig.subplots_adjust(hspace=0.05)
    os.makedirs(osp.dirname(args.out) or '.', exist_ok=True)
    base, ext = osp.splitext(args.out)
    for e in {ext.lstrip('.') or 'pdf', 'png'}:
        p = '{}.{}'.format(base, e)
        fig.savefig(p, bbox_inches='tight', dpi=200)
        print('saved {}'.format(p))
    plt.close(fig)


if __name__ == '__main__':
    main()
