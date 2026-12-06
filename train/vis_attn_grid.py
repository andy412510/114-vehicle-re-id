# -*- coding: utf-8 -*-
"""Compose attention overlays from several runs into one comparison figure.

Each --run is "label:directory", where the directory is an --out-dir produced
by train/evaluate_heatmap.py.  Row 0 is the input image, one row per run below
it, one column per image.

  python train/vis_attn_grid.py --out figs/attn_compare.pdf \
      --run 'alpha=0 (L_tok off):figs/attn/alpha0.0' \
      --run 'alpha=0.4:figs/attn/alpha0.4'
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
    paths = sorted(glob.glob(osp.join(run_dir, '*_overlay.png')))
    return [osp.basename(p)[:-len('_overlay.png')] for p in paths]


def main():
    parser = argparse.ArgumentParser(description='attention comparison grid')
    parser.add_argument('--run', action='append', required=True,
                        help='"label:dir", repeatable')
    parser.add_argument('--out', type=str, default='figs/attn_compare.pdf')
    parser.add_argument('--no-input-row', action='store_true')
    args = parser.parse_args()

    runs = []
    for spec in args.run:
        label, _, run_dir = spec.rpartition(':')
        if not label:
            raise SystemExit('--run must be "label:dir", got {!r}'.format(spec))
        runs.append((label, run_dir))

    common = set(stems(runs[0][1]))
    for _, d in runs[1:]:
        common &= set(stems(d))
    names = sorted(common)
    if not names:
        raise SystemExit('no image is present in every run directory')
    print('{} images x {} runs'.format(len(names), len(runs)))

    rows = len(runs) + (0 if args.no_input_row else 1)
    fig, axes = plt.subplots(rows, len(names),
                             figsize=(1.5 * len(names), 3.0 * rows),
                             squeeze=False)

    r = 0
    if not args.no_input_row:
        for c, name in enumerate(names):
            axes[r][c].imshow(mpimg.imread(osp.join(runs[0][1], name + '_input.png')))
            axes[r][c].axis('off')
        axes[r][0].set_ylabel('input', fontsize=9)
        axes[r][0].axis('on')
        axes[r][0].set_xticks([]); axes[r][0].set_yticks([])
        for s_ in axes[r][0].spines.values():
            s_.set_visible(False)
        r += 1

    for label, run_dir in runs:
        for c, name in enumerate(names):
            axes[r][c].imshow(mpimg.imread(osp.join(run_dir, name + '_overlay.png')))
            axes[r][c].axis('off')
        axes[r][0].set_ylabel(label, fontsize=9)
        axes[r][0].axis('on')
        axes[r][0].set_xticks([]); axes[r][0].set_yticks([])
        for s in axes[r][0].spines.values():
            s.set_visible(False)
        r += 1

    fig.subplots_adjust(wspace=0.02, hspace=0.02)
    os.makedirs(osp.dirname(args.out) or '.', exist_ok=True)
    base, ext = osp.splitext(args.out)
    for e in {ext.lstrip('.') or 'pdf', 'png'}:
        p = '{}.{}'.format(base, e)
        fig.savefig(p, bbox_inches='tight', dpi=300)
        print('saved {}'.format(p))
    plt.close(fig)


if __name__ == '__main__':
    main()
