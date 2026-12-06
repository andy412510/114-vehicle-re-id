# -*- coding: utf-8 -*-
"""Ablation sweep curves for the VeRi-776 experiments.

Two figures:

  * nu in L_anc  (alpha fixed at 0.4)  -> figs/ablation_nu[_controlled]
  * alpha in L_tok (nu fixed at 8)     -> figs/ablation_alpha[_controlled]

Two sets of numbers are available via --protocol:

  paper       values exactly as printed in experiment.md tab:veri-nu and
              tab:veri-alpha.  The optimum row of both tables carries the
              dagger, i.e. it is the adopted 60-epoch run WITH the Jaccard ban
              list (39.2 mAP), spliced into a table whose other rows are
              40-epoch runs WITHOUT it.  The figure therefore shows that point
              as a spike rather than as the top of an inverted U.

  controlled  the same-protocol 40-epoch, no-ban-list numbers from
              VERI_RESULTS.md (nu=8 / alpha=0.4 -> 38.1).  Every point then
              comes from one protocol and the inverted U in nu is genuine.

No GPU or checkpoint is needed:  python train/vis_gamma_figure.py
"""
from __future__ import print_function, absolute_import
import argparse
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

# --- data ------------------------------------------------------------------
# (x, mAP, Rank-1); Rank-5/Rank-10 are in the tables but unused here.

# experiment.md, tab:veri-nu
NU_PAPER = [(1, 35.9, 76.8), (2, 36.7, 77.6), (4, 37.5, 79.3), (8, 39.2, 80.5),
            (16, 37.8, 79.0), (32, 37.7, 78.4), (64, 37.6, 78.6), (128, 36.0, 77.9)]
# VERI_RESULTS.md section 1, all rows 40 epochs / no ban list
NU_CONTROLLED = [(1, 35.9, 76.8), (2, 36.7, 77.6), (4, 37.5, 79.3), (8, 38.1, 79.4),
                 (16, 37.8, 79.0), (32, 37.7, 78.4), (64, 37.6, 78.6), (128, 36.0, 77.9)]
NU_ADOPTED = 8

# experiment.md, tab:veri-alpha
ALPHA_PAPER = [(0.0, 37.9, 79.0), (0.1, 37.0, 78.7), (0.2, 37.9, 79.0),
               (0.3, 36.9, 78.3), (0.4, 39.2, 80.5), (0.5, 37.9, 79.7),
               (0.6, 37.5, 79.7), (0.7, 37.6, 79.2), (0.8, 37.5, 79.0),
               (0.9, 37.7, 78.9), (1.0, 37.7, 79.6)]
# VERI_RESULTS.md section 2
ALPHA_CONTROLLED = [(0.0, 37.9, 79.0), (0.1, 37.0, 78.7), (0.2, 37.9, 79.0),
                    (0.3, 36.9, 78.3), (0.4, 38.1, 79.4), (0.5, 37.9, 79.7),
                    (0.6, 37.5, 79.7), (0.7, 37.6, 79.2), (0.8, 37.5, 79.0),
                    (0.9, 37.7, 78.9), (1.0, 37.7, 79.6)]
ALPHA_ADOPTED = 0.4

MAP_COLOR = '#1f4e79'
RANK1_COLOR = '#c0504d'
STAR = dict(marker='*', markersize=18, linestyle='none', zorder=5)


def _save(fig, out_base):
    os.makedirs(osp.dirname(out_base) or '.', exist_ok=True)
    for ext in ('pdf', 'png'):
        path = '{}.{}'.format(out_base, ext)
        fig.savefig(path, bbox_inches='tight', dpi=300)
        print('saved {}'.format(path))
    plt.close(fig)


def _twin_axes(x, mAP, rank1, xlabel, adopted_idx, log2_x=False,
               extra_marker_idx=None, extra_label=None):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(x, mAP, marker='o', markersize=5, color=MAP_COLOR, label='mAP')
    ax.plot([x[adopted_idx]], [mAP[adopted_idx]], color=MAP_COLOR, **STAR)

    ax2 = ax.twinx()
    ax2.plot(x, rank1, marker='s', markersize=4, linestyle='--',
             color=RANK1_COLOR, label='Rank-1')
    ax2.plot([x[adopted_idx]], [rank1[adopted_idx]], color=RANK1_COLOR, **STAR)

    if extra_marker_idx is not None:
        ax.plot([x[extra_marker_idx]], [mAP[extra_marker_idx]], marker='X',
                markersize=9, linestyle='none', markerfacecolor='none',
                markeredgecolor='#444444', markeredgewidth=1.5, zorder=6,
                label=extra_label)

    if log2_x:
        ax.set_xscale('log', base=2)
        ax.set_xticks(x)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

    ax.set_xlabel(xlabel)
    ax.set_ylabel('mAP (%)', color=MAP_COLOR)
    ax2.set_ylabel('Rank-1 (%)', color=RANK1_COLOR)
    ax.tick_params(axis='y', colors=MAP_COLOR)
    ax2.tick_params(axis='y', colors=RANK1_COLOR)
    ax.grid(True, linestyle=':', alpha=0.6)

    # headroom so the legend above the axes never sits on the curves
    handles, labels = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(handles + h2, labels + l2, loc='lower center',
              bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=8,
              ncol=len(handles + h2))
    return fig


def plot_nu(rows, out_base):
    nu = [r[0] for r in rows]
    mAP = [r[1] for r in rows]
    rank1 = [r[2] for r in rows]
    adopted = nu.index(NU_ADOPTED)
    fig = _twin_axes(nu, mAP, rank1, r'$\nu$ (negatives per anchor)',
                     adopted, log2_x=True)
    fig.axes[0].annotate(r'$\nu=8$', xy=(nu[adopted], mAP[adopted]),
                         xytext=(10, -4), textcoords='offset points',
                         ha='left', fontsize=9, color=MAP_COLOR)
    _save(fig, out_base)


def plot_alpha(rows, out_base):
    alpha = [r[0] for r in rows]
    mAP = [r[1] for r in rows]
    rank1 = [r[2] for r in rows]
    adopted = alpha.index(ALPHA_ADOPTED)
    zero = alpha.index(0.0)
    fig = _twin_axes(alpha, mAP, rank1, r'$\alpha$ (patch-token negative rate)',
                     adopted, extra_marker_idx=zero,
                     extra_label=r'$\alpha=0$ ($\mathcal{L}_{\mathrm{tok}}$ off)')
    fig.axes[0].annotate(r'$\alpha=0.4$', xy=(alpha[adopted], mAP[adopted]),
                         xytext=(-8, 6), textcoords='offset points',
                         ha='right', fontsize=9, color=MAP_COLOR)
    _save(fig, out_base)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ablation sweep curves')
    parser.add_argument('--out-dir', type=str, default='figs')
    parser.add_argument('--protocol', type=str, default='both',
                        choices=['paper', 'controlled', 'both'])
    args = parser.parse_args()

    want = ['paper', 'controlled'] if args.protocol == 'both' else [args.protocol]
    for proto in want:
        suffix = '' if proto == 'paper' else '_controlled'
        nu_rows = NU_PAPER if proto == 'paper' else NU_CONTROLLED
        al_rows = ALPHA_PAPER if proto == 'paper' else ALPHA_CONTROLLED
        plot_nu(nu_rows, osp.join(args.out_dir, 'ablation_nu' + suffix))
        plot_alpha(al_rows, osp.join(args.out_dir, 'ablation_alpha' + suffix))
