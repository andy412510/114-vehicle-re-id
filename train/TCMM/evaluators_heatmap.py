from __future__ import print_function, absolute_import
import torch
import os
import numpy as np
from .utils import to_torch
### vis_actmap ###
import torch.nn as nn
import torchvision
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm

PATCH_SIZE = 16


def mkdir_if_missing(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def _denormalize(img, self_norm=True):
    """(3, H, W) normalized tensor -> (H, W, 3) float array in [0, 1]."""
    if self_norm:
        mean = np.array([0.5, 0.5, 0.5])
        std = np.array([0.5, 0.5, 0.5])
    else:
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
    arr = img.detach().cpu().numpy().transpose(1, 2, 0)
    return np.clip(arr * std + mean, 0.0, 1.0)


def _overlay(rgb, attn, alpha=0.5, cmap='jet'):
    """Blend a single-channel attention map over an RGB image."""
    a = attn - attn.min()
    if a.max() > 0:
        a = a / a.max()
    heat = matplotlib.cm.get_cmap(cmap)(a)[..., :3]
    return np.clip((1.0 - alpha) * rgb + alpha * heat, 0.0, 1.0)


def attention_maps(model, img, patch_size=PATCH_SIZE):
    """Last-block self-attention of the class token over the patch tokens.

    Returns (nh, H, W) upsampled to the input resolution.  The token layout of
    this backbone is [cls, part1, part2, part3, token, patches...], hence the
    offset of 5 -- do not change it to 1.
    """
    m = model.module if isinstance(model, nn.DataParallel) else model
    w = img.shape[-2] - img.shape[-2] % patch_size
    h = img.shape[-1] - img.shape[-1] % patch_size
    img = img[..., :w, :h]
    w_featmap, h_featmap = w // patch_size, h // patch_size

    with torch.no_grad():
        y = m.forward_features(img)[-1]
        attentions = m.get_last_selfattention(y)

    nh = attentions.shape[1]
    attentions = attentions[0, :, 0, 5:].reshape(nh, w_featmap, h_featmap)
    attentions = nn.functional.interpolate(
        attentions.unsqueeze(0).float(), scale_factor=patch_size,
        mode="bilinear", align_corners=False)[0].cpu().numpy()
    return attentions


def vis_attention(tensor, fnames, model, out_dir='./vit_heatmap/',
                  self_norm=True, save_heads=True, alpha=0.5):
    """Save the input image, the head-averaged overlay and the per-head maps."""
    mkdir_if_missing(out_dir)
    saved = []
    for i in range(len(fnames)):
        fname = os.path.splitext(os.path.basename(fnames[i]))[0]
        img = tensor[i].unsqueeze(0)
        attentions = attention_maps(model, img)

        rgb = _denormalize(img[0], self_norm)
        plt.imsave(os.path.join(out_dir, fname + '_input.png'), rgb)

        mean_attn = attentions.mean(0)
        overlay_path = os.path.join(out_dir, fname + '_overlay.png')
        plt.imsave(overlay_path, _overlay(rgb, mean_attn, alpha=alpha))
        plt.imsave(os.path.join(out_dir, fname + '_attn_mean.png'), mean_attn,
                   cmap='jet')

        if save_heads:
            nh = attentions.shape[0]
            fig, axes = plt.subplots(1, nh, figsize=(1.6 * nh, 3.2))
            for j in range(nh):
                axes[j].imshow(_overlay(rgb, attentions[j], alpha=alpha))
                axes[j].set_title('head {}'.format(j), fontsize=8)
                axes[j].axis('off')
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, fname + '_heads.png'),
                        bbox_inches='tight', dpi=200)
            plt.close(fig)

        saved.append(overlay_path)
        print('  {} -> {}'.format(os.path.basename(fnames[i]), overlay_path))
    return saved
