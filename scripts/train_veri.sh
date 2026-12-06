#!/bin/bash
# DGM on VeRi-776, adopted configuration of the paper (39.1 mAP / 80.5 R1).
#   -K 16                nu = 16 mined negatives in L_anc
#   --neg-dedup          at most one negative per pseudo cluster
#   --pos-select random  positive drawn uniformly from the anchor's pseudo cluster
#   --patch-rate 0.0     disables the ViT token term (default --loss-terms still lists 'tok')
# Usage: DATA_DIR=/path/to/data PRETRAIN=/path/to/pass_imagenet_lup.pth bash scripts/train_veri.sh
DATA_DIR=${DATA_DIR:-./data}
PRETRAIN=${PRETRAIN:-./pretrain/pass_imagenet_lup.pth}
GPUS=${GPUS:-0,1,2,3}

python train/main.py \
	-d VeRi \
	-b 512 \
	-K 16 \
	--neg-dedup \
	--pos-select random \
	--patch-rate 0.0 \
	--eps 0.8 \
	--epochs 40 \
	--gpu $GPUS \
	-j 16 \
	--data-dir $DATA_DIR \
	-pp $PRETRAIN \
	--logs-dir ./log/veri
