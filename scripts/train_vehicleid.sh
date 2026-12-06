#!/bin/bash
# DGM on VehicleID, adopted configuration of the paper (same as VeRi, 60 epochs).
# Training evaluates on the default 800-id split. The official protocol
# (test sizes 800/1600/2400, 10 random gallery draws) runs afterwards via evaluate.py.
# Usage: DATA_DIR=/path/to/data PRETRAIN=/path/to/pass_imagenet_lup.pth bash scripts/train_vehicleid.sh
DATA_DIR=${DATA_DIR:-./data}
PRETRAIN=${PRETRAIN:-./pretrain/pass_imagenet_lup.pth}
GPUS=${GPUS:-0,1,2,3}

python train/main.py \
	-d VehicleID \
	-b 512 \
	-K 16 \
	--neg-dedup \
	--pos-select random \
	--patch-rate 0.0 \
	--eps 0.8 \
	--epochs 60 \
	--gpu $GPUS \
	-j 16 \
	--data-dir $DATA_DIR \
	-pp $PRETRAIN \
	--logs-dir ./log/vehicleid

python train/evaluate.py \
	-d VehicleID \
	-b 512 \
	--gpu $GPUS \
	-j 16 \
	--data-dir $DATA_DIR \
	--resume ./log/vehicleid/VehicleID/pass_imagenet_lup/model_best.pth.tar \
	--logs-dir ./log/vehicleid/VehicleID/pass_imagenet_lup
