#!/bin/bash
# Official VehicleID protocol eval (test800/1600/2400, 10-trial avg) for all 5 K models.
# Two GPU groups run in parallel; jobs queued per group.
set -u
PY=/home/andy/.conda/envs/pass/bin/python
cd /home/andy/main_code

eval_one() {
    local K=$1
    local GPU=$2
    local dir=log/sparse_K${K}/VehicleID/pass_imagenet_lup
    echo "[$(date '+%F %T')] EVAL START K=${K} on GPU ${GPU}"
    $PY train/evaluate.py -d VehicleID --gpu ${GPU} -b 512 -j 16 \
        --resume ${dir}/model_best.pth.tar \
        --logs-dir ${dir} \
        > log/sparse_K${K}_eval_official.txt 2>&1
    echo "[$(date '+%F %T')] EVAL DONE  K=${K} (exit $?)"
}

# queue A: GPUs 0-3   -> K=8, K=32, K=2
( eval_one 8 0,1,2,3; eval_one 32 0,1,2,3; eval_one 2 0,1,2,3 ) &
A=$!
# queue B: GPUs 4-7   -> K=16, K=128
( eval_one 16 4,5,6,7; eval_one 128 4,5,6,7 ) &
B=$!
wait $A $B
echo "ALL EVAL DONE"
