#!/bin/bash
# VeRi K-sweep: fresh 60-epoch training for K = 8, 16, 2, 4.
# Based on veri_512_113.sh (batch 512, neg-dedup, eps 0.8, PASS pretrain),
# but epochs forced to 60 per request (script default was 50).
# Each K gets its own --logs-dir so model_best.pth.tar never collides.
# Two GPU groups run in parallel; jobs are queued per group.
set -u

PY=/home/andy/.conda/envs/pass/bin/python
cd /home/andy/main_code
DATA=/home/andy/ICASSP_data/data/
PRETRAIN=/home/andy/ICASSP_data/pretrain/PASS/pass_imagenet_lup.pth
SUMMARY=log/veri_K_sweep_results.txt

run_one() {
    local K=$1
    local GPU=$2
    local dir=./log/veri_K${K}/
    local logdir=${dir}VeRi/pass_imagenet_lup
    echo "[$(date '+%F %T')] START K=${K} on GPU ${GPU} -> ${dir}"
    $PY train/main.py \
        -b 512 \
        -d VeRi \
        -K ${K} \
        --neg-dedup \
        --patch-rate 0.4 \
        --gpu ${GPU} \
        -j 16 \
        --eps 0.8 \
        --epochs 60 \
        --logs-dir ${dir} \
        --data-dir ${DATA} \
        -pp ${PRETRAIN} \
        > log/veri_K${K}_console.txt 2>&1
    local rc=$?
    echo "[$(date '+%F %T')] DONE  K=${K} (exit ${rc})"
    local best
    best=$(grep "Finished epoch" ${logdir}/log.txt 2>/dev/null | tail -1)
    {
        echo "K=${K}  (exit ${rc})  best_weight: ${logdir}/model_best.pth.tar"
        echo "    ${best:-<no Finished-epoch line found>}"
    } >> ${SUMMARY}
}

# queue A: GPUs 0-3  -> K=8, K=2
worker_a() {
    run_one 8 0,1,2,3
    run_one 2 0,1,2,3
}
# queue B: GPUs 4-7  -> K=16, K=4
worker_b() {
    run_one 16 4,5,6,7
    run_one 4  4,5,6,7
}

echo "===== VeRi K-sweep started $(date '+%F %T') =====" > ${SUMMARY}
worker_a &
A_PID=$!
worker_b &
B_PID=$!
wait ${A_PID} ${B_PID}
echo "===== VeRi K-sweep finished $(date '+%F %T') =====" >> ${SUMMARY}
echo "ALL DONE"
