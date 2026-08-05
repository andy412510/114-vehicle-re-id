#!/bin/bash
# VehicleID patch-rate sweep.
# Fresh 50-epoch training for --patch-rate = 0.05, 0.10, ... , 1.00 (20 runs).
# Config mirrors veID_512_113.sh: batch 512, K=16, neg-dedup, eps 0.8, PASS pretrain.
# Each rate:  (1) train to 50 epochs  -> record best mAP (evals at 10/20/30/40/50)
#             (2) evaluate model_best  -> official protocol Test800/1600/2400 (10-trial avg)
# Each rate gets its own --logs-dir so model_best.pth.tar / log.txt never collide.
# Two GPU queues run in parallel (0-3 and 4-7); rates are interleaved so partial
# results already span the full range.
set -u

PY=/home/andy/.conda/envs/pass/bin/python
cd /home/andy/main_code
DATA=/home/andy/ICASSP_data/data/
PRETRAIN=/home/andy/ICASSP_data/pretrain/PASS/pass_imagenet_lup.pth
ROOT=./log/patch_sweep
SUMMARY=${ROOT}/patch_sweep_results.txt

RATES=(0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 \
       0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.00)

mkdir -p ${ROOT}

run_one() {
    local rate=$1
    local gpu=$2
    local dir=${ROOT}/pr_${rate}/
    local logdir=${dir}VehicleID/pass_imagenet_lup
    mkdir -p ${logdir}

    # ---- (1) train to 50 epochs ----
    echo "[$(date '+%F %T')] TRAIN START patch-rate=${rate} on GPU ${gpu} -> ${dir}"
    $PY train/main.py \
        -b 512 \
        -d VehicleID \
        -K 16 \
        --neg-dedup \
        --patch-rate ${rate} \
        --gpu ${gpu} \
        -j 16 \
        --eps 0.8 \
        --epochs 50 \
        --logs-dir ${dir} \
        --data-dir ${DATA} \
        -pp ${PRETRAIN} \
        > ${dir}train_console.txt 2>&1
    local train_rc=$?
    echo "[$(date '+%F %T')] TRAIN DONE  patch-rate=${rate} (exit ${train_rc})"

    # ---- (2) official-protocol evaluation on the best model ----
    echo "[$(date '+%F %T')] EVAL  START patch-rate=${rate} on GPU ${gpu}"
    $PY train/evaluate.py \
        -d VehicleID \
        --gpu ${gpu} \
        -b 512 \
        -j 16 \
        --resume ${logdir}/model_best.pth.tar \
        --logs-dir ${logdir} \
        > ${dir}eval_console.txt 2>&1
    local eval_rc=$?
    echo "[$(date '+%F %T')] EVAL  DONE  patch-rate=${rate} (exit ${eval_rc})"

    # ---- (3) collect results into a per-rate summary block ----
    local best test800 test1600 test2400
    best=$(grep "Finished epoch" ${logdir}/log.txt 2>/dev/null | tail -1)
    test800=$(grep "test800 average"  ${logdir}/log.txt 2>/dev/null | tail -1)
    test1600=$(grep "test1600 average" ${logdir}/log.txt 2>/dev/null | tail -1)
    test2400=$(grep "test2400 average" ${logdir}/log.txt 2>/dev/null | tail -1)
    {
        echo "patch-rate=${rate}  train_exit=${train_rc}  eval_exit=${eval_rc}"
        echo "    best mAP (<=50ep): ${best:-<no Finished-epoch line>}"
        echo "    Test800 : ${test800:-<no test800 line>}"
        echo "    Test1600: ${test1600:-<no test1600 line>}"
        echo "    Test2400: ${test2400:-<no test2400 line>}"
        echo "    best_weight: ${logdir}/model_best.pth.tar"
        echo "    log:         ${logdir}/log.txt"
        echo ""
    } > ${dir}summary_block.txt
}

# queue A: GPUs 0-3  -> rates 0.05,0.15,0.25,...,0.95
worker_a() {
    for i in 0 2 4 6 8 10 12 14 16 18; do
        run_one ${RATES[$i]} 0,1,2,3
    done
}
# queue B: GPUs 4-7  -> rates 0.10,0.20,0.30,...,1.00
worker_b() {
    for i in 1 3 5 7 9 11 13 15 17 19; do
        run_one ${RATES[$i]} 4,5,6,7
    done
}

echo "===== VehicleID patch-rate sweep started $(date '+%F %T') ====="
worker_a &
A_PID=$!
worker_b &
B_PID=$!
wait ${A_PID} ${B_PID}

# ---- assemble the master summary in rate order ----
{
    echo "===== VehicleID patch-rate sweep results ($(date '+%F %T')) ====="
    echo "config: batch 512, K=16, neg-dedup, eps 0.8, 50 epochs, PASS pretrain"
    echo ""
    for r in "${RATES[@]}"; do
        cat ${ROOT}/pr_${r}/summary_block.txt 2>/dev/null \
            || echo "patch-rate=${r}  <no summary block>"
    done
} > ${SUMMARY}

echo "===== patch-rate sweep finished $(date '+%F %T') ====="
echo "summary written to ${SUMMARY}"
