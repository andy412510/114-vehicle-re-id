#!/bin/bash
# Continuation of the VeRi sweep: run K=2 and K=4 at 50 epochs (per request),
# after the still-running K=8 / K=16 (60 epochs) finish and free their GPUs.
# K=8 uses GPU 0-3, K=16 uses GPU 4-7; K=2 reuses 0-3, K=4 reuses 4-7.
set -u

PY=/home/andy/.conda/envs/pass/bin/python
cd /home/andy/main_code
DATA=/home/andy/ICASSP_data/data/
PRETRAIN=/home/andy/ICASSP_data/pretrain/PASS/pass_imagenet_lup.pth
SUMMARY=log/veri_K_sweep_results.txt

wait_done() {  # $1 = console file to watch for the end-of-run marker
    until grep -q "Total running time" "$1" 2>/dev/null; do sleep 30; done
}

run_one() {  # $1=K  $2=GPU
    local K=$1 GPU=$2
    local dir=./log/veri_K${K}/
    local logdir=${dir}VeRi/pass_imagenet_lup
    echo "[$(date '+%F %T')] START K=${K} (50 epochs) on GPU ${GPU}"
    $PY train/main.py \
        -b 512 -d VeRi -K ${K} --neg-dedup --patch-rate 0.4 \
        --gpu ${GPU} -j 16 --eps 0.8 --epochs 50 \
        --logs-dir ${dir} --data-dir ${DATA} -pp ${PRETRAIN} \
        > log/veri_K${K}_console.txt 2>&1
    echo "[$(date '+%F %T')] DONE  K=${K} (exit $?)"
}

# GPU 0-3 chain: wait for K=8 to finish, then K=2 (50 epochs)
( wait_done log/veri_K8_console.txt;  run_one 2 0,1,2,3 ) &
A=$!
# GPU 4-7 chain: wait for K=16 to finish, then K=4 (50 epochs)
( wait_done log/veri_K16_console.txt; run_one 4 4,5,6,7 ) &
B=$!
wait $A $B

# consolidate best mAP for all four settings
{
    echo "===== VeRi K-sweep results (K8/K16=60ep, K2/K4=50ep)  $(date '+%F %T') ====="
    for K in 8 16 2 4; do
        best=$(grep "Finished epoch" log/veri_K${K}/VeRi/pass_imagenet_lup/log.txt 2>/dev/null | tail -1)
        echo "K=${K}  best_weight: log/veri_K${K}/VeRi/pass_imagenet_lup/model_best.pth.tar"
        echo "    ${best:-<no Finished-epoch line>}"
    done
} > ${SUMMARY}
echo "ALL DONE" >> log/veri_K_sweep_driver.txt
echo "ALL DONE"
