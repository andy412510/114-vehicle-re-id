#!/bin/bash
# Watch the two in-flight patch-sweep runs (pr_0.05 on GPU0-3, pr_0.10 on GPU4-7).
# When BOTH have logged "Finished epoch  19" (= the 20th epoch, where model_best is
# saved), stop the whole sweep so it never continues past epoch 20 or advances to
# the next rate, then run the official-protocol evaluation (Test800/1600/2400,
# 10-trial avg) on each run's model_best.
set -u
cd /home/andy/main_code
PY=/home/andy/.conda/envs/pass/bin/python
ROOT=./log/patch_sweep

log_of() { echo "${ROOT}/pr_$1/VehicleID/pass_imagenet_lup/log.txt"; }
hit20()  { grep -q "Finished epoch  19" "$(log_of $1)" 2>/dev/null; }

echo "[$(date '+%F %T')] watcher armed: waiting for pr_0.05 AND pr_0.10 to reach epoch 20"
while ! { hit20 0.05 && hit20 0.10; }; do
    sleep 60
done
echo "[$(date '+%F %T')] both runs reached epoch 20 -> stopping sweep"

# [s]/[m] bracket so these patterns don't match this script's own command line
pkill -9 -f "run_patch_[s]weep.sh"  2>/dev/null
pkill -9 -f "train/[m]ain.py"       2>/dev/null
sleep 6
echo "[$(date '+%F %T')] sweep stopped; remaining train procs: $(pgrep -cf 'train/[m]ain.py')"

eval_one() {
    local rate=$1 gpu=$2
    local dir=${ROOT}/pr_${rate}/VehicleID/pass_imagenet_lup
    echo "[$(date '+%F %T')] EVAL START pr_${rate} (epoch-20 best) on GPU ${gpu}"
    $PY train/evaluate.py -d VehicleID --gpu ${gpu} -b 512 -j 16 \
        --resume ${dir}/model_best.pth.tar --logs-dir ${dir} \
        > ${ROOT}/pr_${rate}/eval20_console.txt 2>&1
    echo "[$(date '+%F %T')] EVAL DONE  pr_${rate} (exit $?)"
}

# both models eval in parallel on the freed GPU groups
eval_one 0.05 0,1,2,3 &
eval_one 0.10 4,5,6,7 &
wait

# collect results
SUM=${ROOT}/epoch20_eval_results.txt
{
    echo "===== patch-sweep epoch-20 evaluation ($(date '+%F %T')) ====="
    echo "config: batch 512, K=16, neg-dedup, eps 0.8, stopped at epoch 20"
    echo
    for rate in 0.05 0.10; do
        L=${ROOT}/pr_${rate}/VehicleID/pass_imagenet_lup/log.txt
        echo "--- patch-rate=${rate} ---"
        echo "  best mAP (<=20ep): $(grep 'Finished epoch' "$L" | tail -1)"
        echo "  Test800 : $(grep 'test800 average'  "$L" | tail -1)"
        echo "  Test1600: $(grep 'test1600 average' "$L" | tail -1)"
        echo "  Test2400: $(grep 'test2400 average' "$L" | tail -1)"
        echo "  weight:   ${ROOT}/pr_${rate}/VehicleID/pass_imagenet_lup/model_best.pth.tar"
        echo
    done
} > ${SUM}
echo "[$(date '+%F %T')] ALL DONE -> ${SUM}"
cat ${SUM}
