# market1501, VeRi, VehicleID
#
# 續跑（resume）：訓練意外中斷時，加上 --resume 指向該次實驗的 checkpoint，
#   --resume ./log/VehicleID/pass_imagenet_lup/checkpoint.pth.tar \
# 注意 --logs-dir 等其他參數需與原本那次執行相同，log 會接續寫入同一個目錄。
python train/main.py \
	-b 512 \
	-d VehicleID \
	-K 16 \
	--patch-rate 0.4 \
	--gpu 4,5,6,7 \
	-j 16 \
	--eps 0.8 \
	--epochs 40 \
	--logs-dir ./log/k16_w_neg_wo_banlist/ \
	--data-dir /home/andy/ICASSP_data/data/ \
	-pp /home/andy/ICASSP_data/pretrain/PASS/pass_imagenet_lup.pth \
	--neg-dedup \
	#--resume ./log/test1_sparse_K4/VehicleID/pass_imagenet_lup/checkpoint.pth.tar
