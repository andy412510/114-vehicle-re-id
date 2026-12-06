# market1501, VeRi, VehicleID
#
python train/main.py \
	-b 512 \
	-d VeRi \
	-K 8 \
	--neg-dedup \
	--patch-rate 0.4 \
	--gpu 0,1,2,3 \
	--eps 0.8 \
	--epochs 40 \
	--logs-dir ./log/k8_w_neg_wo_banlist \
	--data-dir /home/andy/ICASSP_data/data/ \
	-pp /home/andy/ICASSP_data/pretrain/PASS/pass_imagenet_lup.pth \
