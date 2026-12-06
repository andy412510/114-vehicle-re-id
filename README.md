# DGM: Dual-Granularity Memory for Unsupervised Vehicle Re-identification

DGM 是無監督車輛重識別方法，以 ViT-Small（PASS 預訓練）為 backbone，訓練時同時使用兩層記憶：

- **cluster-level memory**：每個 DBSCAN 偽標籤一個 prototype，對應 prototype contrast loss（L_pro）。
- **instance memory**：每張訓練影像一個 embedding，對應 anchor contrastive loss（L_anc）。正樣本從同一偽標籤中均勻抽取，負樣本挖掘 ν 個，每個偽群最多取一個。

## 1. 環境

Python 3.8、PyTorch 1.8.0、CUDA 11.1：

```bash
conda env create -f environment.yml
conda activate vehicle
```

核心套件：PyTorch 1.8.0、torchvision 0.9.0、faiss-gpu 1.7.2（Jaccard 距離）、scikit-learn（DBSCAN）、opencv-python、matplotlib。

硬體：論文的實驗使用 4 張 GTX 1080 Ti（11 GB），batch 512 由 DataParallel 平均分到 4 張卡。VeRi-776 訓練 40 個 epoch 約 7 小時。GPU 張數不同時 batch 的切法會改變，結果可能和論文有些微差異。

## 2. 資料與預訓練權重

```
data/
├── VeRi/
│   ├── image_train/
│   ├── image_query/
│   └── image_test/
└── VehicleID/
    ├── image/
    └── train_test_split/   # train_list.txt, test_list_800/1600/2400.txt
pretrain/
└── pass_imagenet_lup.pth
```

所需額外資訊: 
- VeRi-776 dataset
- VehicleID dataset
- PASS 預訓練 ViT-Small（`pass_imagenet_lup.pth`）：<https://github.com/CASIA-IVA-Lab/PASS-reID>

## 3. 訓練

```bash
DATA_DIR=./data PRETRAIN=./pretrain/pass_imagenet_lup.pth bash scripts/train_veri.sh
DATA_DIR=./data PRETRAIN=./pretrain/pass_imagenet_lup.pth bash scripts/train_vehicleid.sh
```

所有指令都要在 repo 根目錄執行，預設路徑 `./data`、`./pretrain`、`./log` 都是相對於根目錄。

`train/main.py` 的參數預設值就是 VeRi-776 的論文設定，資料和權重放在上面的位置時，直接執行 `python train/main.py` 即可。資料或權重在別的位置時，加上 `--data-dir <資料根目錄> -pp <權重路徑>`。VehicleID 改用 `python train/main.py -d VehicleID --epochs 60`。

GPU 預設 `0,1,2,3`，可用 `GPUS=4,5,6,7` 覆寫。兩支腳本都使用論文採用的設定：

| 參數 | 值 | 意義 |
|---|---|---|
| `-b` / `--num-instances` | 512 / 8 | 每個 batch 64 個偽標籤 × 8 張影像 |
| `-K` | 16 | L_anc 的負樣本數 ν |
| `--neg-dedup` | on | 每個偽群最多取一個負樣本 |
| `--pos-select` | `random` | 正樣本從同一偽標籤中均勻抽取 |
| `--patch-rate` | 0.0 | 關閉 ViT token 項，只留 L_anc + L_pro |
| `--eps` | 0.8 | DBSCAN 半徑（k-reciprocal Jaccard 距離，k1=30、k2=6） |
| `--epochs` | 40（VeRi）/ 60（VehicleID） | |

注意：`--loss-terms` 的預設值仍是 `anc,tok,pro`，token 項是靠 `--patch-rate 0.0`（預設值）關掉的，loss 和梯度都會歸零。不要把它改成非零值。`--neg-dedup` 預設開啟，要關掉時用 `--no-neg-dedup`。

checkpoint 和 log 會寫到 `log/<veri|vehicleid>/<dataset>/pass_imagenet_lup/`（用腳本時），直接執行 `python train/main.py` 則寫到 `log/<dataset>/pass_imagenet_lup/`。訓練結束時用 `model_best.pth.tar` 做最後測試，每個 query 的 top-5 ranking list 會存成圖片，放在 `ranking_list_vis/`（VeRi-776 共 1,678 張）。

預期結果（VeRi-776）：mAP 39.1、Rank-1 80.5、Rank-5 84.7、Rank-10 87.7。`cudnn.benchmark` 開啟，固定 seed 也不保證每次結果完全相同，重跑的 mAP 約落在 ±0.3 內。

## 4. 評估

- **VeRi-776**：訓練期間每 10 個 epoch 評估一次，結束時再用 `model_best.pth.tar` 評估一次。
- **VehicleID**：`scripts/train_vehicleid.sh` 訓練完會接著執行 `train/evaluate.py`，跑官方 protocol（test size 800 / 1600 / 2400，每個 test size 隨機抽 10 次 gallery 後取平均）。

單獨評估一個 checkpoint：

```bash
python train/evaluate.py -d VehicleID -b 512 --data-dir ./data \
  --resume <path>/model_best.pth.tar --logs-dir <path>
```

加上 `--vis-rank` 會輸出 top-5 ranking list（預設 10 個 query，平均分布在 query list 上，輸出到 `figs/rank`）。

## 5. 論文圖

- `train/vis_rank_grid.py`：兩個 checkpoint 的 top-5 ranking list 對照圖。
- `train/vis_t-sne.py --group-by paired`：ground-truth 與偽標籤的 t-SNE 對照圖。

## 6. 檔案結構

```
scripts/                 # 論文設定的啟動腳本
train/
├── main.py              # 訓練（每個 epoch：抽特徵 → Jaccard → DBSCAN → 建 prototype → 訓練）
├── evaluate.py          # 評估（含 VehicleID 官方 protocol）
└── TCMM/
    ├── models/cm.py     # ClusterMemory：L_pro、L_anc、兩層記憶的 momentum update
    ├── datasets/        # VeRi、VehicleID
    ├── utils/           # faiss Jaccard 距離、sampler、transforms
    └── evaluation_metrics/
```

## License

見 `LICENSE`。
