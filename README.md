# U-Net with an ImageNet-Pretrained EfficientNetV2-S Encoder for Underwater Image Enhancement

Code, per-image results, and trained weights for the article
**"Underwater Image Enhancement Using U-Net with an ImageNet-Pretrained EfficientNetV2-Small Encoder"**
(A. P. Yulianto and M. E. Al Rivan, Universitas Multi Data Palembang; submitted to *INOVTEK Polbeng – Seri Informatika*).

## Contents

| Folder | Content |
|---|---|
| `notebooks/main_9_runs/` | The nine main training runs (AdamW, Adam, SGD with Nesterov momentum × seeds 42/43/44). One notebook per run, identical except for optimizer and seed. |
| `notebooks/revision/` | `REVISI_2_Latih.ipynb`: ablation (random / frozen encoder) and learning-rate search. `REVISI_1_Evaluasi.ipynb`: evaluation on validation, EUVP test_samples, UIEB, statistics, and figures. |
| `kode_revisi/` | Python modules used by the revision notebooks (`revisi_common.py` = data, model, metrics; `s00`–`s08` = evaluation steps; `s10` = training of the revision runs). |
| `results/` | All evaluation outputs: per-image CSVs (`per_citra/`), summary statistics (`05_statistik/`, `05_ringkasan_statistik.md`), near-duplicate check (`02_neardup/`), learning-rate search, and the figures used in the article. |
| `weights/` | Where to download the trained checkpoints (not stored in git). |

Comments and some file names are in Indonesian (e.g., *hasil* = results, *latih* = train, *per_citra* = per image).

## Setup

Experiments were run on Google Colab with an NVIDIA L4 GPU.

```
pip install -r requirements.txt
```

Main versions: Python 3.13, PyTorch 2.14.1, timm 1.0.31, pytorch-msssim 1.0.0, scikit-image 0.25.2, lpips, imagehash.

## Data (not included)

Datasets are **not redistributed** here. Download them from the official pages:

- **EUVP** (paired `underwater_imagenet`, `underwater_scenes`, `test_samples`, unpaired): https://irvlab.cs.umn.edu/resources/euvp-dataset
- **UIEB** (`raw-890`, `reference-890`, `challenging-60`): https://li-chongyi.github.io/proj_benchmark.html — academic, non-commercial use only; redistribution is forbidden by its authors.

Set the paths at the top of the notebooks (`PROJECT_DIR`, `ZIP_PATH`, UIEB folders) or in `kode_revisi/revisi_common.py` (dictionary `P`, function `set_paths`).

## Reproducing

1. Main runs: open each notebook in `notebooks/main_9_runs/` and run all cells (≈27 min per run on an L4).
2. Revision runs: `notebooks/revision/REVISI_2_Latih.ipynb` (ablation × 3 seeds, learning-rate search × 6).
3. Evaluation: `notebooks/revision/REVISI_1_Evaluasi.ipynb`, steps 00 → 07. Step 08 (model vs. identity):
   `python kode_revisi/s08_vs_identity.py results/per_citra results/05_statistik/08_vs_identity.csv`

Split: 5,885 EUVP pairs shuffled with `torch.randperm` (seed 42), first 20 % (1,177) = validation, 4,708 = training.

## Main settings

256 × 256 input, horizontal flip (p = 0.5), batch 128, 40 epochs, loss 0.7·L1 + 0.3·(1 − SSIM), encoder learning rate = 0.1 × decoder learning rate, weight decay 1e-4, ReduceLROnPlateau (0.5, patience 5), automatic mixed precision. Best checkpoint = lowest validation loss.

## License

Code: MIT (see `LICENSE`). Trained weights inherit the terms of the datasets they were trained on (EUVP) and of the ImageNet-pretrained `tf_efficientnetv2_s.in1k` weights from timm.

## Citation

```
A. P. Yulianto and M. E. Al Rivan, "Underwater Image Enhancement Using U-Net with an
ImageNet-Pretrained EfficientNetV2-Small Encoder," INOVTEK Polbeng - Seri Informatika, 2026 (under review).
```
