# Document Shadow Removal with Deep Learning and Text Preservation

CS-4212 Deep Learning and Neural Networks project by Mouhamadou Mbengue.

A U-Net is trained to turn a shadowed crop of a document photograph into its clean, shadow-free
version, using real paired photographs from the SD7K dataset. The experiment asks:

> Does adding an edge-preservation term to a reconstruction loss improve document shadow removal
> while preserving text details?

Status: complete. Three U-Nets trained (L1, and L1 + edge with λ = 7 and 30) and evaluated on 760
full-resolution test photos of 73 unseen pages. Results: [results/summary_sd7k.md](results/summary_sd7k.md).

| Method | PSNR (dB) | SSIM | Text edge error |
|---|---|---|---|
| Shadowed input | 16.17 | 0.9099 | 0.0128 |
| Classical | 20.77 | 0.9375 | 0.0124 |
| U-Net, L1 | 26.83 | 0.9589 | 0.0111 |
| U-Net, L1 + edge (λ = 7) | 27.06 | 0.9635 | 0.0105 |
| U-Net, L1 + edge (λ = 30) | 27.11 | 0.9680 | 0.0102 |

![metrics](results/fig_metrics_sd7k.png)

## Data

SD7K: Li, Z., Chen, X., Pun, C.-M., and Cun, X. (2023). *High-Resolution Document Shadow Removal via
A Large-Scale Real-World Dataset and A Frequency-Aware Shadow Erasing Net.* ICCV.
Download links are in the official repository: https://github.com/CXH-Research/DocShadow-SD7K

Images are not stored in this repository. Place the dataset under `data/SD7K/` with the official
`<split>/input/` and `<split>/target/` folders.

## Run everything (single file)

`code.py` contains the whole project: data checks, page-level split, crop list (`dataset.csv`),
U-Net, losses, training, classical baseline, full-page evaluation and figures.

```bash
python code.py --data data --out outputs          # full run (GPU recommended)
python code.py --quick                            # few-minute check that everything works
```

On Google Colab: open
[colab_run.ipynb](https://colab.research.google.com/github/mbengue0/document-shadow-removal/blob/main/colab_run.ipynb).

## Development scripts (earlier, split version)

```bash
pip install -r requirements.txt

# 1. Check every pair: decoding, sizes, alignment, page groups
python scripts/build_manifest.py --root data/SD7K --out manifests --limit 50   # small sample first

# 2. Split by page group (no page in two splits)
python scripts/make_split.py --manifest manifests/manifest.csv --out manifests/split.csv

# 3. Fixed list of 256x256 training/validation crops (the dataset "rows")
python scripts/make_crops.py --split manifests/split.csv --out manifests/crops.csv

# 4. Sanity check, then the experimental conditions (only --lambda-edge changes)
python train.py --crops manifests/crops.csv --overfit-steps 300 --out runs/overfit
python train.py --crops manifests/crops.csv --lambda-edge 0   --out runs/l1_seed0
python train.py --crops manifests/crops.csv --lambda-edge 0.5 --out runs/edge0.5_seed0
```

Code check on synthetic images (not project data): `python tests/smoke_test.py`

| File | Purpose |
|---|---|
| `src/model.py` | Compact U-Net, RGB in and out, residual output starting as the identity |
| `src/losses.py` | L1 loss and Sobel edge loss on luminance |
| `src/data.py` | Serves the crops listed in `crops.csv` |
| `train.py` | Training, validation, logging (`log.csv`) and checkpoint selection by validation L1 |

## References

Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional Networks for Biomedical
Image Segmentation. https://arxiv.org/abs/1505.04597

## AI assistance disclosure

In line with the course AI usage policy, an AI assistant (Claude, by Anthropic) was used to help
verify dataset sources, draft the data inspection script and organize project notes. Design choices,
review of the code and all reported results are the author's responsibility. This section will be
updated as the project progresses, stating where and how AI was used.
