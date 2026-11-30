# MLP vs CNN vs Vision Transformer on MNIST, Fashion-MNIST and CIFAR-10

Compares three image-classifier families on three datasets: accuracy, precision, recall, F1, confusion matrices, parameters, MACs, model size, GPU memory, calibration, training and inference time. Extras: per-class F1, McNemar tests, augmentation bonus, ViT ablation, data efficiency, robustness, optional multi-seed.

## Contents
| Path | Description |
|---|---|
| `mlp_cnn_vit_comparison.ipynb` | Full notebook (run top to bottom) |
| `mlp_cnn_vit_comparison.py` | Same code as a plain script |
| `REPORT.md` | Report with tables, figures and discussion (auto-filled from this run) |
| `figures/` | Samples, learning curves, confusion matrices, correct/incorrect images, per-class F1, cost plots, augmentation, ablation, data efficiency, robustness |
| `models/` | Trained weights (`.pt`, PyTorch state_dict) for the main, augmentation, ablation and pretrained runs |
| `results/` | CSV / JSON tables for every study |
| `requirements.txt` | Python dependencies |

## How to run
1. Open the notebook in Google Colab and select a GPU runtime.
2. Optional smoke test: `QUICK = True` in Section 1, then set it back to `False`.
3. Run all cells. Datasets download automatically. Switches in Section 1: `RUN_BONUS`, `RUN_ABLATION`, `RUN_DATA_EFFICIENCY`, `RUN_ROBUSTNESS`, `RUN_MULTISEED` (off), `RUN_PRETRAINED` (off).
4. Local: `pip install -r requirements.txt && python mlp_cnn_vit_comparison.py`.

## Loading a trained model
```python
model = build_model("CNN", "CIFAR10")
model.load_state_dict(torch.load("models/CIFAR10_CNN_main_none_default.pt", map_location="cpu"))
model.eval()
```

## Settings used
Seed 42; batch size 128; epochs {'MNIST': 10, 'FashionMNIST': 15, 'CIFAR10': 30}; AdamW + One-Cycle LR; 90/10 train/validation split; device: cuda.
