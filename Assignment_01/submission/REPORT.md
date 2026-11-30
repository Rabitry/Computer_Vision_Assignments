# Performance Comparison of MLP, CNN and Vision Transformer Image Classifiers on MNIST, Fashion-MNIST and CIFAR-10

## 1. Introduction and objective
This report compares an MLP, a CNN and a Vision Transformer (ViT) on MNIST (handwritten digits), Fashion-MNIST (clothing items) and CIFAR-10 (natural images). Metrics: accuracy, precision, recall, F1, confusion matrices, parameter count, MACs per image, model size, peak GPU memory, calibration (ECE), training time and inference time. Additional studies: per-class F1 and McNemar significance tests, a data-augmentation bonus (CIFAR-10), a ViT ablation, data efficiency, robustness to test-time perturbations and (optionally) multi-seed repeats.

## 2. Datasets and preprocessing
MNIST (60,000 train / 10,000 test, 28x28 grey), Fashion-MNIST (60,000 / 10,000, 28x28 grey, 10 clothing classes) and CIFAR-10 (50,000 / 10,000, 32x32 RGB, 10 classes). 10 % of each training set was held out for validation (seed 42); the test set was used once for final evaluation. Images were standardised per channel with the training mean/std. Samples: `figures/samples_MNIST.png`, `figures/samples_FashionMNIST.png`, `figures/samples_CIFAR10.png`.

## 3. Models and training
- **MLP:** Flatten -> 1024 -> 512 -> 256 -> 10 with BatchNorm, ReLU, Dropout 0.3.
- **CNN:** three blocks of (Conv3x3-BN-ReLU) x2 + MaxPool with 32/64/128 channels, global average pooling, linear classifier.
- **ViT (from scratch):** patch 4, embedding 128, 6 pre-norm encoder layers, 4 heads, MLP dim 256, [CLS] token, learnable positional embeddings.
- **Training:** AdamW + One-Cycle LR (max LR MLP 0.001, CNN 0.002, ViT 0.001), batch 128, epochs {'MNIST': 10, 'FashionMNIST': 15, 'CIFAR10': 30}, best-validation checkpoint, device: cuda.

## 4. Results

**MNIST - quality**

| model | test acc | precision | recall | f1 | ECE | best val acc | train-test gap |
|---|---|---|---|---|---|---|---|
| CNN | 0.9955 | 0.9955 | 0.9955 | 0.9955 | 0.0019 | 0.9958 | 0.0042 |
| MLP | 0.9861 | 0.9862 | 0.9860 | 0.9861 | 0.0055 | 0.9848 | 0.0087 |
| ViT | 0.9845 | 0.9845 | 0.9843 | 0.9844 | 0.0055 | 0.9833 | 0.0072 |

**MNIST - cost**

| model | params | MMACs/img | size (MB) | train (s) | s/epoch | infer (ms/img) | peak GPU (MB) | epochs to 98% best |
|---|---|---|---|---|---|---|---|---|
| CNN | 288,170 | 29.13 | 1.17 | 127.3 | 12.73 | 0.0389 | 218 | 3 |
| MLP | 1,466,122 | 1.46 | 5.89 | 123.2 | 12.32 | 0.0093 | 48 | 2 |
| ViT | 805,130 | 43.26 | 3.25 | 176.1 | 17.60 | 0.0588 | 328 | 5 |

![curves MNIST](figures/learning_curves_MNIST.png)

![confusion MNIST](figures/confusion_MNIST.png)

**FashionMNIST - quality**

| model | test acc | precision | recall | f1 | ECE | best val acc | train-test gap |
|---|---|---|---|---|---|---|---|
| CNN | 0.9366 | 0.9369 | 0.9366 | 0.9367 | 0.0368 | 0.9425 | 0.0608 |
| MLP | 0.9024 | 0.9025 | 0.9024 | 0.9023 | 0.0262 | 0.9065 | 0.0363 |
| ViT | 0.8961 | 0.8961 | 0.8961 | 0.8960 | 0.0301 | 0.8993 | 0.0268 |

**FashionMNIST - cost**

| model | params | MMACs/img | size (MB) | train (s) | s/epoch | infer (ms/img) | peak GPU (MB) | epochs to 98% best |
|---|---|---|---|---|---|---|---|---|
| CNN | 288,170 | 29.13 | 1.17 | 185.8 | 12.38 | 0.0371 | 218 | 5 |
| MLP | 1,466,122 | 1.46 | 5.89 | 172.2 | 11.48 | 0.0049 | 48 | 7 |
| ViT | 805,130 | 43.26 | 3.25 | 262.3 | 17.48 | 0.0620 | 328 | 10 |

![curves FashionMNIST](figures/learning_curves_FashionMNIST.png)

![confusion FashionMNIST](figures/confusion_FashionMNIST.png)

**CIFAR10 - quality**

| model | test acc | precision | recall | f1 | ECE | best val acc | train-test gap |
|---|---|---|---|---|---|---|---|
| CNN | 0.8615 | 0.8615 | 0.8615 | 0.8614 | 0.0894 | 0.8722 | 0.1371 |
| MLP | 0.5959 | 0.5989 | 0.5959 | 0.5970 | 0.1386 | 0.6020 | 0.2038 |
| ViT | 0.7534 | 0.7519 | 0.7534 | 0.7521 | 0.1233 | 0.7662 | 0.1499 |

**CIFAR10 - cost**

| model | params | MMACs/img | size (MB) | train (s) | s/epoch | infer (ms/img) | peak GPU (MB) | epochs to 98% best |
|---|---|---|---|---|---|---|---|---|
| CNN | 288,746 | 38.63 | 1.17 | 359.6 | 11.99 | 0.0522 | 405 | 20 |
| MLP | 3,809,034 | 3.80 | 15.26 | 335.0 | 11.16 | 0.0048 | 96 | 19 |
| ViT | 811,146 | 58.00 | 3.27 | 528.6 | 17.61 | 0.0777 | 421 | 21 |

![curves CIFAR10](figures/learning_curves_CIFAR10.png)

![confusion CIFAR10](figures/confusion_CIFAR10.png)


![accuracy vs cost](figures/accuracy_vs_cost.png)

![cross-dataset](figures/cross_dataset_heatmap.png)

### Per-class F1

![per-class F1](figures/per_class_f1.png)

### Most-confused class pairs

| dataset | model | true_class | predicted_as | count |
|---|---|---|---|---|
| MNIST | MLP | 5 | 3 | 8 |
| MNIST | MLP | 9 | 4 | 7 |
| MNIST | MLP | 7 | 2 | 6 |
| MNIST | CNN | 9 | 4 | 7 |
| MNIST | CNN | 3 | 5 | 5 |
| MNIST | CNN | 5 | 3 | 4 |
| MNIST | ViT | 4 | 9 | 14 |
| MNIST | ViT | 6 | 0 | 9 |
| MNIST | ViT | 3 | 5 | 8 |
| FashionMNIST | MLP | Shirt | T-shirt/top | 105 |
| FashionMNIST | MLP | T-shirt/top | Shirt | 95 |
| FashionMNIST | MLP | Shirt | Pullover | 86 |
| FashionMNIST | CNN | T-shirt/top | Shirt | 81 |
| FashionMNIST | CNN | Shirt | T-shirt/top | 76 |
| FashionMNIST | CNN | Coat | Shirt | 61 |
| FashionMNIST | ViT | Shirt | T-shirt/top | 113 |
| FashionMNIST | ViT | Coat | Pullover | 95 |
| FashionMNIST | ViT | T-shirt/top | Shirt | 92 |
| CIFAR10 | MLP | dog | cat | 237 |
| CIFAR10 | MLP | cat | dog | 204 |
| CIFAR10 | MLP | truck | automobile | 152 |
| CIFAR10 | CNN | dog | cat | 113 |
| CIFAR10 | CNN | cat | dog | 102 |
| CIFAR10 | CNN | truck | automobile | 48 |
| CIFAR10 | ViT | cat | dog | 179 |
| CIFAR10 | ViT | dog | cat | 147 |
| CIFAR10 | ViT | deer | horse | 95 |

### McNemar significance tests (paired test-set predictions)

| dataset | model_A | model_B | A_right_B_wrong | A_wrong_B_right | chi2 | p_value | significant | better |
|---|---|---|---|---|---|---|---|---|
| MNIST | MLP | CNN | 14 | 108 | 70.89 | 0.0 | True | CNN |
| MNIST | CNN | ViT | 127 | 17 | 82.51 | 0.0 | True | CNN |
| MNIST | MLP | ViT | 90 | 74 | 1.37 | 0.2415 | False | MLP |
| FashionMNIST | MLP | CNN | 214 | 556 | 151.01 | 0.0 | True | CNN |
| FashionMNIST | CNN | ViT | 612 | 207 | 199.29 | 0.0 | True | CNN |
| FashionMNIST | MLP | ViT | 377 | 314 | 5.56 | 0.0183 | True | MLP |
| CIFAR10 | MLP | CNN | 405 | 3061 | 2033.76 | 0.0 | True | CNN |
| CIFAR10 | CNN | ViT | 1651 | 570 | 525.17 | 0.0 | True | CNN |
| CIFAR10 | MLP | ViT | 719 | 2294 | 822.26 | 0.0 | True | ViT |

### Bonus: data augmentation (CIFAR-10)

| model | augmentation | test_acc | f1 | final_train_acc | gen_gap | epochs_to_98pct | train_time_s |
|---|---|---|---|---|---|---|---|
| CNN | none | 0.8615 | 0.8614 | 0.9986 | 0.1371 | 20 | 359.6133 |
| CNN | basic | 0.8791 | 0.879 | 0.9276 | 0.0485 | 19 | 544.2569 |
| CNN | strong | 0.8767 | 0.8762 | 0.8297 | -0.047 | 20 | 998.2255 |
| ViT | none | 0.7534 | 0.7521 | 0.9033 | 0.1499 | 21 | 528.5654 |
| ViT | basic | 0.7885 | 0.7868 | 0.8103 | 0.0218 | 23 | 641.9629 |
| ViT | strong | 0.7673 | 0.7645 | 0.6938 | -0.0735 | 25 | 1112.6025 |

![augmentation](figures/augmentation_study.png)

### ViT ablation (CIFAR-10)

| variant | params | test_acc | f1 | train_time_s | inf_ms_per_img | epochs_to_98pct | delta_acc_vs_baseline |
|---|---|---|---|---|---|---|---|
| default | 811146 | 0.7534 | 0.7521 | 528.5654 | 0.0777 | 21 | 0.0 |
| no_pos | 802826 | 0.665 | 0.6641 | 539.9415 | 0.0808 | 21 | -0.0884 |
| patch8 | 823434 | 0.6793 | 0.6793 | 477.3414 | 0.0415 | 18 | -0.0741 |
| depth3 | 413706 | 0.7408 | 0.7389 | 416.0059 | 0.0607 | 22 | -0.0126 |

![ablation](figures/vit_ablation.png)

### Data efficiency (fraction of training data)

| dataset | model | train_fraction | n_train | test_acc | f1 | retention | train_time_s |
|---|---|---|---|---|---|---|---|
| MNIST | MLP | 0.05 | 2700 | 0.9437 | 0.9432 | 0.957 | 17.7954 |
| MNIST | MLP | 0.1 | 5400 | 0.9608 | 0.9605 | 0.9743 | 22.9038 |
| MNIST | MLP | 0.25 | 13500 | 0.9746 | 0.9744 | 0.9883 | 41.05 |
| MNIST | MLP | 0.5 | 27000 | 0.9814 | 0.9813 | 0.9952 | 66.8425 |
| MNIST | MLP | 1.0 | 54000 | 0.9861 | 0.9861 | 1.0 | 123.2233 |
| MNIST | CNN | 0.05 | 2700 | 0.9864 | 0.9862 | 0.9909 | 18.7282 |
| MNIST | CNN | 0.1 | 5400 | 0.9904 | 0.9903 | 0.9949 | 24.0354 |
| MNIST | CNN | 0.25 | 13500 | 0.9937 | 0.9937 | 0.9982 | 43.4317 |
| MNIST | CNN | 0.5 | 27000 | 0.9945 | 0.9944 | 0.999 | 71.717 |
| MNIST | CNN | 1.0 | 54000 | 0.9955 | 0.9955 | 1.0 | 127.3232 |
| MNIST | ViT | 0.05 | 2700 | 0.6507 | 0.6454 | 0.6609 | 21.5874 |
| MNIST | ViT | 0.1 | 5400 | 0.8606 | 0.8577 | 0.8741 | 30.9175 |
| MNIST | ViT | 0.25 | 13500 | 0.9503 | 0.9498 | 0.9653 | 58.0944 |
| MNIST | ViT | 0.5 | 27000 | 0.9728 | 0.9725 | 0.9881 | 98.2974 |
| MNIST | ViT | 1.0 | 54000 | 0.9845 | 0.9844 | 1.0 | 176.0577 |
| FashionMNIST | MLP | 0.05 | 2700 | 0.8392 | 0.8387 | 0.93 | 27.7219 |
| FashionMNIST | MLP | 0.1 | 5400 | 0.8582 | 0.858 | 0.951 | 35.1678 |
| FashionMNIST | MLP | 0.25 | 13500 | 0.8762 | 0.876 | 0.971 | 58.759 |
| FashionMNIST | MLP | 0.5 | 27000 | 0.888 | 0.8878 | 0.984 | 98.4811 |
| FashionMNIST | MLP | 1.0 | 54000 | 0.9024 | 0.9023 | 1.0 | 172.2244 |
| FashionMNIST | CNN | 0.05 | 2700 | 0.8744 | 0.8741 | 0.9336 | 29.0013 |
| FashionMNIST | CNN | 0.1 | 5400 | 0.8951 | 0.895 | 0.9557 | 37.1884 |
| FashionMNIST | CNN | 0.25 | 13500 | 0.9117 | 0.9115 | 0.9734 | 62.1892 |
| FashionMNIST | CNN | 0.5 | 27000 | 0.9237 | 0.9234 | 0.9862 | 105.486 |
| FashionMNIST | CNN | 1.0 | 54000 | 0.9366 | 0.9367 | 1.0 | 185.7872 |
| FashionMNIST | ViT | 0.05 | 2700 | 0.7719 | 0.7698 | 0.8614 | 33.7539 |
| FashionMNIST | ViT | 0.1 | 5400 | 0.8167 | 0.8136 | 0.9114 | 44.8459 |
| FashionMNIST | ViT | 0.25 | 13500 | 0.8572 | 0.8566 | 0.9566 | 82.7732 |
| FashionMNIST | ViT | 0.5 | 27000 | 0.8816 | 0.881 | 0.9838 | 144.4482 |
| FashionMNIST | ViT | 1.0 | 54000 | 0.8961 | 0.896 | 1.0 | 262.3162 |
| CIFAR10 | MLP | 0.05 | 2250 | 0.4065 | 0.4061 | 0.6822 | 53.5652 |
| CIFAR10 | MLP | 0.1 | 4500 | 0.4443 | 0.4428 | 0.7456 | 68.9858 |
| CIFAR10 | MLP | 0.25 | 11250 | 0.5028 | 0.5027 | 0.8438 | 110.7793 |
| CIFAR10 | MLP | 0.5 | 22500 | 0.5516 | 0.5512 | 0.9257 | 180.3214 |
| CIFAR10 | MLP | 1.0 | 45000 | 0.5959 | 0.597 | 1.0 | 335.0121 |
| CIFAR10 | CNN | 0.05 | 2250 | 0.6248 | 0.6262 | 0.7252 | 57.2708 |
| CIFAR10 | CNN | 0.1 | 4500 | 0.6949 | 0.6944 | 0.8066 | 74.3905 |
| CIFAR10 | CNN | 0.25 | 11250 | 0.7886 | 0.7881 | 0.9154 | 117.2595 |
| CIFAR10 | CNN | 0.5 | 22500 | 0.826 | 0.8257 | 0.9588 | 200.5165 |
| CIFAR10 | CNN | 1.0 | 45000 | 0.8615 | 0.8614 | 1.0 | 359.6133 |
| CIFAR10 | ViT | 0.05 | 2250 | 0.4236 | 0.4247 | 0.5623 | 67.846 |
| CIFAR10 | ViT | 0.1 | 4500 | 0.4948 | 0.4951 | 0.6568 | 92.6891 |
| CIFAR10 | ViT | 0.25 | 11250 | 0.5858 | 0.5855 | 0.7775 | 161.6555 |
| CIFAR10 | ViT | 0.5 | 22500 | 0.6594 | 0.6595 | 0.8752 | 293.4152 |
| CIFAR10 | ViT | 1.0 | 45000 | 0.7534 | 0.7521 | 1.0 | 528.5654 |

![data efficiency](figures/data_efficiency.png)

### Robustness to test-time perturbations

| dataset | model | perturbation | clean_acc | perturbed_acc | acc_drop_pts |
|---|---|---|---|---|---|
| MNIST | MLP | noise s=0.2 | 0.986 | 0.892 | 9.4 |
| MNIST | MLP | noise s=0.4 | 0.986 | 0.545 | 44.1 |
| MNIST | MLP | shift 3px | 0.986 | 0.259 | 72.75 |
| MNIST | MLP | rotate 15deg | 0.986 | 0.958 | 2.81 |
| MNIST | MLP | blur s=1.5 | 0.986 | 0.958 | 2.83 |
| MNIST | MLP | occlusion 8px | 0.986 | 0.867 | 11.91 |
| MNIST | CNN | noise s=0.2 | 0.996 | 0.323 | 67.24 |
| MNIST | CNN | noise s=0.4 | 0.996 | 0.139 | 85.66 |
| MNIST | CNN | shift 3px | 0.996 | 0.981 | 1.42 |
| MNIST | CNN | rotate 15deg | 0.996 | 0.985 | 1.05 |
| MNIST | CNN | blur s=1.5 | 0.996 | 0.831 | 16.48 |
| MNIST | CNN | occlusion 8px | 0.996 | 0.867 | 12.82 |
| MNIST | ViT | noise s=0.2 | 0.984 | 0.865 | 11.91 |
| MNIST | ViT | noise s=0.4 | 0.984 | 0.241 | 74.33 |
| MNIST | ViT | shift 3px | 0.984 | 0.345 | 63.94 |
| MNIST | ViT | rotate 15deg | 0.984 | 0.955 | 2.96 |
| MNIST | ViT | blur s=1.5 | 0.984 | 0.957 | 2.77 |
| MNIST | ViT | occlusion 8px | 0.984 | 0.878 | 10.69 |
| FashionMNIST | MLP | noise s=0.2 | 0.902 | 0.812 | 9.09 |
| FashionMNIST | MLP | noise s=0.4 | 0.902 | 0.495 | 40.74 |
| FashionMNIST | MLP | shift 3px | 0.902 | 0.288 | 61.49 |
| FashionMNIST | MLP | rotate 15deg | 0.902 | 0.507 | 39.52 |
| FashionMNIST | MLP | blur s=1.5 | 0.902 | 0.84 | 6.28 |
| FashionMNIST | MLP | occlusion 8px | 0.902 | 0.81 | 9.28 |
| FashionMNIST | CNN | noise s=0.2 | 0.937 | 0.389 | 54.75 |
| FashionMNIST | CNN | noise s=0.4 | 0.937 | 0.172 | 76.46 |
| FashionMNIST | CNN | shift 3px | 0.937 | 0.822 | 11.42 |
| FashionMNIST | CNN | rotate 15deg | 0.937 | 0.71 | 22.65 |
| FashionMNIST | CNN | blur s=1.5 | 0.937 | 0.586 | 35.08 |
| FashionMNIST | CNN | occlusion 8px | 0.937 | 0.879 | 5.76 |
| FashionMNIST | ViT | noise s=0.2 | 0.896 | 0.678 | 21.8 |
| FashionMNIST | ViT | noise s=0.4 | 0.896 | 0.241 | 65.54 |
| FashionMNIST | ViT | shift 3px | 0.896 | 0.424 | 47.22 |
| FashionMNIST | ViT | rotate 15deg | 0.896 | 0.653 | 24.3 |
| FashionMNIST | ViT | blur s=1.5 | 0.896 | 0.739 | 15.69 |
| FashionMNIST | ViT | occlusion 8px | 0.896 | 0.82 | 7.61 |
| CIFAR10 | MLP | noise s=0.2 | 0.596 | 0.545 | 5.1 |
| CIFAR10 | MLP | noise s=0.4 | 0.596 | 0.43 | 16.62 |
| CIFAR10 | MLP | shift 3px | 0.596 | 0.294 | 30.23 |
| CIFAR10 | MLP | rotate 15deg | 0.596 | 0.315 | 28.13 |
| CIFAR10 | MLP | blur s=1.5 | 0.596 | 0.586 | 1.03 |
| CIFAR10 | MLP | occlusion 8px | 0.596 | 0.46 | 13.61 |
| CIFAR10 | CNN | noise s=0.2 | 0.862 | 0.17 | 69.12 |
| CIFAR10 | CNN | noise s=0.4 | 0.862 | 0.124 | 73.72 |
| CIFAR10 | CNN | shift 3px | 0.862 | 0.768 | 9.37 |
| CIFAR10 | CNN | rotate 15deg | 0.862 | 0.593 | 26.88 |
| CIFAR10 | CNN | blur s=1.5 | 0.862 | 0.23 | 63.14 |
| CIFAR10 | CNN | occlusion 8px | 0.862 | 0.718 | 14.33 |
| CIFAR10 | ViT | noise s=0.2 | 0.753 | 0.263 | 49.02 |
| CIFAR10 | ViT | noise s=0.4 | 0.753 | 0.14 | 61.33 |
| CIFAR10 | ViT | shift 3px | 0.753 | 0.604 | 14.95 |
| CIFAR10 | ViT | rotate 15deg | 0.753 | 0.621 | 13.2 |
| CIFAR10 | ViT | blur s=1.5 | 0.753 | 0.4 | 35.34 |
| CIFAR10 | ViT | occlusion 8px | 0.753 | 0.667 | 8.66 |

![robustness](figures/robustness.png)


### Key findings
- **MNIST**: MLP 98.61%, CNN 99.55%, ViT 98.45% -> best: **CNN**.
  - fewest parameters: CNN; fewest MACs: MLP; lowest inference latency: MLP; fastest to 98% of best val acc: MLP; best calibrated (lowest ECE): CNN.
  - CNN vs MLP: +0.94 points; CNN vs ViT: +1.10 points.
  - McNemar: MLP vs CNN p=3.8e-17 (significant); CNN vs ViT p=1.1e-19 (significant); MLP vs ViT p=0.24 (not significant).
- **FashionMNIST**: MLP 90.24%, CNN 93.66%, ViT 89.61% -> best: **CNN**.
  - fewest parameters: CNN; fewest MACs: MLP; lowest inference latency: MLP; fastest to 98% of best val acc: CNN; best calibrated (lowest ECE): MLP.
  - CNN vs MLP: +3.42 points; CNN vs ViT: +4.05 points.
  - McNemar: MLP vs CNN p=1e-34 (significant); CNN vs ViT p=3e-45 (significant); MLP vs ViT p=0.018 (significant).
- **CIFAR10**: MLP 59.59%, CNN 86.15%, ViT 75.34% -> best: **CNN**.
  - fewest parameters: CNN; fewest MACs: MLP; lowest inference latency: MLP; fastest to 98% of best val acc: MLP; best calibrated (lowest ECE): CNN.
  - CNN vs MLP: +26.56 points; CNN vs ViT: +10.81 points.
  - McNemar: MLP vs CNN p=0 (significant); CNN vs ViT p=3.2e-116 (significant); MLP vs ViT p=7.8e-181 (significant).
- Augmentation (CNN, CIFAR-10): none 86.15% -> basic 87.91% (+1.76) -> strong 87.67% (+1.52).
- Augmentation (ViT, CIFAR-10): none 75.34% -> basic 78.85% (+3.51) -> strong 76.73% (+1.39).
- ViT ablation `no_pos`: 66.50% (-8.84 vs baseline).
- ViT ablation `patch8`: 67.93% (-7.41 vs baseline).
- ViT ablation `depth3`: 74.08% (-1.26 vs baseline).
- Data efficiency (MNIST, 5% of training data): MLP 94.37% (keeps 95.7% of full-data accuracy), CNN 98.64% (keeps 99.1% of full-data accuracy), ViT 65.07% (keeps 66.1% of full-data accuracy).
- Data efficiency (FashionMNIST, 5% of training data): MLP 83.92% (keeps 93.0% of full-data accuracy), CNN 87.44% (keeps 93.4% of full-data accuracy), ViT 77.19% (keeps 86.1% of full-data accuracy).
- Data efficiency (CIFAR10, 5% of training data): MLP 40.65% (keeps 68.2% of full-data accuracy), CNN 62.48% (keeps 72.5% of full-data accuracy), ViT 42.36% (keeps 56.2% of full-data accuracy).
- Robustness (MNIST, mean accuracy lost over 6 perturbations): MLP 23.97 pts, CNN 30.78 pts, ViT 27.77 pts -> most robust: **MLP**.
- Robustness (FashionMNIST, mean accuracy lost over 6 perturbations): MLP 27.73 pts, CNN 34.35 pts, ViT 30.36 pts -> most robust: **MLP**.
- Robustness (CIFAR10, mean accuracy lost over 6 perturbations): MLP 15.79 pts, CNN 42.76 pts, ViT 30.42 pts -> most robust: **MLP**.

## 5. Discussion of the questions
(Section 8 was not run, so the written answers are missing here.)

## 6. Strengths and weaknesses
- **MLP** - strengths: simple, fast, adequate for MNIST; weaknesses: no spatial prior, weak on natural images, parameters grow with image size, sensitive to shifts.
- **CNN** - strengths: best accuracy per parameter, stable fast convergence, low latency, edge-friendly; weaknesses: limited global context, invariances only approximate.
- **ViT** - strengths: global attention, scales with data and pretraining; weaknesses: data-hungry, slower convergence, quadratic attention cost, sensitive to optimisation and augmentation.
(Verify each statement against the tables above and note any disagreement.)

## 7. Challenges and limitations
Single seed unless Section 13 was run (differences of a few tenths of a percent are within noise); timings depend on hardware and Colab load; ViT from scratch is limited by small data and short training; model sizes are not exactly matched across architectures; MACs ignore normalisation, activations and memory traffic; the data-efficiency study uses a fixed epoch budget; robustness perturbations are synthetic and test-time only; training time includes validation passes.

## 8. Conclusion
See the key findings above. Summarise in your own words which model you would pick for handwritten digits, clothing / natural images and resource-constrained devices, and why.

## 9. Reproducibility
Run `mlp_cnn_vit_comparison.ipynb` top to bottom on a GPU (Colab). Figures are in `figures/`, trained models in `models/`, tables in `results/`.
