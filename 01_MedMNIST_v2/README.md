# 1. MedMNIST v2: Implementation and Self-Supervised Improvement

**Paper:** J. Yang, R. Shi, D. Wei, et al., "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data* 10, 41 (2023). [doi:10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)
**Official code:** [github.com/MedMNIST/experiments](https://github.com/MedMNIST/experiments) and the [`medmnist`](https://github.com/MedMNIST/MedMNIST) package

| | |
|---|---|
| Notebook | [`notebooks/medmnist_official_plus_improvements.ipynb`](notebooks/medmnist_official_plus_improvements.ipynb) · [Open in Colab](https://colab.research.google.com/github/EsraaAbdelrazek/CSE590-Artificial-Intelligence-in-Medicine/blob/main/01_MedMNIST_v2/notebooks/medmnist_official_plus_improvements.ipynb) |
| Presentation | [`presentation/MedMNIST_v2_Implementation_and_SSL_Improvement.pdf`](presentation/MedMNIST_v2_Implementation_and_SSL_Improvement.pdf) (44 slides) |
| Results | [`results/`](results) |

## The paper

MedMNIST v2 is a standardised benchmark of 18 medical image datasets (12 in 2D, 6 in 3D) covering X-ray, CT, OCT, ultrasound, fundus, pathology and microscopy. Images are pre-processed to 28×28 (2D) or 28×28×28 (3D), with fixed train / validation / test splits and four task types (binary, multi-class, multi-label, ordinal). The authors benchmark ResNet-18/50 at 28×28 and 224×224 and three AutoML tools, using AUC and ACC.

**Main findings (2D):** no single method is best on all datasets; ResNets have the best average accuracy; 224×224 input helps; at 28×28 ResNet-18 is at least as good as ResNet-50.

Results reported in the paper (Table 3, test set) on the datasets used in the presentation:

| Method | PathMNIST AUC / ACC | PneumoniaMNIST AUC / ACC | DermaMNIST AUC / ACC |
|---|---|---|---|
| **ResNet-18 (28)** | **0.983 / 0.907** | 0.944 / 0.854 | 0.917 / 0.735 |
| ResNet-18 (224) | 0.989 / 0.909 | 0.956 / 0.864 | 0.920 / 0.754 |
| ResNet-50 (28) | 0.990 / 0.911 | 0.948 / 0.854 | 0.913 / 0.735 |
| ResNet-50 (224) | 0.989 / 0.892 | 0.962 / 0.884 | 0.912 / 0.731 |
| auto-sklearn | 0.934 / 0.716 | 0.942 / 0.855 | 0.902 / 0.719 |
| AutoKeras | 0.959 / 0.834 | 0.947 / 0.878 | 0.915 / 0.749 |
| Google AutoML Vision | 0.944 / 0.728 | 0.991 / 0.946 | 0.914 / 0.768 |

## The notebook

### Part A: official implementation
The authors' `ResNet18` for 28×28 images (`MedMNIST2D/models.py`) and their recipe from `train_and_eval_pytorch.py`: Adam, learning rate 0.001, batch size 128, 100 epochs, learning rate ×0.1 at 50% and 75% of training, cross-entropy (BCE for multi-label), normalisation with mean 0.5 / std 0.5, no augmentation, model selection by best validation AUC, and the official `medmnist.Evaluator` for AUC and ACC. The only addition is a checkpoint on Google Drive after every epoch.

### Part B1: architecture improvement (compared with Part A)

| Row | Change | Motivation |
|---|---|---|
| Official + SE attention | a Squeeze-and-Excitation block (Hu et al., 2018; reduction 16) in each of the 8 residual blocks of the official ResNet-18, placed after the second batch norm and before the shortcut is added; same recipe, random initialisation, no augmentation; +0.09 M parameters (11.17 M → 11.26 M) | ResNet-18 weights all feature channels equally; SE learns a weight per channel for each image (channel attention, the counterpart of the spatial attention gates of paper 2) |

### Part B2: training improvements (each row adds one change to the row above)

| Row | Change | Motivation |
|---|---|---|
| Official code, my run | none | reproduce Table 3 |
| + ImageNet initialisation | torchvision ResNet-18 ImageNet weights; first layer stride 1 and no max-pooling for 28×28 | Review R4 guideline: start from natural-image weights |
| + Augmentation | random horizontal / vertical flips and 90° rotations | the official recipe has no augmentation |
| + SimCLR pre-training | contrastive self-supervised pre-training on the unlabelled training images (from ImageNet weights), then fine-tuning | Review R4: contrastive SSL is the most studied family |

Every row is run with 3 seeds and reported as mean ± standard deviation.

### Part C: fewer labels
The official model and the SimCLR model fine-tuned on only 1% and 10% of the training labels (the same subset for both), to test whether self-supervision helps most when labels are scarce.

## Training setup (as used in my notebook)

| Setting | Value |
|---|---|
| Dataset | PathMNIST, 28×28, official splits (89,996 / 10,004 / 7,180 images, 9 classes) |
| Model | official ResNet-18 for 28×28 (Part A); torchvision ResNet-18, first layer stride 1, no max-pool (Part B) |
| Optimiser | Adam, learning rate 0.001 |
| Schedule | 100 epochs, learning rate ×0.1 at epochs 50 and 75 |
| Batch size | 128 |
| Loss | cross-entropy (BCE for multi-label datasets) |
| Input normalisation | mean 0.5, std 0.5 |
| Augmentation | none in Part A; flips and 90° rotations from "+ Augmentation" on |
| Model selection | best validation AUC; tested with the official `medmnist.Evaluator` |
| SimCLR pre-training | 50 epochs, batch 512, temperature 0.5, Adam 0.001 with cosine schedule, weight decay 1e-6, from ImageNet weights |
| SimCLR augmentation | random resized crop (50–100%), flips, 90° rotations, brightness / contrast |
| Low-label runs | 1% and 10% of the training images, same recipe |
| Seeds | 0, 1, 2 (mean ± std) |
| Hardware | Google Colab, NVIDIA T4 GPU, mixed precision |

All values are set in the notebook's Settings cell. Change `DATA_FLAG` to run any other 2D MedMNIST dataset (set `AUG_ROT90 = False` for X-ray datasets).

## Running time (Google Colab, T4 GPU, estimated)

| Setting | Approximate time |
|---|---|
| `SEEDS = [0, 1, 2]` (default) | 5.5–6.5 h (two sessions) |
| `SEEDS = [0]` | 2–2.5 h |

The dataset is kept on the GPU, so one 100-epoch run takes about 20–25 minutes. Finished runs are skipped when the notebook is run again.

## Outputs
Saved to `MyDrive/cse590_project/medmnist_official/<dataset>_28px_ep100/`: `final_results.csv`, `low_label_results.csv`, `auc_by_row.png`, `training_curves_official.png`, `label_efficiency.png`. Copy them into [`results/`](results).
