# 2. Attention Gated Networks: Implementation and Improvements

**Paper:** J. Schlemper, O. Oktay, M. Schaap, M. Heinrich, B. Kainz, B. Glocker and D. Rueckert, "Attention gated networks: Learning to leverage salient regions in medical images," *Medical Image Analysis* 53, 197–207 (2019). [doi:10.1016/j.media.2019.01.012](https://doi.org/10.1016/j.media.2019.01.012)
**Official code:** [github.com/ozan-oktay/Attention-Gated-Networks](https://github.com/ozan-oktay/Attention-Gated-Networks) (PyTorch, 2018)

| | |
|---|---|
| Main notebook (2D, free Colab) | [`notebooks/attention_gated_networks_2D_official_plus_improvements.ipynb`](notebooks/attention_gated_networks_2D_official_plus_improvements.ipynb) · [Open in Colab](https://colab.research.google.com/github/EsraaAbdelrazek/CSE590-Artificial-Intelligence-in-Medicine/blob/main/02_Attention_Gated_Networks/notebooks/attention_gated_networks_2D_official_plus_improvements.ipynb) |
| Full 3D notebook (optional) | [`notebooks/attention_gated_networks_3D_official_plus_improvements.ipynb`](notebooks/attention_gated_networks_3D_official_plus_improvements.ipynb) · [Open in Colab](https://colab.research.google.com/github/EsraaAbdelrazek/CSE590-Artificial-Intelligence-in-Medicine/blob/main/02_Attention_Gated_Networks/notebooks/attention_gated_networks_3D_official_plus_improvements.ipynb) |
| Presentation | [`presentation/Attention_Gated_Networks_Review_and_Implementation.pdf`](presentation/Attention_Gated_Networks_Review_and_Implementation.pdf) (39 slides) |
| Results | [`results/`](results) |

## The paper

Small organs such as the pancreas vary in shape and position and have low contrast, so earlier methods used a **cascade**: one network localises and crops the organ, a second one segments it. The paper replaces the cascade with an **additive attention gate** inside a single network. For skip-connection features *x* and a coarser gating signal *g*, the gate computes a weight α ∈ [0, 1] for every pixel,

α = σ₂(ψᵀ σ₁(W<sub>x</sub>ᵀ x + W<sub>g</sub>ᵀ g + b) + b<sub>ψ</sub>), σ₁ = ReLU, σ₂ = sigmoid,

and passes α · x to the decoder, so background is suppressed without any extra labels. The gates are added to a 3D U-Net (**Attention U-Net**, abdominal CT segmentation) and to a classification network (**AG-Sononet**, fetal ultrasound).

Results reported in the paper:

| Experiment | U-Net | Attention U-Net |
|---|---|---|
| CT-150, pancreas Dice | 0.814 | **0.840** |
| CT-150, pancreas surface distance (mm) | 2.358 | **1.920** |
| CT-150, spleen / kidney Dice | 0.962 / 0.963 | 0.965 / 0.964 |
| Parameters | 5.88 M | 6.40 M |
| CT-82 (NIH), pancreas Dice, fine-tuned | 0.820 | 0.831 |

A larger U-Net with 10.40 M parameters reaches only 0.825 pancreas Dice, so the gain comes from attention rather than model size.

## The notebooks

The official CT networks are 3D. The **main notebook is 2D** so that it runs on free Google Colab in about 2–2.5 hours; the **3D notebook** trains the official 3D networks unchanged but needs about 7–9 hours.

### Part A: official implementation
- **2D notebook:** networks assembled from the official code: the official attention gate `GridAttentionBlock2D`, the official 2D blocks `unetConv2` and `unetUp`, the official weight initialisation and the official `SoftDiceLoss`, in the same layout as the official CT Attention U-Net (`unet_ct_multi_att_dsv`): two gates per skip connection on the three deeper levels, a gating signal from the coarser level, and four decoder outputs fused by a 1×1 convolution. The U-Net baseline is the same network without gates.
- **3D notebook:** the official networks `unet_ct_dsv` and `unet_ct_multi_att_dsv`, unchanged.
- Both: three small patches for current PyTorch (`F.upsample` → `F.interpolate`, the in-place `init.*_` functions, and a device-independent one-hot encoding in the loss). Nothing else in the authors' code is changed.

### Part B: improvements (each row adds one change to the row above)

| Row | Change | Weakness it addresses |
|---|---|---|
| Official models, my run | none | reproduce the paper's comparison on public data |
| + Deep supervision | a loss on each of the four decoder outputs (weights 0.5, 0.25, 0.125, 0.0625) | the official code computes the loss only on the fused output |
| + Dice + CE loss | official soft Dice + cross-entropy | soft Dice alone gives unstable gradients early in training |
| 10% labels | 10% of the training patients, with both improvements | Review R8: scarce expert annotations |
| (all rows) | paired Wilcoxon signed-rank test on per-patient Dice | the paper reports no significance test |

## Training setup (as used in my notebooks)

| Setting | 2D notebook (main) | 3D notebook |
|---|---|---|
| Data | Medical Segmentation Decathlon, Task 09 Spleen: 41 CT volumes, split by patient 28 / 4 / 9 | same |
| Pre-processing | RAS orientation, window −57 to 164 HU, scaled to [0, 1]; axial slices resized to 256×256 | RAS orientation, 2 mm voxels, same window; cropped to the body |
| Training input | slices containing spleen + 10% empty slices | random 160×160×96 patches (half centred on spleen) |
| Networks | built from the official 2D code, filters 32–512 (9.85 M / 11.50 M parameters) | official `unet_ct_dsv` / `unet_ct_multi_att_dsv`, filters 16–256 (5.89 M / 6.47 M) |
| Loss | official soft Dice (Part A) | same |
| Optimiser | Adam, learning rate 1e-4, weight decay 1e-6 | same |
| Schedule | 60 epochs, learning rate ×0.1 after 66% of the epochs | 200 epochs, learning rate ×0.1 every 50 epochs |
| Batch size | 16 slices | 2 patches |
| Augmentation | left–right flip, ±15° rotation, 0.7–1.3 scaling, ±10% shift | same |
| Model selection | best validation Dice | same |
| Evaluation | 3D Dice and average symmetric surface distance (mm) per test patient | same, sliding-window inference |
| Hardware | Google Colab, NVIDIA T4 GPU, mixed precision | same |

All values are set in each notebook's Settings cell. In the 2D notebook, `TRAIN_PATIENT_FRACTION = 0.5` or `IMG_SIZE = 128` make training faster.

## Running time (Google Colab, T4 GPU, estimated)

| Notebook | All rows | Faster option |
|---|---|---|
| 2D (main) | 2–2.5 h | 1–1.5 h with `TRAIN_PATIENT_FRACTION = 0.5` |
| 3D | 7–9 h (several sessions) | 3.5–4.5 h with `EPOCHS = 100` |

Checkpoints are saved to Google Drive after every epoch; after a disconnection, run all cells again and training resumes.

## Outputs
2D notebook: `MyDrive/cse590_project/attention_gated_2d/<experiment>/` (3D: `attention_gated_official/`): `final_results.csv`, `dice_by_setting.png`, `training_curves_official.png`, `qualitative_and_attention.png`. Copy them into [`results/`](results).

## Differences from the paper
- Public spleen CT instead of the private CT-150 dataset; the spleen is a large organ, for which the paper itself reports only a small gain (0.962 → 0.965).
- The main notebook is 2D, so it has less context than the paper's 3D networks.
