# CSE590 Artificial Intelligence in Medicine: Course Project

**Egypt-Japan University of Science and Technology (E-JUST)** · MSc in Computer Science and Engineering
**Student:** Esraa Ahmed Abdelrazek · **Course instructor:** Dr. Sameh Sherif · December 2026

This repository contains the course project for CSE590: the implementation of two research papers on medical image analysis, each followed by a proposed improvement, and the presentation of two review papers. Every part has its own folder, README, presentation and, for the implementations, a Google Colab notebook.

## Contents

| # | Paper | Type | Task | Folder |
|---|---|---|---|---|
| 1 | Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data, 2023 | Implementation + improvement | Classification | [`01_MedMNIST_v2`](01_MedMNIST_v2) |
| 2 | Schlemper et al., *Attention gated networks: Learning to leverage salient regions in medical images*, Medical Image Analysis, 2019 | Implementation + improvement | Segmentation | [`02_Attention_Gated_Networks`](02_Attention_Gated_Networks) |
| 3 | Huang et al., *Self-supervised learning for medical image classification: a systematic review and implementation guidelines*, npj Digital Medicine, 2023 | Review (R4) | Classification | [`03_Review_SSL_Medical_Image_Classification`](03_Review_SSL_Medical_Image_Classification) |
| 4 | Tajbakhsh et al., *Embracing imperfect datasets: A review of deep learning solutions for medical image segmentation*, Medical Image Analysis, 2020 | Review (R8) | Segmentation | [`04_Review_Imperfect_Datasets_Segmentation`](04_Review_Imperfect_Datasets_Segmentation) |

The four papers are linked: the two reviews motivate the improvements proposed for the two implementations.

| Implementation | Improvement | Motivated by |
|---|---|---|
| MedMNIST v2 (classification) | ImageNet initialisation, augmentation, SimCLR self-supervised pre-training, fewer labels | Review R4 (self-supervised learning) |
| Attention Gated Networks (segmentation) | Deep supervision, Dice + cross-entropy loss, 10% labels, paired Wilcoxon test | Review R8 (scarce annotations) and the paper's own limitations |

## Repository structure

```
.
├── 01_MedMNIST_v2/
│   ├── README.md
│   ├── notebooks/medmnist_official_plus_improvements.ipynb
│   ├── presentation/MedMNIST_v2_Implementation_and_SSL_Improvement.pdf
│   └── results/                      # tables and figures produced by the notebook
├── 02_Attention_Gated_Networks/
│   ├── README.md
│   ├── notebooks/
│   │   ├── attention_gated_networks_2D_official_plus_improvements.ipynb   # main (free Colab)
│   │   └── attention_gated_networks_3D_official_plus_improvements.ipynb   # full 3D version
│   ├── presentation/Attention_Gated_Networks_Review_and_Implementation.pdf
│   └── results/
├── 03_Review_SSL_Medical_Image_Classification/
│   ├── README.md
│   └── presentation/Review_R4_SSL_for_Medical_Image_Classification.pdf
├── 04_Review_Imperfect_Datasets_Segmentation/
│   ├── README.md
│   └── presentation/Review_R8_Embracing_Imperfect_Datasets.pdf
├── references.bib
├── requirements.txt
└── README.md
```

## Method in brief

Both implementations follow the same protocol:

1. **Official code first.** The authors' published code (model, training recipe, loss and evaluation) is run on a public dataset, with only the changes needed to run it on current PyTorch and to save checkpoints.
2. **One change at a time.** Each improvement is added on top of the previous row of the results table, with the same data, split, optimiser and number of epochs, so each row shows what one idea adds.
3. **Fair reporting.** Results are reported as mean ± standard deviation (over seeds for MedMNIST, over test patients for segmentation), with a paired Wilcoxon test for the segmentation comparison.

## How to run

The notebooks are written for **Google Colab** (free T4 GPU is enough):

1. Open a notebook in Colab (links in each folder's README).
2. **Runtime → Change runtime type → T4 GPU.**
3. **Runtime → Run all.**

Data are downloaded automatically. Checkpoints are saved to Google Drive after every epoch, so after a disconnection you simply run all cells again and training resumes. Approximate running times are given in each folder's README.

To run locally instead: `pip install -r requirements.txt`, set `USE_DRIVE = False` in the Settings cell, and run the notebook with a CUDA GPU.

## Results

Results are filled in after the notebooks finish; see `results/README.md` in folders 01 and 02. The papers' own results are summarised in each folder's README and in the presentations.

## References

Full BibTeX entries are in [`references.bib`](references.bib).

1. J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister and B. Ni, "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data*, vol. 10, 41, 2023. [doi:10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)
2. J. Schlemper, O. Oktay, M. Schaap, M. Heinrich, B. Kainz, B. Glocker and D. Rueckert, "Attention gated networks: Learning to leverage salient regions in medical images," *Medical Image Analysis*, vol. 53, pp. 197–207, 2019. [doi:10.1016/j.media.2019.01.012](https://doi.org/10.1016/j.media.2019.01.012)
3. S.-C. Huang, A. Pareek, M. Jensen, M. P. Lungren, S. Yeung and A. S. Chaudhari, "Self-supervised learning for medical image classification: a systematic review and implementation guidelines," *npj Digital Medicine*, vol. 6, 74, 2023. [doi:10.1038/s41746-023-00811-0](https://doi.org/10.1038/s41746-023-00811-0)
4. N. Tajbakhsh, L. Jeyaseelan, Q. Li, J. N. Chiang, Z. Wu and X. Ding, "Embracing imperfect datasets: A review of deep learning solutions for medical image segmentation," *Medical Image Analysis*, vol. 63, 101693, 2020. [doi:10.1016/j.media.2020.101693](https://doi.org/10.1016/j.media.2020.101693)

## Acknowledgements

Official code: [MedMNIST/experiments](https://github.com/MedMNIST/experiments) and the [medmnist](https://github.com/MedMNIST/MedMNIST) package; [ozan-oktay/Attention-Gated-Networks](https://github.com/ozan-oktay/Attention-Gated-Networks). Data: MedMNIST v2 and the Medical Segmentation Decathlon (Task 09 Spleen). Figures reproduced in the presentations are credited on each slide and used under their Creative Commons licences.
