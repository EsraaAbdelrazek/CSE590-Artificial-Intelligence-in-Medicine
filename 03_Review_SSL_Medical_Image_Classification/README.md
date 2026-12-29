# 3. Review R4: Self-Supervised Learning for Medical Image Classification

**Paper:** S.-C. Huang, A. Pareek, M. Jensen, M. P. Lungren, S. Yeung and A. S. Chaudhari, "Self-supervised learning for medical image classification: a systematic review and implementation guidelines," *npj Digital Medicine* 6, 74 (2023). [doi:10.1038/s41746-023-00811-0](https://doi.org/10.1038/s41746-023-00811-0)

**Presentation:** [`presentation/Review_R4_SSL_for_Medical_Image_Classification.pdf`](presentation/Review_R4_SSL_for_Medical_Image_Classification.pdf) (27 slides)

## Summary

Supervised deep learning needs large labelled datasets, and medical labels need experts. Self-supervised learning (SSL) first learns from **unlabelled** images by solving a *pretext task* whose answer comes from the image itself, and then needs far fewer labels for the real task. This systematic review asks which SSL methods are used for medical image classification, how much they help, and how to use them well.

### How the review was done
PRISMA guideline; PubMed, Scopus and arXiv; 412 unique studies screened, 148 read in full, **79 included**. Three independent screeners and a fourth to settle disagreements. Included: English, peer-reviewed studies using SSL for medical image classification. Excluded: semi-supervised, segmentation-only and regression-only studies.

### Five families of SSL methods

| Family | Studies | Idea | Examples |
|---|---|---|---|
| Contrastive | 44 | two augmented views of one image are pulled together, other images pushed apart | SimCLR (13), MoCo (8), BYOL (3) |
| Innate relationship | 15 | predict a property known from the image itself (rotation, jigsaw order, a clinical property) | rotation prediction, jigsaw |
| Combined | 11 | train on two or more families at once | contrastive + rotation |
| Self-prediction | 6 | hide or shuffle part of the image and restore it | masked image modelling |
| Generative | 3 | rebuild or generate the whole image | autoencoders, GANs |

### Main findings
- Overall AUROC gains of 0.216–32.6% over supervised training; five studies reported small drops (0.980–4.51%).
- Contrastive: 6.35% average improvement over 36 comparisons. Innate relationship: 8 of 10 comparisons improved, with clinical pretext tasks (13.7%) ahead of simple transformations (5.03%). Combined: all 8 comparisons improved. Self-prediction: 2 of 5 improved.
- End-to-end fine-tuning beat feature extraction in 8 of 11 studies that compared both (only 13 of 79 compared them).
- More pre-training data helps: going from 250k to 50k images lowered accuracy by more than 10%.

### Implementation guidelines from the review
1. Compare several SSL strategies, especially when labels are limited.
2. Start from natural-image (ImageNet) weights, then continue SSL on medical data.
3. Use end-to-end fine-tuning by default.
4. Build positive pairs from clinical information (same patient, same series).
5. Design augmentations for medical images: aggressive crops or masking can remove a small lesion.
6. Use radiology reports as extra supervision; consider federated SSL when data cannot be shared.

### Critical assessment
**Strengths:** systematic PRISMA method, clear five-family taxonomy, practical guidelines, many modalities.
**Weaknesses:** no meta-analysis (metrics too different to pool), possible publication bias, classification only, few head-to-head comparisons (33 of 79), an inconsistency between the date ranges in the abstract and the methods, and a search that ends before recent foundation models.

## Link to this project
Guidelines 2 and 5 and the contrastive family motivate the improvements in [`01_MedMNIST_v2`](../01_MedMNIST_v2): ImageNet initialisation, medical-safe augmentation and SimCLR pre-training.
