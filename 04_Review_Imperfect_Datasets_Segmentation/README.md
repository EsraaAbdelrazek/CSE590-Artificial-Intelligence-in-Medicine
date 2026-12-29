# 4. Review R8: Embracing Imperfect Datasets in Medical Image Segmentation

**Paper:** N. Tajbakhsh, L. Jeyaseelan, Q. Li, J. N. Chiang, Z. Wu and X. Ding, "Embracing imperfect datasets: A review of deep learning solutions for medical image segmentation," *Medical Image Analysis* 63, 101693 (2020). [doi:10.1016/j.media.2020.101693](https://doi.org/10.1016/j.media.2020.101693)

**Presentation:** [`presentation/Review_R8_Embracing_Imperfect_Datasets.pdf`](presentation/Review_R8_Embracing_Imperfect_Datasets.pdf) (27 slides)

## Summary

Segmentation networks work best with large datasets in which an expert has outlined every pixel, which medical imaging rarely has. This review organises deep learning solutions by the **problem the user has**, not by method, and recommends where to start for a given budget.

### Problem I: scarce annotations (many images, few full masks)

| # | Solution | Idea | Example |
|---|---|---|---|
| 1 | Data augmentation | create new training samples (flips, rotations, elastic warping, mixing, GAN synthesis) | elastic deformation in U-Net |
| 2 | External labelled datasets | transfer learning, domain adaptation, dataset fusion | MR labels to segment CT |
| 3a | Active learning | the model chooses which images the expert labels | suggestive annotation |
| 3b | Interactive segmentation | the expert gives clicks or scribbles, the model draws the mask | image-specific fine-tuning |
| 4a | Self-supervised pre-training | learn from unlabelled scans with a pretext task, then fine-tune | Models Genesis |
| 4b | Pseudo-labels | the model labels unlabelled images and retrains on them | iterative cardiac MRI segmentation |
| 5 | Regularised training | add prior knowledge: altered mask representation, multi-task learning, shape priors | signed distance maps, ACNN |
| 6 | Post-processing | refine the mask with a conditional random field | 3D fully connected CRF |

### Problem II: weak annotations (labels exist but are incomplete or inaccurate)

| Label type | What the expert gives | How models use it |
|---|---|---|
| Image-level | "present / absent" only | class activation maps, multiple-instance learning |
| Sparse | scribbles, points, a diameter | complete the mask, or a loss that ignores unlabelled pixels |
| Noisy | rough or partly wrong outlines | noise-robust losses, iterative label refinement |

### Recommendations of the authors
Start cheap (shape regularisation, mixing augmentation, a CRF for 2D), then use unlabelled data (**self-supervised pre-training is singled out as the most promising**), and only then bring the expert into the loop (active learning, interactive tools). Combining a small fully labelled set with many weakly labelled images is a practical strategy.

### Critical assessment
**Strengths:** organised by the user's problem, practical recommendations by data requirement, comparison tables for each family, covers both scarce and weak labels.
**Weaknesses:** a narrative review with no stated search method, no meta-analysis or unified benchmark (gains come from different datasets), and published in 2020, so it misses foundation models such as MedSAM and nnU-Net-based work.

## Link to this project
The scarce-annotation problem motivates the **10%-labels experiment** in [`02_Attention_Gated_Networks`](../02_Attention_Gated_Networks), and self-supervised pre-training (solution 4a) is the improvement tested in [`01_MedMNIST_v2`](../01_MedMNIST_v2).

Figures reproduced in the presentation come from Peng & Wang (arXiv:2103.00429, CC BY-NC-SA 4.0) and Budd et al. (arXiv:1910.02923, CC BY-NC-ND 4.0) and are credited on each slide.
