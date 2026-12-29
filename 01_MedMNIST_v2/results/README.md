# Results: MedMNIST v2

Copy the notebook outputs here when the runs finish (from `MyDrive/cse590_project/medmnist_official/pathmnist_28px_ep100/`):

- `final_results.csv`: official code and each improvement row (test AUC / ACC, mean ± std over 3 seeds)
- `low_label_results.csv`: official vs. SimCLR with 1%, 10% and 100% of the labels
- `auc_by_row.png`, `training_curves_official.png`, `label_efficiency.png`

## Official code vs. official code + improvements (PathMNIST, ResNet-18, 28×28)

| Setting | Test AUC | Test ACC |
|---|---|---|
| Paper (Yang et al., 2023, Table 3) | 0.983 | 0.907 |
| Official code, my run | [__ ± __] | [__ ± __] |
| Official + SE attention (architecture) | [__ ± __] | [__ ± __] |
| + ImageNet initialisation | [__ ± __] | [__ ± __] |
| + Augmentation | [__ ± __] | [__ ± __] |
| + SimCLR pre-training | [__ ± __] | [__ ± __] |

## Fewer labels

| Labels | Official AUC | SimCLR AUC |
|---|---|---|
| 1% (900 images) | [__ ± __] | [__ ± __] |
| 10% (9,000 images) | [__ ± __] | [__ ± __] |
| 100% (89,996 images) | [__ ± __] | [__ ± __] |
