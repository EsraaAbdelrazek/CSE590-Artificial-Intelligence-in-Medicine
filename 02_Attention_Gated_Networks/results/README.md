# Results: Attention Gated Networks

Copy the notebook outputs here when the runs finish (2D notebook: `MyDrive/cse590_project/attention_gated_2d/<experiment>/`):

- `final_results.csv`: U-Net vs. Attention U-Net for each row (Dice, surface distance, Wilcoxon p)
- `dice_by_setting.png`, `training_curves_official.png`, `qualitative_and_attention.png`

## Official code vs. official code + improvements (MSD Spleen, 9 test patients)

| Setting | U-Net Dice | Attention U-Net Dice | Wilcoxon p |
|---|---|---|---|
| Official models, my run | [__ ± __] | [__ ± __] | [__] |
| + Deep supervision | [__ ± __] | [__ ± __] | [__] |
| + Dice + CE loss | [__ ± __] | [__ ± __] | [__] |
| 10% labels (both improvements) | [__ ± __] | [__ ± __] | [__] |

Paper (3D, CT-150): spleen Dice 0.962 (U-Net) vs. 0.965 (Attention U-Net); pancreas 0.814 vs. 0.840.
