# CNN classifier: benign vs malignant (BUS-BRA)

## Ablation: regularization added one step at a time

| Step | Params | Epochs | Train AUC | Val AUC | Gap | Diagnosis |
|---|---|---|---|---|---|---|
| A0_no_regularization | 1,342,065 | 40 | 1.000 | 0.725 | +0.276 | overfits (val loss lowest at epoch 6, then rises) |
| A1_batchnorm_gap | 311,313 | 40 | 1.000 | 0.755 | +0.245 | overfits (val loss lowest at epoch 1, then rises) |
| A2_+augmentation | 311,313 | 50 | 0.867 | 0.656 | +0.211 | overfits (val loss lowest at epoch 22, then rises) |
| A3_+dropout | 311,313 | 50 | 0.782 | 0.643 | +0.140 | overfits (val loss lowest at epoch 45, then rises) |
| A4_+l2_classweight_earlystop | 311,313 | 21 | 0.657 | 0.737 | -0.080 | underfits (both scores low) |

## Random search (selected on validation AUC)

| Run | depth | base_filters | convs_per_block | dense_units | dropout | l2 | lr | Params | Val AUC | Gap |
|---|---|---|---|---|---|---|---|---|---|---|
| S04 | 5 | 16 | 2 | 128 | 0.3 | 0.0 | 0.0003 | 1,214,481 | 0.796 | +0.055 |
| S07 | 5 | 16 | 1 | 256 | 0.3 | 0.0 | 0.001 | 459,857 | 0.782 | +0.082 |
| S03 | 5 | 16 | 1 | 128 | 0.5 | 0.0 | 0.001 | 426,833 | 0.778 | +0.043 |
| S00 | 5 | 16 | 1 | 256 | 0.5 | 0.0 | 0.001 | 459,857 | 0.754 | +0.013 |
| S09 | 5 | 16 | 1 | 128 | 0.5 | 0.0 | 0.0003 | 426,833 | 0.739 | +0.036 |
| S05 | 3 | 16 | 2 | 64 | 0.5 | 0.0001 | 0.0003 | 76,689 | 0.732 | -0.081 |
| S08 | 4 | 16 | 1 | 64 | 0.5 | 0.0001 | 0.0003 | 106,193 | 0.727 | -0.053 |
| S02 | 3 | 16 | 1 | 256 | 0.3 | 0.001 | 0.001 | 40,529 | 0.715 | -0.001 |
| S01 | 3 | 16 | 1 | 256 | 0.5 | 0.0 | 0.001 | 40,529 | 0.713 | -0.071 |
| S06 | 3 | 16 | 1 | 128 | 0.3 | 0.001 | 0.0003 | 32,081 | 0.710 | -0.075 |

## Final model: S04 (1,214,481 parameters)

| Layer | Setting | Output shape | Params |
|---|---|---|---|
| Conv2D | 16 filters, 3x3 | (128, 128, 16) | 144 |
| BatchNormalization |  | (128, 128, 16) | 64 |
| Activation |  | (128, 128, 16) | 0 |
| Conv2D | 16 filters, 3x3 | (128, 128, 16) | 2,304 |
| BatchNormalization |  | (128, 128, 16) | 64 |
| Activation |  | (128, 128, 16) | 0 |
| MaxPooling2D |  | (64, 64, 16) | 0 |
| Conv2D | 32 filters, 3x3 | (64, 64, 32) | 4,608 |
| BatchNormalization |  | (64, 64, 32) | 128 |
| Activation |  | (64, 64, 32) | 0 |
| Conv2D | 32 filters, 3x3 | (64, 64, 32) | 9,216 |
| BatchNormalization |  | (64, 64, 32) | 128 |
| Activation |  | (64, 64, 32) | 0 |
| MaxPooling2D |  | (32, 32, 32) | 0 |
| Conv2D | 64 filters, 3x3 | (32, 32, 64) | 18,432 |
| BatchNormalization |  | (32, 32, 64) | 256 |
| Activation |  | (32, 32, 64) | 0 |
| Conv2D | 64 filters, 3x3 | (32, 32, 64) | 36,864 |
| BatchNormalization |  | (32, 32, 64) | 256 |
| Activation |  | (32, 32, 64) | 0 |
| MaxPooling2D |  | (16, 16, 64) | 0 |
| Conv2D | 128 filters, 3x3 | (16, 16, 128) | 73,728 |
| BatchNormalization |  | (16, 16, 128) | 512 |
| Activation |  | (16, 16, 128) | 0 |
| Conv2D | 128 filters, 3x3 | (16, 16, 128) | 147,456 |
| BatchNormalization |  | (16, 16, 128) | 512 |
| Activation |  | (16, 16, 128) | 0 |
| MaxPooling2D |  | (8, 8, 128) | 0 |
| Conv2D | 256 filters, 3x3 | (8, 8, 256) | 294,912 |
| BatchNormalization |  | (8, 8, 256) | 1,024 |
| Activation |  | (8, 8, 256) | 0 |
| Conv2D | 256 filters, 3x3 | (8, 8, 256) | 589,824 |
| BatchNormalization |  | (8, 8, 256) | 1,024 |
| Activation |  | (8, 8, 256) | 0 |
| MaxPooling2D |  | (4, 4, 256) | 0 |
| GlobalAveragePooling2D |  | (256,) | 0 |
| Dropout | rate 0.3 | (256,) | 0 |
| Dense | 128 neurons | (128,) | 32,896 |
| Dropout | rate 0.3 | (128,) | 0 |
| Dense | 1 neurons | (1,) | 129 |

## Test set (evaluated once): 282 images, 88 malignant

| Metric | Value |
|---|---|
| AUC | 0.887 (95% CI 0.843–0.923) |
| Threshold (from validation) | 0.513 |
| Sensitivity (malignant found) | 0.818 |
| Specificity (benign cleared) | 0.804 |
| Accuracy | 0.809 |
| F1 (malignant) | 0.727 |
| At threshold 0.5 | sens 0.818, spec 0.789, acc 0.798 |
