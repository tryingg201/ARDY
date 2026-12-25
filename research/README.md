# Research plan (proposed)

Deliverables on `feature/research-evaluation`:

- [Literature review of the five papers, research gap and novelty check](literature_review.md)
- [Final methodology and experimental design](methodology.md)
- [Final training protocol (amendment)](final_training_protocol.md)
- [Original experimental protocol](experimental_protocol.md)
- [Data and legacy-model audit](data_and_model_audit.md)
- [Evaluation pipeline](../evaluation/README.md)

## Required reading

1. Identification of Plant-Leaf Diseases Using CNN and Transfer-Learning Approach (2021): https://www.mdpi.com/2079-9292/10/12/1388
2. MobileNetV2: Inverted Residuals and Linear Bottlenecks (2018): https://arxiv.org/abs/1801.04381
3. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks (2019): https://proceedings.mlr.press/v97/tan19a.html
4. Image-Based Identification of Crop and Weed Species at the Seedling Stage (2026): https://www.mdpi.com/2037-0164/17/9/80
5. Unseen-Crop Plant Disease Classification via Disentangled Representation Learning (2026): https://www.mdpi.com/2079-9292/15/8/1553

Dataset references: https://arxiv.org/abs/1604.03169 and https://arxiv.org/abs/1911.10317.
Related prior work: https://doi.org/10.1016/j.compag.2021.106523.

## Proposed experiment

First reproduce MobileNetV2 and EfficientNetB0 on a common split. Select the backbone using validation data, not final tests. Compare matched training protocols on the selected backbone: standard training; background replacement; ordinary augmentation consistency (control); fixed background consistency; proposed class-adaptive background consistency. Estimate background sensitivity on training-only calibration samples and freeze class weights before final experiments; normalize adaptive weights to the mean of the fixed-weight setting. Keep external PlantDoc images and the final internal test split entirely out of training, weight estimation, and model selection. Map shared crop-disease classes, audit duplicate images across splits and report any data limitations.

Measure accuracy, macro F1, per-class recall, confusion matrix, change in predictions under controlled background manipulation, and external generalization. Record seeds, settings and run history. Hypotheses may fail; report actual results.

No experiment or contribution result has been validated yet.
