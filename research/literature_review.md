# Literature review: five core papers

The five papers below are the ones already selected in `research/README.md`. Each was read from its publisher or arXiv page. Where a detail could not be confirmed from the text (e.g. a value only shown in a table image), this is stated rather than filled in. Numbers quoted are the authors' own and were not reproduced by us.

Why these five:

| Role in our project | Paper |
|---|---|
| Reproduction target (MobileNetV2 vs EfficientNetB0 on PlantVillage) | P1 Hassan et al., 2021 |
| Backbone 1 (architecture and math) | P2 Sandler et al., 2018 (MobileNetV2) |
| Backbone 2 (architecture and math) | P3 Tan & Le, 2019 (EfficientNet) |
| Closest method to ABCL: background-swap consistency regularisation | P4 Miloudi et al., 2026 |
| Background randomisation + invariance for plant disease generalisation | P5 Wu et al., 2026 |

Supporting references (not counted in the five): Mohanty et al. 2016 (PlantVillage), Singh et al. 2019 (PlantDoc), Huynh et al. 2021 and Hyun et al. 2020 (class-weighted consistency losses, needed for the novelty check in section 7).

---

## P1. Identification of Plant-Leaf Diseases Using CNN and Transfer-Learning Approach

Hassan, Maji, Jasiński, Leonowicz, Jasińska. *Electronics* 10(12):1388, 2021. doi:10.3390/electronics10121388

**Problem.** Accurate plant-leaf disease classification with fewer parameters, for deployment on limited hardware.

**Method.** Transfer learning from ImageNet with four backbones: InceptionV3, InceptionResNetV2, MobileNetV2 and EfficientNetB0. In the two Inception models, standard convolutions are replaced by depthwise separable convolutions to cut parameters (one Inception block falls from 139,760 to 19,056 parameters). MobileNetV2 and EfficientNetB0 receive a new head (activation, batch norm, dropout, dense layers with L1/L2 regularisation). Input 224×224. Table 7 gives the tuning ranges: 30–50 epochs, batch size 32–180, dropout 0.2–0.8, learning rate 0.01–0.0001. Table 8 shows every model trained for 50 epochs. **The optimiser is not stated** in Tables 7–8, so our reproduction fixes one (AdamW) and says so.

**Data.** PlantVillage, 38 classes, 14 species. The image count is inconsistent within the paper (54,305 vs 53,407). Splits 80/20, 70/30, 60/40. Colour, grayscale and segmented versions were compared; colour was best.

**Results (80/20, colour, Table 8; training / testing accuracy, loss, s/epoch).** EfficientNetB0 99.78 / **99.56%**, loss 0.0091, 545 s. MobileNetV2 97.17 / **97.02%**, loss 0.0921, 565 s. InceptionResNetV2 99.47 / 99.11%. InceptionV3 98.92 / 98.42%. EfficientNetB0 precision 0.9953, recall 0.9971, F1 0.9961. Time per epoch was about 565 s for MobileNetV2 and 545 s for EfficientNetB0.

**Limitations.**
- *Stated:* lab-only images, no field testing, test images from the same dataset, sensitivity to noise, little geographic or lighting diversity.
- *Ours:* random image-level splits with no group control. In our copy, 8 classes contain several rotated or flipped files of the same leaf (see `research/data_and_model_audit.md`), so a random split can put copies of one leaf in both train and test. No confidence intervals or repeated seeds. No macro-averaged results for the other models. No external test.

**What we take.** The reproduction target: MobileNetV2 vs EfficientNetB0 with transfer learning at 224×224. We expect high but somewhat lower in-domain numbers under a leakage-free split, and must report the PlantDoc drop that P1 never measured.

---

## P2. MobileNetV2: Inverted Residuals and Linear Bottlenecks

Sandler, Howard, Zhu, Zhmoginov, Chen. CVPR 2018. arXiv:1801.04381

**Problem.** Mobile-scale accuracy per unit of computation.

**Architecture.** Built from *inverted residual blocks with linear bottlenecks*:
1. 1×1 expansion convolution from d′ to t·d′ channels (expansion factor t = 6), ReLU6.
2. 3×3 depthwise convolution (stride s), ReLU6.
3. 1×1 projection back to d″ channels with **no** non-linearity (linear bottleneck).
4. A residual connection between the thin bottlenecks when s = 1 and d′ = d″.

The full network is a 32-filter stem plus the bottleneck blocks (Table 2 repeats sum to 17, while the text says 19), a final 1×1 convolution to 1280 channels and global average pooling: about 3.4M parameters and 300M multiply-adds at 224×224.

**Mathematics.**
- *Cost of convolution.* A standard k×k convolution on an h×w×dᵢ input with dⱼ output channels costs `h·w·dᵢ·dⱼ·k²`. A depthwise separable one costs `h·w·dᵢ·(k² + dⱼ)`, which is about k² ≈ 9 times cheaper for k = 3.
- *Bottleneck block cost:* `h·w·d′·t·(d′ + k² + d″)`.
- *Why linear bottlenecks.* ReLU applied in a low-dimensional space destroys information, because negative coordinates are zeroed and cannot be recovered. The "manifold of interest" survives ReLU only if it lies in a low-dimensional subspace of a higher-dimensional space. So non-linearities are applied only in the expanded space, and the projection stays linear.
- `ReLU6(x) = min(max(0, x), 6)`, which is robust under low-precision arithmetic.

**Results (authors).** 72.0% ImageNet top-1 at 300M MAdds, and use as a backbone for SSDLite detection and DeepLabv3 segmentation.

**Limitations for us.** Optimised for ImageNet-style objects. A small, low-capacity model is especially prone to learning shortcut cues (background, lighting) when the training domain is uniform. **Implementation note:** Keras ImageNet weights expect inputs scaled to [−1, 1] (`mobilenet_v2.preprocess_input`), not `x/255`. The legacy script feeds `x/255` into a *frozen* backbone (see the audit).

---

## P3. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks

Tan & Le. ICML 2019, PMLR 97. https://proceedings.mlr.press/v97/tan19a.html

**Problem.** How to scale a ConvNet's depth, width and resolution together instead of one at a time.

**Mathematics: compound scaling.** With a compound coefficient φ:

```
depth d = α^φ,   width w = β^φ,   resolution r = γ^φ
subject to  α · β² · γ² ≈ 2,   α ≥ 1, β ≥ 1, γ ≥ 1
```

FLOPs scale as `d · w² · r²`, so each step of φ roughly doubles FLOPs. A grid search on the baseline gave α = 1.2, β = 1.1, γ = 1.15.

**Architecture.** EfficientNet-B0 was found by multi-objective neural architecture search (objective `ACC(m) · [FLOPS(m)/T]^w`). It is built from MBConv blocks (the MobileNetV2 inverted residual) with squeeze-and-excitation and Swish/SiLU activations. B0 has about 5.3M parameters and 0.39B FLOPs at 224×224. *Squeeze-and-excitation:* `s = σ(W₂ δ(W₁ GAP(u)))`, `ũ_c = s_c · u_c`, which reweights channels using global context.

**Results (authors).** B0 reaches 77.1% ImageNet top-1. B7 reaches 84.3% while being 8.4× smaller and 6.1× faster than the best previous ConvNet.

**Limitations for us.** About 1.6× the parameters of MobileNetV2 and slower on CPU because of SE and SiLU, which matters for the API. **Implementation note:** Keras `EfficientNetB0` includes its own rescaling and normalisation layers and expects raw 0–255 pixels. Feeding `x/255` silently breaks it. The evaluation pipeline records the preprocessing mode for every checkpoint.

---

## P4. Image-Based Identification of Crop and Weed Species at the Seedling Stage: Deep Learning Classifiers Rely on Acquisition Context Beyond Plant Morphology

Miloudi, Rezeg, Miloudi. *International Journal of Plant Biology* 17(9):80, 2026. doi:10.3390/ijpb17090080

**Problem.** Do high-accuracy plant classifiers recognise the plant, or its surroundings?

**Method.** EfficientNet-B7 (384×384) and ViT-B/16 (224×224), ImageNet-pretrained, with a shared head and Adam with cross-entropy, over 3 seeds. Plant Seedlings V2 (5,539 images, 12 species). A background audit uses Excess-Green leaf masks to build *background-only*, *background-swap* and *leaf-masked* variants. Training regimes: standard; leaf-masked; **consistency regularisation on the background-swap axis**; and a **generic augmentation-consistency baseline**.

**Results (authors).**
- Both models reach about 96% on raw test images, yet recover species from background alone at 47.7% (CNN) and 27.4% (ViT), against 8.3% chance.
- Swapping backgrounds drops accuracy to 37.0% (CNN) and 35.0% (ViT), about 60 points.
- Background-swap consistency keeps the ViT at 92.1% raw accuracy with no mask needed at inference, but the CNN falls to 71.7%.
- The generic augmentation-consistency baseline keeps about 96% clean accuracy with background-only accuracy near chance. The authors conclude that **the swap axis is not uniquely superior**.

**Limitations.**
- *Stated:* one benchmark; no real field images; compositing seams can be exploited; masks agree only moderately with hand labels (IoU 0.685); swap-vs-augmentation margins are within run-to-run variance; the baseline is a single run.
- *Ours:* one fixed consistency weight **for all classes and untuned**, although the authors themselves observe that error concentrates in a few classes (fine-leaved grasses).

**Loss (Section 2.10, Eq. 4), for each image x with label y and its background-swapped copy x̃ = S(x):**

```
L = L_CE(f(x), y) + L_CE(f(x̃), y) + λ · ‖σ(f(x)) − σ(f(x̃))‖₂²
```

where f gives the logits and σ is the softmax. λ = 1 throughout: deliberately not tuned, so the penalty weighs the same as each classification term. The squared-L2 penalty on softmax outputs is symmetric in the two views, needs no mask at inference, and doubles the training cost per step (a second forward pass). The authors say the loss form itself is standard (cross-entropy on two views plus softmax consistency) and that their contribution is the *axis* of consistency (image vs background-swapped image). They place it in the invariance-learning family with IRM, REx and GroupDRO.

**What we take.** (1) This is the closest prior method to ABCL, so fixed background consistency is a *reproduction*, not our contribution. (2) P4 states one shared λ for every class and calls the loss form standard. A per-class weight w_y in exactly that loss is therefore the cleanest possible test of our idea. (3) A **generic augmentation-consistency control is mandatory**; without it, any ABCL gain could just be "consistency of any kind". (4) Report clean accuracy alongside invariance, since consistency can cost accuracy on CNNs. (5) Background-swap tests are a proxy; PlantDoc is the real external test.

---

## P5. Unseen-Crop Plant Disease Classification via Disentangled Representation Learning

Wu, Guo, Hou, Zhou, Cao, Jung. *Electronics* 15(8):1553, 2026. doi:10.3390/electronics15081553

**Problem.** Recognising known diseases on crop species never seen in training. Models learn crop-appearance shortcuts.

**Method (TDC, Text-guided feature Disentanglement Contrast).**
- Two CLIP-initialised ViT-B/16 branches (disease: 12 layers, crop: 6 layers) with a frozen CLIP text encoder providing anchors ("a photo of a {disease}" and "a photo of a {plant}").
- Losses: cosine text-alignment losses for both branches; a contrastive loss where same-disease samples across crops are positives and crop features (stop-gradient) are negatives; and a domain-adversarial crop classifier behind a gradient-reversal layer. Total: `L = L_con + λ₁ (L_align,d + L_align,c) + λ₂ L_adv` with λ₁ = 0.3 and λ₂ ramped up to 0.35. Prototype classifier with negative squared Euclidean logits.
- **Background handling:** a "segment view" replaces the background with solid colour, Gaussian noise or a blurred natural image (ratio 0.4 : 0.3 : 0.3), with 3-pixel edge feathering, explicitly to remove PlantVillage background shortcuts.

**Results (authors).** PlantVillage leave-one-crop-out: 98.04% seen and 74.29% unseen crops (harmonic mean 84.53, about 2.9 points above the next best, FF-CLIP). 81.99% on a field strawberry powdery-mildew set and 76.31% on a low-light set. In the ablation, all three loss terms together give the best harmonic mean.

**Limitations.**
- *Stated:* only 6 disease concepts across 8 crops; a feasibility benchmark; a single unseen combination; no novel diseases, co-infections or severity.
- *Ours:* a heavy model (two ViT-B/16), unsuitable for our lightweight goal; background randomisation is applied uniformly to all classes; the authors warn that overly strong invariance can suppress disease-discriminative cues. That warning supports making the strength **class-dependent**.

**What we take.** A concrete, reproducible background-synthesis recipe (colour, noise, blurred natural images, feathered edges) and evidence that background shortcuts in PlantVillage are real.

---

## 6. Cross-paper synthesis

| | P1 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|
| Lightweight model | Yes (MobileNetV2, B0) | Yes | Yes (B0) | No (B7, ViT) | No (2× ViT-B) |
| Plant disease task | Yes | No | No | No (species) | Yes |
| Leakage-safe split | No | n/a | n/a | Stratified, single source | 9:1 on seen domains |
| External / field test | No | n/a | n/a | No (swap proxy only) | Small field set |
| Background invariance | No | No | No | Fixed swap consistency | Uniform randomisation + adversarial |
| Class-dependent invariance | No | No | No | No | No |

The same pattern holds across the literature: near-perfect in-domain accuracy collapses outside the lab. Mohanty et al. (2016) report 99.35% on held-out PlantVillage but **31.4%** on images from other sources. PlantDoc (Singh et al., 2019; 2,598 internet images, 13 species, 17 diseases) was built for this reason. Our own smoke test of the legacy model shows the same collapse (section 8 of the audit).

## 7. Research gap and justification for ABCL

**Gap.** (a) Lightweight models are evaluated almost only in-domain (P1). (b) Background-invariance methods apply one invariance strength to every class (P4 fixed λ; P5 uniform randomisation). (c) P4 shows that fixed swap consistency can cost a CNN up to about 24 points of clean accuracy, and P5 warns that too much invariance suppresses disease cues. Background reliance is therefore unlikely to be uniform across classes.

**Hypothesis (ABCL).** Spending the consistency penalty where the model actually depends on background (high background-sensitivity classes) and relaxing it elsewhere should give better invariance per unit of clean accuracy lost than a fixed penalty with the same average strength.

**Novelty check.**
- *Not new:* class-weighted consistency losses already exist in semi-supervised learning. **Suppressed Consistency Loss** (Hyun et al., 2020, arXiv:2002.06815) scales consistency by class frequency, `L = g(N_c) · L_con`. SAW (Lai et al., ICML 2022) weights consistency by estimated per-class learning difficulty.
- *Name clash:* **"ABCL" is already used** for *Adaptive Blended Consistency Loss* (Huynh, Nibali & He, 2021, arXiv:2108.08956), a semi-supervised medical-imaging loss that blends targets by class frequency. We keep the name ABCL inside this project, cite Huynh et al., and spell out *Adaptive Background Consistency Learning* wherever the acronym first appears so the two cannot be confused.
- *What is new to our knowledge:* weighting a **supervised background-swap** consistency term by a **measured per-class background-sensitivity score**, applied to lightweight crop-disease classifiers and tested on PlantDoc. Searches for combinations of "plant disease", "background", "consistency loss", "class-adaptive" and "background sensitivity" (Google Scholar, arXiv, MDPI, December 2026) found no paper doing this. We therefore claim novelty only for this combination, not for class-weighted consistency in general.
- *Controls that follow from the prior work:* fixed background consistency with the same mean weight (P4), a permuted assignment of the same weights, frequency-weighted consistency (SCL-style) and generic augmentation consistency (P4). The first two are run (E4 and E6 in `methodology.md`); the other two are not, which is listed among the limitations.

## References

- Hassan et al. (2021). Electronics 10(12):1388. https://www.mdpi.com/2079-9292/10/12/1388
- Sandler et al. (2018). MobileNetV2. https://arxiv.org/abs/1801.04381
- Tan & Le (2019). EfficientNet. https://proceedings.mlr.press/v97/tan19a.html
- Miloudi et al. (2026). IJPB 17(9):80. https://www.mdpi.com/2037-0164/17/9/80
- Wu et al. (2026). Electronics 15(8):1553. https://www.mdpi.com/2079-9292/15/8/1553
- Mohanty, Hughes & Salathé (2016). https://arxiv.org/abs/1604.03169
- Singh et al. (2019). PlantDoc. https://arxiv.org/abs/1911.10317
- Huynh, Nibali & He (2021). https://arxiv.org/abs/2108.08956
- Hyun et al. (2020). Class-imbalanced SSL / Suppressed Consistency Loss. https://arxiv.org/abs/2002.06815
- Lai et al. (2022). SAW. https://proceedings.mlr.press/v162/lai22b/lai22b.pdf
