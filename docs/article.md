# Image degradation and prediction reliability in skin lesion classification at matched structural similarity

## Abstract


**Keywords** Dermoscopy, image quality, structural similarity, skin lesion classification, calibration, error detection

**ACM CCS (2012)** Computing methodologies → Supervised learning by classification; Computing methodologies → Computer vision; Applied computing → Life and medical sciences → Health informatics

**AMS Mathematics Subject Classification (2020)** Primary 68T07 (Artificial neural networks and deep learning), secondary 68T10 (Pattern recognition, speech recognition), 92C55 (Biomedical imaging and signal processing)

## Introduction

Dermoscopic photographs submitted to an automated classifier can differ in focus, compression and lighting, depending on the device, its settings and the person taking the photograph. A system that screens images before classification must decide which of them are suitable for a prediction, and image quality scores offer a simple basis for that decision. Such a decision is only reliable if images with similar scores lead to similar classification accuracy.

Gaussian blur and JPEG compression can produce similar image quality scores while altering different features of a dermoscopic image. Grouping photographs by quality score alone may therefore conceal differences in classification accuracy between degradation types.

The structural similarity index (SSIM) compares local luminance, contrast and structure against a reference image<sup>1</sup>. A change in brightness and a loss of fine detail can produce similar scores through different changes in these components. SSIM alone does not identify which features a classifier uses. A direct comparison requires controlling both the source photograph and the size of the change as measured by SSIM.

Previous studies have examined how specific artefacts affect classification in dermoscopy. Akkoca Gazioglu and Kamasak evaluated several network architectures under changes in image quality and the presence of objects in the image<sup>2</sup>. Petrie and colleagues varied artefact severity and measured discrimination and specificity at fixed sensitivity for two binary tasks<sup>3</sup>. These experiments help identify the levels at which an artefact affects performance. Comparing levels across artefacts presents a separate problem. A blur radius measured in pixels has no direct equivalent on a JPEG quality scale. The analysis therefore pairs variants of the same photograph whose SSIM scores differ by at most 0.01.

The classifier's confidence provides another way to assess reliability. Maximum softmax probability is an established baseline for detecting errors<sup>4</sup>, but a classifier that assigns high confidence to its predictions can still be poorly calibrated<sup>5</sup>. For example, among predictions assigned approximately 90% confidence, a well-calibrated classifier should be correct about nine times in ten. Comparing mean confidence alone would miss a change in accuracy within that group. The analysis therefore examines confidence alongside accuracy and expected calibration error.

On natural images, benchmarks of common corruptions show that the loss in accuracy depends on both the type and the severity of the corruption<sup>6</sup>. Drenkow and Unberath studied the relationship between image quality metrics and prediction correctness on such corrupted images<sup>7</sup>. In dermoscopy, a difference in average accuracy between degradation types may have limited value for identifying individual errors. The predictive value of degradation type may also depend on whether classifier confidence is available. The studies reviewed leave two questions open in dermoscopy: whether degradation types produce different classification outcomes at matched SSIM and whether degradation type provides additional information for error detection beyond SSIM and classifier confidence.

The study evaluates a fixed seven-class ResNet18 classifier on dermoscopic photographs from HAM10000<sup>8,9</sup>. Each photograph undergoes Gaussian blur, JPEG compression, resolution reduction and brightness adjustment separately. Three research questions guide the analysis.

1. **RQ1.** How does accuracy differ between degradation types when variants of the same photograph have similar SSIM scores?
2. **RQ2.** For these matched pairs, how do mean confidence and expected calibration error differ between degradation types?
3. **RQ3.** How does adding degradation type to SSIM affect error detection and the estimation of correctness probabilities, with and without access to classifier confidence?

The study combines a within-photograph comparison across all six pairs of degradation types with an evaluation of five logistic regression models on the full set of degraded test images. The paired comparison holds the source image fixed. The regression analysis measures the additional predictive value of knowing the degradation type. Both analyses account for repeated photographs of a lesion when estimating uncertainty. The experiment assumes access to an original image and a record of the transformation applied to it. These inputs may be unavailable for an incoming photograph.

Among 1,401 matched blur and JPEG pairs, accuracy was 8.57 percentage points lower for blur (95% confidence interval 5.80 to 10.97), while the estimated difference in mean confidence was close to zero (0.002 percentage points; 95% confidence interval −1.12 to 1.11). Across all 30,160 degraded test images, adding degradation type increased the area under the receiver operating characteristic curve for error detection by 0.0090 (0.0054 to 0.0130) with SSIM alone and by 0.0024 (0.0006 to 0.0044) when confidence was also available. Thus, a substantial accuracy difference in a specific comparison coexisted with a small overall gain in error detection.

The Results section illustrates the matching procedure on a validation example before presenting the test comparisons. The Discussion examines how the findings depend on the classifier and the available matches. The Methods section details image preparation, pair selection, estimation of correctness and uncertainty analysis.

## Results

### A worked example on 35 validation images

The classifier correctly labelled 29 of 35 original photographs (82.86%) and 486 of their 700 transformed variants (69.43%). The sample contained five distinct lesions per class. Figure 1 illustrates how the matching procedure selected two versions of photograph ISIC_0026060.

1. **Establish the reference.** The classifier assigned the original photograph to its recorded class, benign keratosis-like lesions (bkl), with confidence 0.865.
2. **Select the closest pair.** Five blur radii and five JPEG quality settings yielded 25 possible comparisons. A blur radius of 1 pixel and JPEG quality 90 produced the smallest absolute SSIM difference. The two scores were 0.947752 and 0.947976. Their difference of 0.000224 fell within the 0.01 tolerance.
3. **Compare predictions.** The blurred image received the incorrect label akiec with confidence 0.939. The compressed image retained the correct label bkl with confidence 0.777. The blurred variant therefore contributed −1 to the sum of paired correctness differences and +0.162 to the sum of confidence differences.
4. **Estimate correctness.** The logistic model using SSIM, confidence and degradation type assigned probabilities of correctness of 0.824 to the blurred variant and 0.783 to the compressed variant. It assigned a higher probability of correctness to the incorrect prediction than to the correct one.

![Figure 1. Two matched comparisons for validation photograph ISIC_0026060. The first row compares blur with JPEG compression and the second compares JPEG compression with reduced resolution. The examples are the first two pairs in image identifier order with exactly one correct prediction and an SSIM gap of at most 0.01.](../results/case_study/walkthrough.png)

Of the 35 photographs, 31 had an eligible blur–JPEG pair. Both predictions were correct in 20 pairs, only blur was correct in one, only JPEG was correct in six and both were wrong in four. The paired accuracy difference was therefore (1 − 6)/31, or −16.13 percentage points. The balanced sample illustrates the calculation. All subsequent estimates use the separate test partition.

### Classification across degradation levels

On the 1,508 original test photographs, accuracy was 74.87%, balanced accuracy was 70.82% and macro-F1 was 0.605. Mean confidence reached 82.44%, with an expected calibration error (ECE) of 0.076. Across the 20 transformations, accuracy ranged from 33.69% at a brightness factor of 1.8 to 76.86% at JPEG quality 90 (Fig. 2).

![Figure 2. Accuracy, balanced accuracy, macro-F1 and mean confidence across the five settings of each transformation. Each point represents 1,508 photographs. The dashed line marks accuracy on the original photographs.](../results/analysis/performance.png)

Blur reduced accuracy from 74.87% at radius 0.25 to 54.31% at radius 4. At radius 4, mean confidence remained at 74.43% and ECE reached 0.202. Reducing the intermediate image size to 32 × 32 pixels yielded 55.70% accuracy and an ECE of 0.194. At JPEG quality 10, accuracy fell to 59.68% while mean confidence fell to 66.17%, with an ECE of 0.068. The two extreme brightness settings differed markedly. Darkening by a factor of 0.4 yielded 50.13% accuracy, whereas increasing brightness by a factor of 1.8 yielded 33.69% accuracy and the highest ECE (0.330).

### Accuracy, confidence and calibration at matched structural similarity

**Table 1. Paired test results at an SSIM tolerance of 0.01.** Each cell with two values follows the order of the transformations in the first column. Differences are first minus second in percentage points, with 95% lesion bootstrap intervals. ECE is on a scale from 0 to 1.

| Comparison | Pairs | Accuracy (%) | Accuracy difference (95% CI) | Mean confidence (%) | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blur / brightness | 1,190 | 66.22 / 69.92 | −3.70 (−6.83, −0.75) | 80.54 / 79.44 | 0.143 / 0.096 |
| Blur / JPEG | 1,401 | 67.09 / 75.66 | −8.57 (−10.97, −5.80) | 81.39 / 81.39 | 0.144 / 0.068 |
| Blur / resolution | 1,508 | 56.83 / 58.09 | −1.26 (−2.34, −0.26) | 75.22 / 75.61 | 0.185 / 0.176 |
| Brightness / JPEG | 1,471 | 69.41 / 74.78 | −5.37 (−7.78, −3.06) | 78.91 / 79.39 | 0.095 / 0.057 |
| Brightness / resolution | 1,471 | 72.94 / 69.41 | 3.54 (1.21, 5.81) | 80.29 / 81.59 | 0.078 / 0.122 |
| JPEG / resolution | 1,496 | 75.07 / 68.38 | 6.68 (4.21, 9.10) | 81.25 / 81.74 | 0.062 / 0.134 |

The largest accuracy difference occurred in the blur–JPEG comparison (Table 1). The 1,401 matched photographs represented 1,069 lesions. Only JPEG was correct in 199 pairs and only blur was correct in 79. The mean absolute SSIM gap was 0.00367. Mean confidence differed by 0.002 percentage points (95% CI −1.12 to 1.11), although ECE was more than twice as high for blur. Brightness adjustment and reduced resolution showed a different pattern. Brightness adjustment yielded higher accuracy and lower mean confidence, with a confidence difference of −1.30 percentage points (95% CI −2.32 to −0.32).

The selected settings depended on the two transformations under comparison. For example, blur accuracy ranged from 56.83% against reduced resolution to 67.09% against JPEG. Increasing the tolerance to 0.02 preserved the direction of all six accuracy differences. The blur–JPEG comparison then included 1,506 photographs and the difference was −9.10 percentage points.

### Error detection and accuracy after deferral

The classifier made 10,108 errors across 30,160 transformed test images. The error prevalence of 33.51% provides the reference level for average precision (AP). Table 2 reports the ability of each estimator to rank errors by risk and to estimate the probability of a correct prediction.

**Table 2. Correctness estimators on all transformed test images.** Higher values indicate better error ranking for area under the receiver operating characteristic curve (AUROC) and AP. Lower Brier scores indicate smaller probability errors. The last two columns report accuracy among retained predictions.

| Estimator and inputs | Error AUROC | AP | Brier score | 10% deferred | 20% deferred |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · SSIM | 0.6238 | 0.4484 | 0.2146 | 68.46% | 71.01% |
| B · SSIM and type | 0.6328 | 0.4552 | 0.2137 | 68.52% | 71.37% |
| C · SSIM and confidence | 0.7695 | 0.5801 | 0.1838 | 70.09% | 73.62% |
| D · SSIM, confidence and type | 0.7719 | 0.5843 | 0.1828 | 70.13% | 73.74% |
| E · Confidence | 0.7648 | 0.5838 | 0.1846 | 70.25% | 73.62% |

Adding degradation type increased error AUROC by 0.0090 for B relative to A (95% CI 0.0054 to 0.0130) and by 0.0024 for D relative to C (95% CI 0.0006 to 0.0044). For D relative to C, AP increased by 0.0041 and the Brier score decreased by 0.0010.

Without deferral, accuracy was 66.49%. At 10% deferral, the confidence-only estimator E produced the highest observed retained accuracy (70.25%). At 20% deferral, estimator D set aside 6,032 predictions containing 3,771 errors. The remaining 24,128 predictions had an accuracy of 73.74%, compared with 73.62% for both C and E.

## Discussion


## Methods

### Dermoscopic images and lesion-level partitions

HAM10000 contains 10,015 dermoscopic photographs of 7,470 lesions collected in Austria and Australia. Reference diagnoses derive from histopathology, follow-up, expert consensus or confocal microscopy<sup>8</sup>. The seven categories are actinic keratoses and intraepithelial carcinoma (akiec), basal cell carcinoma (bcc), benign keratosis-like lesions (bkl), dermatofibroma (df), melanoma (mel), melanocytic naevi (nv) and vascular lesions (vasc). Melanocytic naevi account for 6,705 photographs.

The partitioning procedure reproduced the classifier author's published split algorithm<sup>10</sup>. Sorting the unique lesion identifiers and shuffling them with Python's random number generator (seed 42) assigned the first 5,229 lesions to training (6,986 photographs), the next 1,120 to validation (1,521 photographs) and the remaining 1,121 to testing (1,508 photographs). A check of all identifiers confirmed that each lesion occurred in a single partition. Patient-level separation remains unknown. The published weights alone cannot establish the exact membership of the original training set.

The worked example used one photograph per lesion, retaining the first by image identifier before sampling five lesions per class from validation with seed 42. Excluding all photographs of the 35 selected lesions left 1,471 photographs of 1,085 lesions for fitting the example's correctness estimators. The full experiment used the entire validation partition for fitting and reserved the test partition for evaluation.

### Fixed classifier and controlled image transformations

The public ResNet18 weights<sup>9</sup> remained fixed throughout. Bilinear resizing of each RGB photograph produced a reference image $x_i$ of 224 × 224 pixels. Each transformation $T_{d,a}$ of type $d$ and setting $a$ acted independently on this reference to produce $v_{i,d,a}=T_{d,a}(x_i)$. The four transformations yielded 20 variants per photograph.

- **Gaussian blur** used Pillow radii of 0.25, 0.5, 1, 2 and 4 pixels.
- **JPEG recompression** measured the effect of an additional compression cycle because the HAM10000 source photographs were already stored as JPEG files. For each quality setting (90, 70, 50, 30 and 10), Pillow independently encoded the same 224 × 224 RGB reference image using lossy baseline JPEG with 4:2:0 chroma subsampling, then decoded the result back to RGB. The reconstructed image retained its spatial dimensions, but decoding could not recover information discarded during compression. Pixel values could therefore differ from those of the reference image, particularly around fine details and edges. SSIM compared each reconstruction with the resized reference image. The classifier received the same reconstruction after input normalisation.
- **Resolution reduction** resized the image to a square of side 192, 128, 96, 64 or 32 pixels and restored it to 224 × 224 pixels using bilinear interpolation in both steps.
- **Brightness adjustment** multiplied channel intensities by 0.4, 0.7, 1.2, 1.5 or 1.8 and clipped the results to the 8-bit range.

After similarity measurement, the classifier input pipeline scaled RGB intensities to the unit interval, subtracted channel means (0.485, 0.456, 0.406) and divided by standard deviations (0.229, 0.224, 0.225). For logits $z_k$ and reference label $y_i$, the class probabilities, predicted label, confidence and correctness indicator were

$$
p_k=\frac{\exp(z_k)}{\sum_{j=1}^{7}\exp(z_j)},\qquad
\hat y=\arg\max_k p_k,\qquad c=\max_k p_k,\qquad t=\mathbf{1}\{\hat y=y_i\}.
$$

### Structural similarity and within-image matching

The structural similarity score $q_{i,d,a}$ averages local SSIM values over spatial positions and RGB channels. For a reference patch $x$ and its transformed counterpart $v$, the local index<sup>1</sup> is

$$
\mathrm{SSIM}(x,v)=
\frac{(2\mu_x\mu_v+C_1)(2\sigma_{xv}+C_2)}
{(\mu_x^2+\mu_v^2+C_1)(\sigma_x^2+\sigma_v^2+C_2)}.
$$

The scikit-image implementation used Gaussian weights with standard deviation 1.5 pixels for local means, variances and covariance, with population normalisation. The constants were $C_1=(0.01\times255)^2$ and $C_2=(0.03\times255)^2$.

For each photograph and each of the six unordered pairs of types $d,e$, the algorithm evaluated all 25 combinations of settings and selected

$$
(a_i^*,b_i^*)=\arg\min_{a,b}\left|q_{i,d,a}-q_{i,e,b}\right|.
$$

Ties favoured the smaller first parameter, then the smaller second parameter, with types ordered alphabetically. The matched set $M_{de}$ included a photograph if the minimum gap was at most 0.01. A sensitivity analysis repeated selection at 0.02. Each photograph contributed at most one pair per comparison. For $n=|M_{de}|$, the paired difference for either correctness or confidence was

$$
\Delta_{de}(u)=\frac{1}{n}\sum_{i\in M_{de}}
\left(u_{i,d,a_i^*}-u_{i,e,b_i^*}\right),\qquad u\in\{t,c\}.
$$

Multiplying by 100 expresses the difference in percentage points. Calibration was assessed separately on each side of the same matched set. This design controls the source photograph and limits the difference in structural similarity while allowing the transformation to vary.

### Estimation of prediction correctness

Five logistic regressions estimated the probability of a correct prediction from the feature combinations in Table 2. For a feature vector $f$, the estimate was

$$
\hat r(f)=\frac{1}{1+\exp[-(\beta_0+\beta^\top f)]}.
$$

The full analysis used all 30,420 transformed validation images for fitting and all 30,160 transformed test images for scoring, including unmatched variants. Numerical features used validation means and standard deviations. Three binary indicators encoded degradation type with blur as the reference. Each scikit-learn regression used L2 regularisation, inverse regularisation strength $C=1$, the L-BFGS solver, a tolerance of $10^{-6}$ and a limit of 1,000 iterations.

The comparisons B minus A and D minus C isolate the contribution of type without and with classifier confidence, respectively. Estimator E provides a confidence-only baseline. The score $1-\hat r$ ranks predictions by estimated error risk.

### Performance measures and lesion-level bootstrap

Accuracy is the proportion of correct predictions. To give equal weight to all seven classes, balanced accuracy averages class recalls and macro-F1 averages the class-specific harmonic means of precision and recall. Undefined class scores take the value zero. Ten equal-width confidence bins partition the unit interval, with confidence 1 assigned to the final bin. For $N$ predictions, expected calibration error and the Brier score are

$$
\mathrm{ECE}=\sum_{b:\,n_b>0}\frac{n_b}{N}
\left|\bar t_b-\bar c_b\right|,\qquad
\mathrm{Brier}=\frac{1}{N}\sum_{i=1}^{N}(\hat r_i-t_i)^2.
$$

Here $n_b$ counts predictions in bin $b$, and the bars denote bin means. ECE measures agreement between classifier confidence and observed accuracy. The Brier score assesses the fitted probabilities of correctness. Error AUROC and AP treat incorrect predictions as positive cases. Simulated deferral excluded the 10% or 20% of variants with highest estimated error risk, using a seeded random permutation (42) to settle ties. Retained accuracy is the proportion correct among the remaining predictions.

For each paired comparison, 1,000 bootstrap replicates sampled lesion identifiers with replacement (seed 42). Each sampled lesion contributed all its associated observations with the same multiplicity on both sides of the comparison. The 2.5th and 97.5th percentiles of the replicate differences defined the 95% intervals. The estimators remained fixed during resampling. Intervals cover paired accuracy and confidence differences and changes in AUROC, AP and Brier score for the two type comparisons. They carry no adjustment for multiple comparisons. Results for individual settings, ECE and deferral are descriptive.

## Data availability

The [HAM10000 collection](https://doi.org/10.7910/DVN/DBW86T) provides the original photographs and diagnostic metadata. The [study repository](https://github.com/floreroxana11/skin-lesion-image-quality) contains the lesion partitions and results for the validation example, classification experiments, matched comparisons and bootstrap analyses.

## Code availability

The [analysis scripts](https://github.com/floreroxana11/skin-lesion-image-quality/tree/main/scripts) implement image transformation, classification, matching, correctness estimation and lesion-level resampling. The repository lists Python dependencies in [requirements.txt](https://github.com/floreroxana11/skin-lesion-image-quality/blob/main/requirements.txt). The classifier weights are available separately<sup>9</sup>.

## References

1. Wang, Z., Bovik, A. C., Sheikh, H. R. & Simoncelli, E. P. Image quality assessment: from error visibility to structural similarity. *IEEE Trans. Image Process.* **13**, 600–612 (2004). <https://doi.org/10.1109/TIP.2003.819861>
2. Akkoca Gazioglu, B. S. & Kamasak, M. E. Effects of objects and image quality on melanoma classification using deep neural networks. *Biomed. Signal Process. Control* **67**, 102530 (2021). <https://doi.org/10.1016/j.bspc.2021.102530>
3. Petrie, T. C. et al. Quantifying acceptable artefact ranges for dermatologic classification algorithms. *Skin Health Dis.* **1**, e19 (2021). <https://doi.org/10.1002/ski2.19>
4. Hendrycks, D. & Gimpel, K. A baseline for detecting misclassified and out-of-distribution examples in neural networks. In *International Conference on Learning Representations* (2017). <https://arxiv.org/abs/1610.02136>
5. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. On calibration of modern neural networks. *Proc. Mach. Learn. Res.* **70**, 1321–1330 (2017). <https://proceedings.mlr.press/v70/guo17a.html>
6. Hendrycks, D. & Dietterich, T. Benchmarking neural network robustness to common corruptions and perturbations. In *International Conference on Learning Representations* (2019). <https://arxiv.org/abs/1903.12261>
7. Drenkow, N. & Unberath, M. A causal framework for aligning image quality metrics and deep neural network robustness. Preprint at <https://arxiv.org/abs/2503.02797> (2025).
8. Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Sci. Data* **5**, 180161 (2018). <https://doi.org/10.1038/sdata.2018.161>
9. miloszkrawczyk. Skin lesion classifier (HAM10000). Model card and weights. <https://huggingface.co/miloszkrawczyk/skin-lesion-classifier> (accessed 14 November 2026).
10. miloszkrawczyk. Melanoma classifier. [Lesion partitioning code](https://github.com/miloszkrawczyk/melanoma-classifier/blob/b3ed99dc4b370ea97f799f096e0c148bf5d82bdd/src/data.py) and [ResNet18 training record](https://github.com/miloszkrawczyk/melanoma-classifier/blob/b3ed99dc4b370ea97f799f096e0c148bf5d82bdd/results/04-resnet18.txt). GitHub (revision b3ed99d).

## Author contributions

## Competing interests
