---
title: "Image degradation and prediction reliability in skin lesion classification at matched structural similarity"
lang: en-GB
---

# Abstract

<!-- Summarise the question, paired design, main estimates and scope in one paragraph after checking the final tables. -->

**Keywords** Dermoscopy, image quality, structural similarity, skin lesion classification, calibration, error detection

**ACM CCS (2012)** Computing methodologies → Supervised learning by classification

**AMS Mathematics Subject Classification (2020)** Primary 68T07 (Artificial neural networks and deep learning), secondary 68T10 (Pattern recognition, speech recognition)

# Introduction

A blurred photograph of a skin lesion and a compressed copy of the same photograph can look equally similar to the original according to an image quality metric. Would a classifier be equally likely to identify the lesion correctly in both copies? The answer matters whenever researchers use a single quality score to group images for model evaluation. An average across a quality band can conceal differences between the kinds of distortion represented in that band.

The structural similarity index (SSIM) compares local luminance, contrast and structure against a reference image.^1^ A change in brightness and a loss of fine detail can produce similar scores through different changes in these components. SSIM alone does not identify which features a classifier uses. A direct comparison requires controlling both the source photograph and the size of the change as measured by SSIM.

Previous studies have examined how specific artefacts affect classification in dermoscopy. Akkoca Gazioglu and Kamasak evaluated several network architectures under changes in image quality and the presence of objects in the image.^2^ Petrie and colleagues varied artefact severity and measured discrimination and specificity at fixed sensitivity for two binary tasks.^3^ These experiments help identify the levels at which an artefact affects performance. Comparing levels across artefacts presents a separate problem. A blur radius measured in pixels has no direct equivalent on a JPEG quality scale. We address this problem by selecting pairs of variants of each photograph whose SSIM scores differ by at most 0.01.

The classifier's confidence provides another way to assess reliability. Maximum softmax probability is an established baseline for detecting errors,^4^ but a classifier that assigns high confidence to its predictions can still be poorly calibrated.^5^ For example, among predictions assigned approximately 90% confidence, a well-calibrated classifier should be correct about nine times in ten. Comparing mean confidence alone would miss a change in accuracy within that group. We therefore examine confidence alongside accuracy and expected calibration error.

Drenkow and Unberath studied the relationship between image quality metrics and prediction correctness on corrupted natural images.^6^ Their work motivates a further question for dermoscopy. If an evaluator already knows the SSIM score and the classifier's confidence, how much additional information does the type of degradation provide about a possible error? Two degradation types could differ considerably in average accuracy yet offer little help in identifying individual mistakes.

We study these questions using a fixed seven-class ResNet18 classifier and dermoscopic photographs from HAM10000.^7,8^ Each photograph undergoes Gaussian blur, JPEG compression, resolution reduction and brightness adjustment separately. We ask three research questions.

1. **RQ1.** How does accuracy differ between degradation types when variants of the same photograph have similar SSIM scores?
2. **RQ2.** For these matched pairs, how do mean confidence and expected calibration error differ between degradation types?
3. **RQ3.** How much does adding degradation type to SSIM improve error detection and the estimation of correctness probabilities, with and without access to classifier confidence?

Our contribution combines a within-photograph comparison across all six pairs of degradation types with an evaluation of five logistic regression models on the full set of degraded test images. The paired comparison holds the source image fixed. The regression analysis measures the additional predictive value of knowing the degradation type. Both analyses account for repeated photographs of a lesion when estimating uncertainty. The experiment assumes access to an original image and a record of the transformation applied to it. These inputs may be unavailable for an incoming photograph.

Among 1,401 matched blur and JPEG pairs, accuracy was 8.57 percentage points lower for blur, while mean confidence differed by less than 0.01 percentage points. Across all 30,160 degraded test images, adding degradation type increased the area under the receiver operating characteristic curve for error detection by 0.0090 with SSIM alone and by 0.0024 when confidence was also available. Thus, a substantial accuracy difference in a specific comparison coexisted with a small overall gain in error detection.

The Results section illustrates the matching procedure on a validation example before presenting the test comparisons. The Discussion examines how the findings depend on the classifier and the available matches. The Methods section details image preparation, pair selection, estimation of correctness and uncertainty analysis.

# Results

## A worked example on 35 validation images

## Classification across degradation levels

## Accuracy, confidence and calibration at matched structural similarity

## Error detection and accuracy after deferral

# Discussion

<!-- Address RQ1–RQ3, prior studies, uncertainty, limitations and future work. -->

# Methods

## Dermoscopic images and lesion-level partitions

## Fixed classifier and controlled image transformations

## Structural similarity and within-image matching

## Estimation of prediction correctness

## Performance measures and lesion-level bootstrap

# Data availability

# Code availability

# References

1. Wang, Z., Bovik, A. C., Sheikh, H. R. & Simoncelli, E. P. Image quality assessment: from error visibility to structural similarity. *IEEE Trans. Image Process.* **13**, 600–612 (2004). <https://doi.org/10.1109/TIP.2003.819861>
2. Akkoca Gazioglu, B. S. & Kamasak, M. E. Effects of objects and image quality on melanoma classification using deep neural networks. *Biomed. Signal Process. Control* **67**, 102530 (2021). <https://doi.org/10.1016/j.bspc.2021.102530>
3. Petrie, T. C. et al. Quantifying acceptable artefact ranges for dermatologic classification algorithms. *Skin Health Dis.* **1**, e19 (2021). <https://doi.org/10.1002/ski2.19>
4. Hendrycks, D. & Gimpel, K. A baseline for detecting misclassified and out-of-distribution examples in neural networks. In *International Conference on Learning Representations* (2017). <https://arxiv.org/abs/1610.02136>
5. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. On calibration of modern neural networks. *Proc. Mach. Learn. Res.* **70**, 1321–1330 (2017). <https://proceedings.mlr.press/v70/guo17a.html>
6. Drenkow, N. & Unberath, M. A causal framework for aligning image quality metrics and deep neural network robustness. Preprint at <https://arxiv.org/abs/2503.02797> (2025).
7. Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Sci. Data* **5**, 180161 (2018). <https://doi.org/10.1038/sdata.2018.161>
8. miloszkrawczyk. Skin lesion classifier (HAM10000). Model card and weights. <https://huggingface.co/miloszkrawczyk/skin-lesion-classifier>.

# Author contributions

# Competing interests
