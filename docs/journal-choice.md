# Journal selection

*Scientific Reports* is a multidisciplinary, open-access journal published by Nature Portfolio. It is indexed in Web of Science and Scopus, and every article undergoes peer review by independent experts. Its scope includes computational methods and their applications in medical imaging. The journal has previously published [research on seven-class skin lesion classification using HAM10000](https://www.nature.com/articles/s41598-026-46011-0).

The journal suits this study for three reasons.

1. **Editorial criteria.** *Scientific Reports* assesses whether the research is scientifically valid and technically sound, rather than how large or novel its effects appear. The present study reports both a substantial accuracy difference in one matched comparison and a small overall gain in error detection. Both findings are informative, and a journal that evaluates methodological soundness is a suitable venue for the second, smaller result.
2. **Readership.** The study examines whether similar image quality scores correspond to similar classification accuracy across different types of degradation. This question connects two areas of research represented in *Scientific Reports*. For researchers in image processing, the comparison identifies differences in classifier performance that a single quality metric can obscure. For researchers in computational dermatology, it shows how changes in image quality affect the relationship between prediction confidence and accuracy.
3. **Open access and reproducibility.** Articles are freely available, and the journal requires statements on data and code availability. The study uses a public dataset and a public classifier, and its code is available in a public repository, so these requirements can be met in full.

## Manuscript format

The manuscript follows the [Article format of *Scientific Reports*](https://www.nature.com/srep/author-instructions/submission-guidelines), which places a detailed Methods section after the Results and Discussion. It observes the main limits of the author guidelines: a title of at most 20 words, an unstructured abstract of at most 200 words, a main text of about 4,500 words, at most 60 references cited as superscripts in the Nature style, and at most 8 figures and tables.

## Subject classification

The [ACM Computing Classification System](https://dl.acm.org/ccs) places the study primarily under *Computing methodologies → Supervised learning by classification*, because the classifier assigns each photograph to one of seven predefined lesion categories. Two further concepts describe the setting: *Computing methodologies → Computer vision*, because the inputs are photographs altered by controlled image transformations, and *Applied computing → Life and medical sciences → Health informatics*, because the application is the classification of skin lesions.

Under the [AMS Mathematics Subject Classification](https://mathscinet.ams.org/mathscinet/msc/msc2020.html?s=68T07), the primary topic is artificial neural networks and deep learning (68T07), reflecting the use of a convolutional neural network. Pattern recognition (68T10) is a secondary topic because the analysis examines how changes in visual features affect class predictions. Biomedical imaging and signal processing (92C55) is a further secondary topic because the images are dermoscopic photographs and the degradations are image-processing operations.
