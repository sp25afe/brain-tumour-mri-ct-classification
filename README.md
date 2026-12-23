# Multimodal Brain Tumour Classification Using MRI and CT Images

MSc Data Science and Analytics, University of Hertfordshire.
Student number: 25006039 | Supervisor: Wajih Ul Islam

## About

This project looks at how well deep-learning models can tell healthy brain scans from scans with a tumour, using MRI and CT images. It also tests how much the way the data is cleaned and split changes the results, and how MRI compares with CT.

Main findings:

1. **Duplicates inflated my first results.** My first MobileNetV2 result on MRI was about 99%, but exact duplicates and near-duplicate (including mirrored) copies of the same scan were in both training and validation. Splitting by group removed this. In CT, 1,809 of 4,615 images (39%) have a near-identical twin above 0.99 similarity.
2. **Border and text cues.** Grad-CAM showed that some CT predictions focused on burned-in text and image borders instead of the lesion. Blanking the outer 15% of each image cost CT about 2.5 to 3 points of accuracy in cross-validation, and MRI about 0 to 1.5 points.
3. **Final test results (EfficientNetB0, borders masked, test set used once):** MRI 95.6% accuracy, CT 96.6% accuracy, ROC-AUC 0.995 for both. The two modalities perform similarly on the test set; the differences are within the uncertainty.

## Dataset

Brain Tumor Multimodal Image (CT and MRI) by Murtoza, M.G. (2024), Kaggle.
https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri

Licence: CC BY-NC-SA 4.0. The original images are **not** included in this repository. A few Grad-CAM figures show individual scans from the dataset (non-commercial, academic use, with this attribution). Some scans contain burned-in text, so the Grad-CAM figure that showed such text has been removed. The dataset is not patient-paired and has no patient IDs.

## Status

| Step | Status |
|---|---|
| Data exploration and format-shortcut check | Done |
| Exact duplicate removal (MD5) | Done |
| Near-duplicate and mirrored-copy detection (MRI and CT) | Done |
| Group-aware 70/15/15 split (MRI and CT) | Done |
| Baseline CNN, MobileNetV2 and EfficientNetB0 features (MRI and CT) | Done |
| Sanity checks (shuffled labels, 32x32 thumbnail baseline) | Done |
| 5-fold group-aware cross-validation (MRI and CT) | Done |
| Border masking test and Grad-CAM | Done |
| MRI vs CT comparison | Done |
| Final evaluation on the test set (once) | Done |
| Final report (due 11 January 2027) | In progress |

## Results

All validation and cross-validation results use only the training and validation images. The test set was used once, at the end, for the final models only.

### Validation set (group-aware split, one run, seed 42)

| Modality | Model | Accuracy | ROC-AUC | Missed tumours | False alarms |
|---|---|---|---|---|---|
| MRI (685 images) | Baseline CNN | 82.6% | 0.904 | 52 | 67 |
| MRI | MobileNetV2 features | 98.0% | 0.998 | 5 | 9 |
| MRI | EfficientNetB0 features | 98.7% | 0.998 | 4 | 5 |
| CT (650 images) | Baseline CNN | 89.7% | 0.942 | 34 | 33 |
| CT | MobileNetV2 features | 93.7% | 0.980 | 27 | 14 |
| CT | EfficientNetB0 features | 96.3% | 0.990 | 18 | 6 |

### 5-fold group-aware cross-validation (mean ± standard deviation of accuracy)

| Modality | Model | Normal images | Borders masked |
|---|---|---|---|
| MRI | MobileNetV2 features | 0.978 ± 0.008 | 0.963 ± 0.018 |
| MRI | EfficientNetB0 features | 0.970 ± 0.013 | 0.971 ± 0.013 |
| CT | MobileNetV2 features | 0.951 ± 0.008 | 0.926 ± 0.013 |
| CT | EfficientNetB0 features | 0.962 ± 0.013 | 0.933 ± 0.010 |

The differences between the two pretrained models are mostly within the fold-to-fold spread, so I do not claim that one is clearly better. Tumour recall is the weakest metric for CT (about 0.91 to 0.95).

### Test set (EfficientNetB0, borders masked, used once)

The model and pipeline were chosen before looking at the test set, by the rule "highest cross-validation mean accuracy" on the masked pipeline.

| Modality | Images | Accuracy | Tumour recall | Healthy recall | ROC-AUC |
|---|---|---|---|---|---|
| MRI | 711 | 95.6% | 96.4% | 94.7% | 0.995 |
| CT | 641 | 96.6% | 96.6% | 96.5% | 0.995 |

### Sanity checks

| Check | MRI | CT |
|---|---|---|
| Shuffled training labels (should be chance) | 52.1% | 52.2% |
| Logistic regression on 32x32 thumbnails | 81.5% | 84.3% |
| Always guess the majority class | 69.6% | 55.1% |
| Decision tree using only image size and colour mode | 83.6% | 62.6% |

## Notebooks

These were written and run in Kaggle (CPU only). The notebooks are consecutive parts of one pipeline, so later notebooks use variables created in earlier ones. Run them in order. A full run takes about an hour.

| File | What it does |
|---|---|
| `01_data_exploration.ipynb` | Counts images, checks sizes and colour modes, tests whether image format alone predicts the label |
| `02_exact_duplicates_and_first_split.ipynb` | Finds exact duplicates and makes the first split |
| `03_preprocessing_and_baseline_cnn.ipynb` | Resizing, scaling, class weights and the baseline CNN |
| `04_mobilenetv2_first_split.ipynb` | MobileNetV2 features on the first split |
| `05_near_duplicate_detection.ipynb` | Near-duplicate and mirrored-copy detection |
| `06_clean_group_split_and_models.ipynb` | Final group-aware split and MRI baseline CNN |
| `07_sanity_checks.ipynb` | Shuffled-label and thumbnail checks |
| `08_efficientnetb0_mri.ipynb` | EfficientNetB0 on MRI, training curves, confusion matrices and ROC |
| `09_cross_validation_mri.ipynb` | 5-fold group-aware cross-validation for MRI |
| `10_ct_setup_and_near_duplicates.ipynb` | CT loading, features and near-duplicate check |
| `11_ct_group_split_and_models.ipynb` | CT group split, models and charts |
| `12_ct_sanity_checks_and_cross_validation.ipynb` | CT sanity checks and cross-validation |
| `13_border_masking_and_gradcam.ipynb` | Border masking tests (MRI and CT) and Grad-CAM |
| `14_mri_vs_ct_comparison_and_test_set.ipynb` | MRI vs CT comparison chart and the one-time test-set evaluation |

Figures are in the `figures` folder.

## Method in short

1. Remove exact duplicate files (889 files had copies, 512 removed).
2. Find near-duplicates and mirrored copies using 32x32 greyscale pixel correlation (threshold 0.95).
3. Group similar images and split by group (70/15/15), so no group appears in more than one part.
4. Resize to 224x224 greyscale and scale. Use class weights for imbalance.
5. Train a small CNN from scratch, and small classifiers on frozen MobileNetV2 and EfficientNetB0 features.
6. Check stability with 5-fold group-aware cross-validation and sanity checks.
7. Repeat with the outer 15% border of each image blanked, and inspect predictions with Grad-CAM.
8. Evaluate the chosen models once on the test set.

A random seed of 42 is used for splits and models.

## Limitations

- Results are close but not identical between runs and sessions (about 1 point), even with fixed seeds, because of CPU non-determinism. Earlier versions of notebooks 01 to 07 in this repository's history were produced before seeds were added; the current versions are from the final full run.
- The images are not paired by patient, there are no patient IDs, and duplicates are inferred from image similarity. The 0.95 similarity threshold was a judgement call. 4 MRI groups and 11 CT groups contain both labels.
- Grad-CAM was checked on a small number of images and is qualitative. For some CT images it focused on text and borders. Border masking reduces this but does not remove it. For healthy MRI images, attention was often on peripheral regions. Brain segmentation or skull stripping would be a better fix (future work).
- The test sets are small (711 MRI and 641 CT images), and near-duplicate groups mean the images are not fully independent.
- The two modalities come from different sources, so a difference between them does not show that one modality is inherently harder.
- These results are not clinical evidence.
