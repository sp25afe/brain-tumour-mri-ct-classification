# Multimodal Brain Tumour Classification Using MRI and CT Images

MSc Data Science and Analytics, University of Hertfordshire.
Student number: 25006039 | Supervisor: Wajih Ul Islam

## About

This project looks at how well deep-learning models can tell healthy brain scans from scans with a tumour, using MRI and CT images. It also tests how much the way the data is cleaned and split changes the results, and how MRI compares with CT.

The main finding so far: my first MobileNetV2 result (99.4% on MRI) was inflated, because duplicate and mirrored copies of the same scan were in both training and validation. After removing duplicates and splitting by group, the same model scores 98.8%, and a baseline CNN scores 85.3%.

## Dataset

Brain Tumor Multimodal Image (CT and MRI) by Murtoza, M.G. (2024), Kaggle.
https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri

Licence: CC BY-NC-SA 4.0. The images are **not** included in this repository. The dataset is not patient-paired, and some images have burned-in text.

## Status

| Step | Status |
|---|---|
| Data exploration and format-shortcut check | Done |
| Exact duplicate removal (MD5) | Done |
| Near-duplicate and mirrored-copy detection (MRI) | Done |
| Group-aware 70/15/15 split (MRI) | Done |
| Baseline CNN and MobileNetV2 features (MRI) | Done (validation only) |
| Sanity checks (shuffled labels, 32x32 thumbnail baseline) | Done |
| Second pretrained model on MRI | Planned |
| CT pipeline with the same duplicate checks | Planned |
| MRI vs CT comparison and Grad-CAM | Planned |
| Final evaluation on the test set (once, at the end) | Planned |
| Final report (due 11 January 2027) | Planned |

## Results so far (MRI, validation set, 685 images)

| Model | Accuracy | ROC-AUC | Missed tumours | False alarms |
|---|---|---|---|---|
| Baseline CNN | 85.3% | 0.91 | 15 | 86 |
| MobileNetV2 features + small classifier | 98.8% | 0.9991 | 5 | 3 |

Sanity checks: shuffled training labels gave 54% (close to chance); a logistic regression on 32x32 thumbnails gave 81.5%; always guessing "tumour" gives 69.6%.

All results are on the validation set. The test set has not been used.

## Notebooks

These were written and run in Kaggle (CPU only) before this repository was created.

| File | What it does |
|---|---|
| `01_data_exploration.ipynb` | Counts images, checks sizes and colour modes, tests whether image format alone predicts the label |
| `02_exact_duplicates_and_first_split.ipynb` | Finds exact duplicates and makes the first split |
| `03_preprocessing_and_baseline_cnn.ipynb` | Resizing, scaling, class weights and the baseline CNN |
| `04_mobilenetv2_first_split.ipynb` | MobileNetV2 features on the first split |
| `05_near_duplicate_detection.ipynb` | Near-duplicate and mirrored-copy detection |
| `06_clean_group_split_and_models.ipynb` | Final group-aware split and validation results |
| `07_sanity_checks.ipynb` | Shuffled-label and thumbnail checks |

Notebooks 04 to 07 will be added to this repository.

## Method in short

1. Remove exact duplicate files (889 files had copies, 512 removed).
2. Find near-duplicates and mirrored copies using 32x32 greyscale pixel correlation (threshold 0.95).
3. Group similar images and split by group, so no group appears in more than one part.
4. Resize to 224x224 greyscale and scale to 0-1. Use class weights for the class imbalance.
5. Train a small CNN from scratch and a classifier on frozen MobileNetV2 features.
6. Check the results with a shuffled-label test and a simple thumbnail baseline.

A random seed of 42 is used for the splits.

## Limitations

- One training run per model so far, and results are on a single validation split.
- The images are not patient-paired, and their original source is unknown.
- Some similar images may remain just below the 0.95 similarity cut-off.
5. Attach your submitted **PDF** (for the FPR, also your code **.txt**).
6. Click **Publish release**.
7. Write the release name in `\gitrelease{...}` on your report's cover page, then submit on Canvas.

> Keep the repository **private**. Never commit personal data. Do not delete the repository or rewrite its history. Canvas is the official submission.
