# Breast Cancer Detection: Binary Classification

This is my project for the Machine Learning course. I use the Breast Cancer Wisconsin (Diagnostic) dataset to predict whether a tumour is **malignant** or **benign**, and compare two models, **Logistic Regression** and a **neural network (ANN)**. I train each one twice: once on the original data, and once after balancing the training data with **SMOTE**.

Because missing a cancer is far worse than a false alarm, I treat **malignant (label 0) as the positive class**, and every precision, recall, F1 and ROC-AUC score in this project is reported for it (`pos_label=0`).

## Project structure

```
breast-cancer-classification/
├── notebooks/
│   └── Breast_Cancer_Binary_Classification.ipynb   # the full project, with outputs
├── figures/                  # every plot produced by the notebook
├── results/
│   ├── test_results.csv          # test-set metrics for the four models
│   ├── overfitting_check.csv     # train vs. test scores
│   └── cross_validation_5fold.csv
├── presentation/
│   └── slides.pdf            # the slides used in the video walkthrough
├── requirements.txt
└── README.md
```

## The data

- 569 patients, 30 numeric features (10 measurements of the cell nucleus, each as mean, standard error and worst value).
- No missing values and no duplicates, so no cleaning was needed.
- 212 malignant and 357 benign cases, a mild imbalance of about 1.68 : 1.
- The dataset ships with scikit-learn, so there is nothing to download.

<img src="figures/01_class_distribution.png" width="420"> <img src="figures/04_feature_target_correlation.png" width="420">

## Method

1. **One stratified 80/20 split** (`random_state=42`): 455 training and 114 test patients, used by all four models.
2. **Scaling inside a Pipeline**: `StandardScaler` is fitted on the training data only, so no information leaks from the test set.
3. **Stage 1**: Logistic Regression (`max_iter=10000`, default L2) and an ANN (`MLPClassifier`, hidden layers 64 and 32, ReLU, Adam, early stopping) on the original data.
4. **Stage 2**: the same models with SMOTE inside an `imblearn` pipeline (scaler → SMOTE → model). SMOTE only runs during training, so the test set stays real patients. It raises the malignant training cases from 170 to 285.
5. **Evaluation**: one shared `evaluate_model` function (accuracy, precision, recall, F1, ROC-AUC, confusion matrix), a train vs. test overfitting check, and 5-fold stratified cross-validation.

## Results (test set, malignant = positive class)

| Model | Accuracy | Recall | Precision | F1 | ROC-AUC | Missed cancers (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.9825** | 0.9762 | **0.9762** | **0.9762** | 0.9954 | 1 | **1** |
| ANN | 0.9737 | 0.9762 | 0.9535 | 0.9647 | 0.9967 | 1 | 2 |
| Logistic + SMOTE | 0.9649 | 0.9762 | 0.9318 | 0.9535 | 0.9954 | 1 | 3 |
| ANN + SMOTE | 0.9649 | 0.9762 | 0.9318 | 0.9535 | 0.9967 | 1 | 3 |

<img src="figures/10_confusion_matrices_all_models.png" width="560">

**What I found**

- **Accuracy alone isn't enough.** Predicting "benign" for everyone already scores about 63%. Malignant recall matters most, then F1 and ROC-AUC.
- **The simpler model was enough.** Logistic Regression matched the ANN's recall with higher accuracy, precision and F1.
- **No serious overfitting.** Train–test gaps are about 1 point for the baseline models and under 3.5 points with SMOTE.
- **SMOTE helped only slightly.** On the test set it caught no extra cancers and added false alarms. In cross-validation it raised malignant recall a little (LR 0.965 → 0.971, ANN 0.953 → 0.959) at the cost of some precision.

All the tables are in [`results/`](results/) and all the plots in [`figures/`](figures/).

## Limitations

- The test set has only 42 malignant cases, so one patient moves recall by 2.4 points.
- All results use the default 0.5 threshold, and the data comes from a single source.
- In the SMOTE + ANN pipeline, the early-stopping validation split is taken after SMOTE, so it contains some synthetic samples. This only affects when training stops, not the test set.

## Use of AI tools

As the course requires, here is where I used an AI assistant (Claude, by Anthropic) and what was my own work.

**My own work:** choosing the problem setup, the data exploration (section 1 of the notebook), the train/test split, building the Logistic Regression and ANN models, applying SMOTE, and running the experiments. I also recorded the video myself.

**Where I used AI:**

- **Code review:** checking my notebook for errors. It found leftover cells that failed after a runtime restart, duplicated SMOTE cells, and chart values that were typed by hand.
- **Code organisation:** helping restructure the notebook into shared model functions and one evaluation function, and adding the cross-validation and overfitting checks.
- **Writing:** drafting the explanations in the notebook, this README and the conclusions, which I reviewed and edited.
- **Presentation:** designing the slides and drafting my speaking notes for the video.
- **Learning:** explaining the concepts (scaling and data leakage, SMOTE, the metrics) step by step, so I could explain every decision in my own words.

I ran the final notebook myself, checked that every number in the README and the slides matches its output, and I can explain every part of the code.

## Setup

You need Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

I ran the final version with Python 3.13, scikit-learn 1.10, imbalanced-learn 0.14, pandas 3.0, numpy 2.5, matplotlib 3.11 and seaborn 0.13.

## How to run it

**On your computer:**

```bash
jupyter notebook notebooks/Breast_Cancer_Binary_Classification.ipynb
```

Then choose **Kernel > Restart & Run All**.

**On Google Colab:** upload the notebook and choose **Runtime > Run all**. Colab already has everything except imbalanced-learn, and the notebook installs that automatically if it's missing.

The whole notebook takes about a minute to run. Every random step uses `random_state=42`, so you should get the same numbers every time.
