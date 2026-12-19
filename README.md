# Predicting Diabetes Risk from Health Survey Data

Tabular Data Analysis & Classification Project — CDC BRFSS 2015

**GitHub repository:** https://github.com/talhadagci/Data_Science_Proje

**Team**

| Name | Student ID | GitHub |
|---|---|---|
| Talha Dağcı | 210254066 | [@talhadagci](https://github.com/talhadagci) |
| Ümit Yaşar Süpürgeci | 210254092 | [@Sprgc](https://github.com/Sprgc) |
| Mohamad Nour Haboush | 220254002 | [@Mohamadhaboush](https://github.com/Mohamadhaboush) |

## Research question

Can we predict whether a person is healthy, prediabetic or diabetic using only answers to a health survey, and which factors matter most?

## Files

| File | Content |
|---|---|
| `data_science.ipynb` | Full pipeline with all outputs and plots |
| `diabetes_012_health_indicators_BRFSS2015.csv` | Dataset (253,680 rows, 21 features, 3-class target `Diabetes_012`) |
| `requirements.txt` | Pinned package versions |
| `Diabetes_Risk_Report.pdf` | Project report |
| `Diabetes_Risk_Presentation.pptx` | Presentation slides |

## Pipeline (notebook sections)

1. **Cleaning:** duplicate removal, stratified 80/20 split, Perceptron and LightGBM baselines, class weights
2. **Data quality and EDA:** validity checks, contradictions, IQR outliers (BMI > 70 removed from train only), Spearman correlation with the target
3. **Encoding and scaling:** ordinal features kept as ordered integers, StandardScaler fitted on train only
4. **Missing value imputation:** 6% NaN injected at random; median vs KNNImputer vs MICE
5. **Synthetic data:** SMOTE vs CTGAN; KS statistic, Wasserstein distance, correlation difference, TSTR/TRTR
6. **Tuning:** Perceptron learning rate and L2; LightGBM with Optuna and 5-fold CV
7. **TabNet:** early stopping on a real validation set, grid over n_d, n_a, n_steps, attention masks
8. **Evaluation:** macro / weighted F1, ROC-AUC, PR-AUC, ROC and PR curves, confusion matrices, overfitting check

## Main results (test set, 45,957 people)

| Model | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Perceptron | 0.442 | 0.788 | 0.688 | 0.446 |
| LightGBM | **0.446** | 0.781 | 0.733 | **0.458** |
| TabNet | 0.417 | 0.694 | **0.736** | 0.455 |

## How to run

1. Put the CSV file in the same folder as the notebook.
2. Install the packages:
   ```bash
   python -m venv venv
   venv/bin/pip install -r requirements.txt notebook   # Windows: venv\Scripts\pip ...
   ```
3. Open `data_science.ipynb` in Jupyter and run **Kernel > Restart & Run All**.

The results in the notebook were produced with Python 3.14 (Anaconda) and a CUDA GPU. A full run takes about 25 minutes with a GPU and around one hour on CPU only (CTGAN, Optuna and TabNet are the slowest parts). All random steps use `random_state = 43`.

## Data source

- Dataset: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- Feature descriptions: https://github.com/SwastikTripathi/Diabetes-Health-Indicators
- Original survey: CDC Behavioral Risk Factor Surveillance System (BRFSS), 2015.
