# Regression Model Comparison — Machine Learning Project

This project compares multiple regression algorithms on two datasets: **age_pressure** and **bodyfat**. The goal is to demonstrate a complete ML workflow: exploratory data analysis, feature correlation analysis, model selection, cross-validation, error metrics, actual vs predicted plots, residual analysis and final conclusions.

---

## Project Overview

The project is divided into two independent parts. Each part follows the same structured workflow: data exploration → model training → cross-validated evaluation → error analysis → conclusions.

---

## Technologies Used

- Python 3
- NumPy, Pandas
- Matplotlib, Seaborn
- Scikit-learn
- Jupyter Notebook

---

## Datasets

| Dataset | Observations | Task |
|---|---|---|
| age_pressure | 15 | Predict blood pressure from age |
| bodyfat | 252 | Predict body fat percentage from body measurements |

---

## Workflow

1. Exploratory Data Analysis (EDA)
2. Correlation and feature analysis
3. Model selection and training
4. Cross-validation
5. Error metrics: MAE, RMSE, R²
6. Actual vs Predicted plots
7. Residual analysis
8. Conclusions

---

## Part 1: age_pressure Regression

### Algorithms Used

| Algorithm | Type | Reason |
|---|---|---|
| Linear Regression | Linear baseline model | Simple baseline for checking linear dependency |
| Polynomial Regression (degree 2) | Non-linear parametric model | Checks whether the relationship is curved |
| Decision Tree | Non-parametric model | Can capture irregular patterns, but may overfit on small datasets |

**Validation:** Leave-One-Out Cross-Validation was used because the dataset has only 15 observations.

---

### EDA

![EDA](assets/screenshots/regression/age_pressure/01_age_pressure_eda.png)

The EDA section shows the relationship between age and blood pressure and includes basic distribution analysis.

---

### Model Comparison — Metrics

![Metrics](assets/screenshots/regression/age_pressure/02_age_pressure_metrics.png)

Model comparison was performed using MAE and RMSE. Linear Regression achieved the best results on this small dataset.

---

### Model Fit

![Model Fit](assets/screenshots/regression/age_pressure/03_age_pressure_model_fit.png)

The model fit plot shows how well each regression curve follows the data points across the age range.

---

### Actual vs Predicted

![Actual vs Predicted](assets/screenshots/regression/age_pressure/04_age_pressure_actual_vs_predicted.png)

The actual vs predicted plot helps evaluate how close model predictions are to real values.

---

### Residual Analysis

![Residuals](assets/screenshots/regression/age_pressure/05_age_pressure_residuals.png)

Residual analysis helps detect whether prediction errors follow any visible pattern.

---

## Part 2: bodyfat Regression

### Algorithms Used

| Algorithm | Type | Reason |
|---|---|---|
| Ridge Regression | Linear model with L2 regularization | Useful when features are correlated |
| Random Forest | Ensemble tree-based model | Robust to noise and captures non-linear relationships |
| Gradient Boosting | Boosting ensemble model | Learns sequentially from previous errors and often performs well on tabular data |

**Validation:** 5-Fold Cross-Validation was used because the dataset has 252 observations.

---

### Correlation Analysis

![Correlations](assets/screenshots/regression/bodyfat/01_bodyfat_correlations.png)

Abdominal circumference has the strongest correlation with body fat percentage.

---

### Feature Distributions

![Distributions](assets/screenshots/regression/bodyfat/02_bodyfat_distributions.png)

Distribution plots show the spread and skewness of each feature in the dataset.

---

### Model Comparison — Metrics

![Metrics](assets/screenshots/regression/bodyfat/03_bodyfat_metrics.png)

Gradient Boosting achieved the lowest RMSE among the tested models.

---

### Actual vs Predicted

![Actual vs Predicted](assets/screenshots/regression/bodyfat/04_bodyfat_actual_vs_predicted.png)

The actual vs predicted plot helps evaluate how close model predictions are to real values.

---

### Residual Analysis

![Residuals](assets/screenshots/regression/bodyfat/05_bodyfat_residuals.png)

Residual plots were used to inspect model errors and possible patterns.

---

### Feature Importance

![Feature Importance](assets/screenshots/regression/bodyfat/06_bodyfat_feature_importance.png)

Feature importance shows that Abdomen is the dominant predictor for body fat estimation.

---

### Conclusions

![Conclusion](assets/screenshots/regression/bodyfat/07_bodyfat_conclusion.png)

Summary of model performance and key observations from the bodyfat regression task.

---

### Final Summary

![Final Summary](assets/screenshots/regression/bodyfat/08_final_summary.png)

Overall comparison and final remarks across both models and datasets.

---

## Key Results

### age_pressure

| Metric | Value |
|---|---|
| Best model | Linear Regression |
| MAE | 10.927 |
| RMSE | 17.370 |
| R² | 0.148 |

> Note: Small dataset size (15 observations) limits model performance and stability.

### bodyfat

| Metric | Value |
|---|---|
| Best model | Gradient Boosting |
| MAE | 3.7950 |
| RMSE | 4.7194 |
| R² | 0.6807 |
| Most important feature | Abdomen |

---

## What I Learned

- How to compare regression models using MAE, RMSE and R²
- Why validation strategy depends on dataset size (LOO-CV vs k-Fold)
- How correlation and feature importance support model interpretation
- How residual analysis helps evaluate model quality
- Why more complex models are not always better on small datasets
- Why ensemble models often perform well on tabular data

---

## Repository Structure

```
regression-ml-portfolio/
├── kordian_regresja.ipynb          # Main Jupyter notebook
├── requirements.txt
├── .gitignore
└── assets/
    └── screenshots/
        └── regression/
            ├── age_pressure/
            │   ├── 01_age_pressure_eda.png
            │   ├── 02_age_pressure_metrics.png
            │   ├── 03_age_pressure_model_fit.png
            │   ├── 04_age_pressure_actual_vs_predicted.png
            │   └── 05_age_pressure_residuals.png
            └── bodyfat/
                ├── 01_bodyfat_correlations.png
                ├── 02_bodyfat_distributions.png
                ├── 03_bodyfat_metrics.png
                ├── 04_bodyfat_actual_vs_predicted.png
                ├── 05_bodyfat_residuals.png
                ├── 06_bodyfat_feature_importance.png
                ├── 07_bodyfat_conclusion.png
                └── 08_final_summary.png
```

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook kordian_regresja.ipynb
```

---

## Author

Kordian Wojnowski — [GitHub](https://github.com/gigix119)
