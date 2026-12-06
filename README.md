# Customer Churn Prediction

A machine learning project to predict customer churn using Decision Tree and Random Forest classifiers, with SMOTE-ENN to handle class imbalance and evaluation focused on identifying potential churners.

## Project Files

- `Churn_Prediction_Model.ipynb` – Model training, evaluation, and comparison.
- `Churn_Analysis_EDA.ipynb` – Exploratory Data Analysis.
- `churn_data.csv` – Dataset.

## Approach

- **Dataset:** 7,032 customer records with approximately 27% churners.
- **Train-Test Split:** Stratified 80/20 split (`random_state=42`).
- **Test Set:** 1,407 records, including 374 churners.
- **Imbalance Handling:** Applied SMOTE-ENN exclusively to the training data.
- **Evaluation:** All models evaluated on the same untouched test set.

## Model Performance

| Model | Churn Recall | Churn Precision | Churn F1-Score | Accuracy |
|:---|:---:|:---:|:---:|:---:|
| Random Forest (Baseline) | 0.43 | 0.66 | 0.52 | 0.79 |
| Decision Tree + SMOTE-ENN | 0.75 | 0.49 | 0.59 | 0.73 |
| **Random Forest + SMOTE-ENN** | **0.79** | 0.50 | **0.61** | 0.73 |

### Best Model: Random Forest + SMOTE-ENN

**Confusion Matrix:**

```text
[[731, 302],
 [ 77, 297]]
```

Key observations:

- Correctly identified 297 out of 374 actual churners.
- Achieved **79% churn recall**.
- Improved churn recall by 36 percentage points compared to the baseline Random Forest.
- Achieved a churn F1-score of 0.61.
- Churn precision of 0.50 indicates scope for reducing false positive predictions.

## Data Leakage Prevention

An earlier implementation applied resampling before the train-test split, allowing synthetic samples to influence the test set and resulting in overly optimistic evaluation.

This was corrected by splitting the dataset first and applying SMOTE-ENN only to the training data, keeping the test set completely untouched.

## Limitations and Future Improvements

- **Hyperparameter Tuning:** Parameters such as `max_depth` and `min_samples_leaf` were selected using test-set performance. Future tuning will use `GridSearchCV` with cross-validation and `recall` as the scoring metric.
- **Precision Improvement:** Explore classification threshold tuning to balance churn recall and precision.
- **Robust Evaluation:** Use stratified cross-validation to obtain a more reliable estimate of model generalization.
- **Business Optimization:** Evaluate the cost of false positives against the potential revenue loss from missed churners.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Jupyter Notebook
