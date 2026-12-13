# Cirrhosis Patient Outcome Prediction (Multi-class Classification)

Predicting the outcome of patients with liver cirrhosis from clinical data.
Each patient belongs to one of three classes:

| Class | Meaning |
|---|---|
| `C` | Censored (alive) |
| `CL` | Censored due to liver transplant |
| `D` | Death |

The task is evaluated with **multi-class log loss**, so the model outputs a probability for each class.

## Approach

1. **Data cleaning**: normalized column names, dropped the ID column and an invalid status label
2. **Preprocessing** with scikit-learn `Pipeline` + `ColumnTransformer`
   - numeric features: mean imputation + `StandardScaler`
   - categorical features (drug, sex, ascites, hepatomegaly, spiders, edema): most-frequent imputation + `OneHotEncoder`
3. **Modeling**: tried Random Forest, Logistic Regression and XGBoost and kept the best performers
4. **Tuning XGBoost**: more trees with a lower learning rate, row/column subsampling, and L1/L2 regularization to reduce overfitting
5. **Submission**: class probabilities generated for 10,000 test patients in Kaggle submission format

## Results (20% hold-out validation)

| Model | Log Loss ↓ |
|---|---|
| XGBoost (default) | 0.393 |
| **XGBoost (tuned)** | **0.369** |

## Tech Stack

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Seaborn · Google Colab

## How to run

Open `cirrhosis_outcome_classification.ipynb` in Google Colab or Jupyter, upload the dataset archive (`train.csv`, `test.csv`) and run all cells.
