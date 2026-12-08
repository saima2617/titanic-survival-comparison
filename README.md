# Titanic Survival: Logistic Regression vs Random Forest

Compares two baseline classifiers for predicting Titanic passenger survival on the same unseen test rows.

## Dataset
seaborn `titanic` dataset (`sns.load_dataset('titanic')`, fallback: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv).
Features: pclass, sex, age, sibsp, parch, fare. Target: survived (1 = survived).

## Method
- Stratified 80/20 split, random_state=42 (712 train / 179 test), done before preprocessing.
- Preprocessing fitted on training rows only (inside a Pipeline): median imputation, standardisation, one-hot encoding of sex.
- Models on the same training rows: LogisticRegression(max_iter=1000) and RandomForestClassifier(n_estimators=100, random_state=42).

## Dependencies
Python 3.10+, numpy, pandas, matplotlib, seaborn, scikit-learn

## How to run
Open `titanic_survival_comparison (1).ipynb` in Google Colab (File > Upload notebook) or Jupyter and choose Runtime > Run all. Internet is needed to download the dataset.

## Results (test set, 179 rows, positive class = 1)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.8045 | 0.7656 | 0.7101 | 0.7368 |
| Random Forest | 0.8268 | 0.7879 | 0.7536 | 0.7704 |

Random Forest confusion matrix [[TN FP],[FN TP]] = [[96, 14], [17, 52]], sum = 179.

## Findings
Random Forest is preferred because it has the higher test F1 (0.770 vs 0.737); it is also higher on accuracy, precision and recall in this run.

## Limitation
Single 80/20 split with 179 test rows, so a gap of about 0.03 F1 may be noise; cross-validation would be needed to confirm. Age is imputed with one median. No tuning was done (out of scope).

## Verification status
- Features, train/test sizes, both metric rows shown: yes, in notebook output.
- All metrics between 0 and 1: asserted in code, passed.
- Confusion matrix sum equals test size (179): asserted in code, passed.
- Preprocessing fitted only on training data: by design (Pipeline fitted on the training rows).
- Notebook reruns without manual edits: not tested yet.
- Opens in private browser window: not tested yet.
