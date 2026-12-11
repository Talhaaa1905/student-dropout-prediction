# Early Warning: How Early Can We Predict Student Dropout?

Comparing kNN, Logistic Regression, SVM, Decision Tree and Random Forest to predict whether a student drops out or graduates, using (A) enrollment data only and (B) enrollment data plus first-semester data.

## Key finding

Data available at enrollment gives only a weak early warning (71–78% accuracy, baseline 61.7%). Adding six first-semester features lifts all five models to 82–90%, and the best models still miss about 18% of dropouts.

## Data

[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) (UCI Machine Learning Repository), students from 17 undergraduate degrees at the Polytechnic Institute of Portalegre, Portugal.
Realinho, V. et al. (2021), DOI: 10.24432/C5MC89, licensed under CC BY 4.0.

I removed the class "Enrolled" (outcome still unknown), which leaves 3,630 students labeled `Dropout` or `Graduate`. Baseline (always predict "Graduate"): 61.7% accuracy.

## Approach

- **Run A** (`01_run_a_enrollment.ipynb`): 15 numeric features known at enrollment (grades, age, scholarship, debtor status, economic indicators, ...).
- **Run B** (`02_run_b_first_semester.ipynb`): the same 15 plus 6 first-semester features (credited, enrolled, evaluated, approved units, grade, units without evaluation).
- Columns that are numeric codes for categories (e.g. `Course`, `Marital status`) and all second-semester columns are not used.
- Same 80/20 train/test split (`random_state=1`), standard scaling fitted on the training set only, default model settings (Decision Tree with `criterion='entropy'`).

## Results (test set, 726 students, 278 dropouts)

| Model | Accuracy A | Accuracy B | Missed dropouts A | Missed dropouts B | False alarms A | False alarms B |
|---|---|---|---|---|---|---|
| kNN | 74.9% | 82.2% | 112 | 93 | 70 | 36 |
| Logistic Regression | 74.7% | 89.5% | 130 | 51 | 54 | 25 |
| SVM (RBF) | 77.5% | 88.2% | 119 | 60 | 44 | 26 |
| Random Forest | 75.6% | 88.8% | 107 | 49 | 70 | 32 |
| Decision Tree | 71.2% | 84.0% | 109 | 56 | 100 | 60 |

A *missed dropout* is a dropout predicted as graduate; a *false alarm* is a graduate flagged as dropout.

- The first semester is the strongest signal in this dataset: every model gains 7–15 percentage points.
- In Run B, Logistic Regression, Random Forest and SVM are very close, so none of them is clearly best.
- Even the best Run B model misses about 18% of dropouts.

## Limitations

- All results come from a single train/test split, so they may not generalize. Cross-validation would be the next step.
- No hyperparameter tuning; models use (mostly) default settings.
- Observational data from one institution.

## Possible next steps

Cross-validation, hyperparameter tuning, recall for the dropout class as the main metric, feature importance from the Random Forest.

## How to run

```
pip install numpy pandas matplotlib scikit-learn
```

Place `data.csv` (semicolon-separated, from UCI) next to the notebooks and run them top to bottom.

Code and analysis by me; text was edited with AI assistance.
