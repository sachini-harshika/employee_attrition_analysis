# Employee Attrition Analysis

An end-to-end machine learning project for predicting employee attrition. The project explores employee demographics and workplace factors, compares multiple classification models, and creates probability predictions for a test dataset.

The primary analysis is contained in `employee_attrition_analysis.ipynb`. It includes exploratory data analysis, feature engineering, model training, cross-validation, explainability, and Kaggle-style submission generation.

## Dataset

The repository contains synthetic employee records for a binary attrition prediction task.

| File | Rows | Columns | Description |
|---|---:|---:|---|
| `train.csv` | 699,689 | 29 | Training observations with the `attrition` target |
| `test.csv` | 299,867 | 28 | Test observations used to generate predictions |
| `submission.csv` | 299,867 | 2 | Example prediction file containing `id` and `attrition` |

The target column uses `No` and `Yes` labels:

- `No`: 575,202 records (82.21%)
- `Yes`: 124,487 records (17.79%)

The training data has no missing values or duplicate IDs in the supplied CSV files. It contains 21 original numerical features and 7 categorical features:

**Categorical features:** `gender`, `marital_status`, `education_level`, `department`, `job_role`, `work_mode`, and `uses_ai_tools_at_work`.

**Numerical features:** `age`, `job_level`, `monthly_income`, `stock_option_level`, `salary_hike_pct`, `years_at_company`, `total_working_years`, `years_since_promotion`, `num_prior_companies`, `commute_minutes`, `overtime_hours_per_week`, `business_travel_days_per_year`, `training_hours`, `manager_support_score`, `burnout_score`, `engagement_score`, `work_life_balance_score`, `performance_rating`, `last_review_score`, and `perceived_ai_job_risk`.

## Project Workflow

1. Load and inspect the training and test datasets.
2. Run exploratory data analysis and visualize target, numerical, and categorical distributions.
3. Encode the target as `No = 0` and `Yes = 1`.
4. Convert categorical columns to a consistent category type.
5. Create three derived features:
   - `income_per_job_level`
   - `company_experience_ratio`
   - `promotion_delay_ratio`
6. Split the training data into stratified training and validation sets.
7. Train and compare Logistic Regression, Random Forest, LightGBM, CatBoost, and XGBoost.
8. Tune XGBoost with randomized search and stratified cross-validation.
9. Analyze feature importance and SHAP values.
10. Ensemble the strongest models and generate test probabilities.

## Model Results

Validation and cross-validation used ROC-AUC as the primary metric.

| Model or ensemble | ROC-AUC |
|---|---:|
| XGBoost baseline | 0.835951 |
| CatBoost | 0.835903 |
| LightGBM | 0.835561 |
| XGBoost + CatBoost + LightGBM weighted ensemble | 0.836301 |
| XGBoost + CatBoost 50/50 ensemble | 0.836293 |

The XGBoost randomized-search configuration achieved a mean 3-fold cross-validation ROC-AUC of `0.835099` with a standard deviation of `0.001025`.

The best tuned XGBoost parameters found in the notebook were:

- `n_estimators`: 1200
- `max_depth`: 6
- `learning_rate`: 0.01
- `min_child_weight`: 3
- `subsample`: 0.8
- `colsample_bytree`: 0.7
- `reg_lambda`: 10

The final XGBoost model is retrained on the complete training set before generating test predictions.

## Getting Started

### Prerequisites

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab

### Installation

From the repository directory, create and activate a virtual environment, then install the required packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy matplotlib seaborn scikit-learn lightgbm catboost xgboost shap jupyter
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

### Run the Notebook

The notebook is at `employee_attrition_analysis.ipynb`.

```bash
jupyter notebook employee_attrition_analysis.ipynb
```

Before running, update the notebook's dataset and output paths to local paths. The current notebook contains Windows-specific absolute paths for loading `train.csv` and `test.csv` and for saving `submission.csv`. For a repository-relative run, use:

```python
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
```

and save predictions with:

```python
submission.to_csv("submission.csv", index=False)
```

## Output

`submission.csv` contains one prediction row for each test ID:

```text
id,attrition
699689,0.30767646
699690,0.026105357
699691,0.159684
```

The `attrition` column is a probability between `0` and `1`, representing the model's estimated likelihood that an employee will leave.

## Repository Structure

```text
.
|-- employee_attrition_analysis.ipynb  # Analysis, training, evaluation, and submission
|-- train.csv                          # 699,689 labeled training records
|-- test.csv                           # 299,867 records for prediction
|-- submission.csv                     # Generated test predictions
`-- README.md
```

## Notes

- ROC-AUC is appropriate for ranking predicted attrition probabilities, but it does not directly optimize classification decisions.
- The repository does not include a serialized final model or a requirements file.
- Results may vary slightly with package versions and hardware. The notebook fixes random seeds where supported.
