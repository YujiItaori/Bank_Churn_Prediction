# Bank Churn Prediction – End‑to‑End ML Project

End‑to‑end machine‑learning pipeline to predict customer churn for a retail bank, including EDA, preprocessing, model training with Optuna‑tuned LightGBM, explainability with SHAP, experiment tracking via MLflow, and an interactive Streamlit app for live predictions.  

***

## Project Overview

This project builds a full churn‑prediction workflow on a structured banking dataset with features such as credit score, geography, age, tenure, balance, products held, credit card ownership, active membership, and estimated salary, and a binary target `churn`.  

The repository includes:

- Reproducible notebooks for data preview, EDA, preprocessing, model training, and evaluation.  
- An optimized LightGBM model encapsulated in a sklearn `Pipeline` and saved as a deployable artifact.  
- Threshold tuning for F1‑score and an evaluation notebook with ROC/PR curves and SHAP explanations.  
- A Streamlit front‑end (`streamlit_app/app.py`) that loads the trained pipeline and threshold for interactive predictions.  

***

## Repository Structure

```text
.
├─ churn_env/               # Optional local env folder (not tracked typically)
├─ data/
│  ├─ bank_churn.csv        # Main dataset
│  ├─ _sample_preview.csv   # 200‑row preview for quick inspection
│  └─ archive.zip           # Original Kaggle archive (optional)
├─ mlruns/                  # Local MLflow experiment tracking directory
├─ models/
│  ├─ churnpipeline_lgbm_optuna.pkl  # Final tuned pipeline
│  ├─ threshold.json                 # F1‑tuned probability threshold
│  └─ ... (optional extra artifacts, manifests)
├─ notebooks/
│  ├─ 01_data_preview.ipynb
│  ├─ 02_eda.ipynb
│  ├─ 03_preprocessing.ipynb
│  ├─ 04_model_training.ipynb
│  └─ 05_evaluation.ipynb
├─ outputs/
│  ├─ test_metrics.json      # Final metrics on the held‑out test set
│  └─ test_predictions.csv   # Per‑row probabilities and predictions
├─ streamlit_app/
│  └─ app.py                 # Streamlit UI for online inference + SHAP table/plot
├─ output.png                # Example screenshot / plot (optional)
├─ requirements.txt          # Python dependencies
└─ README.md                 # You are here
```

***

## Dataset

- **Source:** Typical bank customer churn dataset (similar to Kaggle’s “Churn Modelling”), stored as `data/bank_churn.csv`.  
- **Target variable:**  
  - `churn` (1 = customer left the bank, 0 = stayed).  
- **Key features:**
  - `customerid` – unique identifier (dropped before modeling).  
  - `creditscore` – numeric credit score.  
  - `country` – categorical (France, Germany, Spain).  
  - `gender` – categorical (Male, Female).  
  - `age`, `tenure`, `balance`, `productsnumber`, `estimatedsalary`.  
  - `creditcard`, `activemember` – binary flags.  

Target is imbalanced with roughly **20% churners**, so class imbalance handling and PR‑AUC/F1 are emphasized throughout the pipeline.  

***

## Environment & Installation

### Python version

The project was developed with **Python 3.11** (any recent 3.9+ should work if dependencies resolve).

### Install dependencies

```bash
# Recommended: create a virtual environment first
python -m venv churn_env
source churn_env/bin/activate        # Linux / macOS
# or
churn_env\Scripts\activate          # Windows

# Install requirements
pip install -r requirements.txt
```

`requirements.txt` includes:

- Core data/ML: `pandas`, `numpy`, `scipy`, `scikit-learn`, `imbalanced-learn`, `category-encoders`, `pyarrow`, `openpyxl`.  
- Visualization & stats: `matplotlib`, `seaborn`, `plotly`, `statsmodels`, `scikit-plot`.  
- Gradient boosting & tuning: `xgboost`, `lightgbm`, `catboost`, `optuna`.  
- Experiment tracking & explainability: `mlflow`, `shap`, `lime`, `joblib`.  
- Apps & APIs: `fastapi`, `uvicorn[standard]`, `streamlit`, `gradio`.  
- Dev tools: `black`, `isort`, `flake8`, `jupyterlab`, `notebook`, `ipykernel`, `hydra-core`, `python-dotenv`.  

***

## Reproducing the Workflow

All steps can be run from the `notebooks/` directory; paths are resolved relative to the project root so they are portable.

### 1. Data Preview – `01_data_preview.ipynb`

- Resolves `PROJECT_ROOT` and `data/` paths, lists CSV files, and validates `bank_churn.csv`.  
- Loads a **1,000‑row sample** to preview columns, dtypes, summary statistics, and missing values.  
- Confirms `churn` as the target (0.796 non‑churn, 0.204 churn in the sample) and writes `_sample_preview.csv` (first 200 rows) for documentation and quick demos.  

### 2. Exploratory Data Analysis – `02_eda.ipynb`

Key analyses:

- **Target detection & cleaning**  
  - Automatically detects `churn` / `exited` style target names and coerces textual labels into binary 0/1 if needed.  
- **Churn distribution**  
  - Count and percentage plots to highlight target imbalance (~20% churn).  
- **Numeric features**  
  - Histograms, boxplots, descriptive stats, correlation heatmap with `churn`.  
  - Checks for outliers (IQR for `creditscore`), skewness (`balance` has many zeros), and near‑uniform features (`estimatedsalary`).  
- **Categorical features**  
  - Value counts and bar plots for `country`, `gender`, `creditcard` / `hascrcard`, `activemember` / `isactivemember`, `productsnumber` / `numofproducts`.  
  - Churn rate per category (e.g., higher churn in specific countries, inactive members more likely to churn).  
- **EDA summary**  
  - Notes class imbalance, many zero balances, correlations, and guides preprocessing (dropping IDs, encoding categoricals, scaling numerics, class‑imbalance strategy).  

### 3. Preprocessing – `03_preprocessing.ipynb`

Designs the preprocessing strategy to be reused in training and deployment:

- Selects **feature matrix `X`** and **target `y`**, dropping ID‑like columns (`customerid`, `surname`, `rownumber`, etc.).  
- Defines:
  - **Categorical columns**: `country` / `geography`, `gender`, `productsnumber` / `numofproducts`, `creditcard` / `hascrcard`, `activemember` / `isactivemember`.  
  - **Numeric columns**: `creditscore`, `age`, `balance`, `tenure`, `estimatedsalary`.  
- Builds a `ColumnTransformer`:
  - `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for categoricals.  
  - `StandardScaler()` for numerics.  
  - Drops any remaining unused columns, keeps clean feature names (`verbose_feature_names_out=False`).  
- Validates the transformer by fitting on the full dataset and inspecting transformed shapes and feature names.  

This exact `preprocess` object is reused in `04_model_training.ipynb`, `05_evaluation.ipynb`, and `streamlit_app/app.py`.

### 4. Model Training & Hyperparameter Tuning – `04_model_training.ipynb`

This notebook contains both baseline model comparison and Optuna tuning.

#### 4.1 Baseline comparison

- Split data into train/test (`80/20`, stratified by `churn`).  
- Track class imbalance (`~20%` positives).  
- Define models:
  - `LogisticRegression(class_weight="balanced")`.  
  - `RandomForestClassifier(class_weight="balanced_subsample")`.  
  - `XGBClassifier` (scale_pos_weight to handle imbalance).  
  - `LGBMClassifier`.  
- Wrap each model with the shared `preprocess` pipeline.  
- 5‑fold `StratifiedKFold` cross‑validation with metrics:
  - Accuracy, Precision, Recall, F1, ROC‑AUC, PR‑AUC (average precision).  
- Build a comparison table and identify best model by **PR‑AUC** (better for imbalanced problems).

#### 4.2 Final model on test set

- Train the best cross‑val model on full training data.  
- Evaluate on hold‑out test set:
  - Accuracy, Precision, Recall, F1, ROC‑AUC, PR‑AUC.  
  - Confusion matrix.  
- Persist the initial pipeline to `models/churnpipeline_<model>.pkl`.

#### 4.3 Optuna hyperparameter tuning

Two Optuna objectives:

- **Logistic Regression objective**  
  - Search space: `C`, `penalty`, `solver`, `max_iter`.  
  - Uses 5‑fold stratified CV and PR‑AUC as the main optimization metric.  

- **LightGBM objective**  
  - Handles class imbalance via `scale_pos_weight` (negative/positive ratio).  
  - Search space: `n_estimators`, `learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_lambda`.  
  - Again maximizes PR‑AUC with 5‑fold CV.  

The notebook prints the best hyperparameters and CV metrics for both models, then:

- Builds tuned pipelines (`pipelr`, `pipelgbm`).  
- Evaluates both on the test set.  
- Selects **LightGBM‑Optuna** as the final model (higher PR‑AUC).  

#### 4.4 Threshold tuning & saving artifacts

- Using test‑set probabilities from tuned LightGBM, computes the **precision‑recall curve** and scans thresholds to maximize **F1**.  
- Reports best threshold, F1, Precision, Recall at that threshold.  
- Saves:
  - Final LightGBM pipeline (with tuned hyperparameters) to  
    `models/churnpipeline_lgbm_optuna.pkl`.  
  - F1‑optimal threshold to `models/threshold.json`.  

These files are what the evaluation notebook and Streamlit app consume.

### 5. Evaluation, Explainability & MLflow – `05_evaluation.ipynb`

This notebook simulates “offline production evaluation” using only the saved artifacts.

Steps:

1. **Load artifacts**  
   - Load `data/bank_churn.csv`.  
   - Split into train/test with the same random state as training.  
   - Load pipeline from `models/churnpipeline_lgbm_optuna.pkl`.  
   - Load decision threshold from `models/threshold.json` (fallback to 0.5 if missing).  

2. **Compute metrics**  
   - Generate probabilities on `X_test`, threshold at `thr` for binary predictions.  
   - Metrics: Accuracy, Precision, Recall, F1, ROC‑AUC, PR‑AUC, confusion matrix, classification report.  
   - Plot ROC curve and Precision‑Recall curve with AUC values.  

3. **SHAP explainability**  
   - Extract the trained LightGBM model and the preprocessing transformer.  
   - Transform `X_test` to the model’s feature space, keep feature names.  
   - Use `shap.TreeExplainer` on the LightGBM estimator:  
     - Global beeswarm summary plot.  
     - Global bar plot of mean |SHAP| per feature.  
     - A few local force plots for randomly selected customers.  

4. **Save evaluation outputs**  
   - Write metrics to `outputs/test_metrics.json`.  
   - Save per‑row `y_true`, `proba`, `pred` to `outputs/test_predictions.csv`.  

5. **Model artifacts & manifest**  
   - Optionally resave:
     - `models/model.pkl` – full pipeline.  
     - `models/preprocess.pkl` – only preprocessing.  
     - `models/encoder.pkl` / `scaler.pkl` – components extracted from `ColumnTransformer`.  
     - `models/threshold.json` – decision threshold (if not already present).  
   - Create `models/manifest.json` containing:
     - Timestamp, Python/platform info.  
     - Package versions (`scikit-learn`, `pandas`, `numpy`, `lightgbm`, `optuna`).  
     - Basic pipeline metadata (types of model and preprocessors, feature count after transformation).  

6. **MLflow setup (optional)**  
   - Configures MLflow with:
     - Tracking URI: `file:<project_root>/mlruns` (works cross‑platform, including Windows).  
     - Optional local model registry URI.  
     - Experiment name: `bank_churn_experiment`.  

All subsequent runs (if you add tracking in training) will log metrics and artifacts under this experiment.

***

## Streamlit App – `streamlit_app/app.py`

The Streamlit UI provides an interactive way to run the trained model and view SHAP explanations for a single customer.

### How it works

- Resolves project root and loads:
  - `models/churnpipeline_lgbm_optuna.pkl`.  
  - `models/threshold.json` (default = 0.5 if missing).  
- Splits the pipeline into:
  - `preprocess` = preprocessing transformer.  
  - `model` = LightGBM classifier.  

### UI components

- Page config: title **“Bank Churn Predictor”**, centered layout.  
- Input form with two columns:
  - Numeric inputs: `creditscore`, `age`, `tenure`, `balance`, `estimatedsalary`.  
  - Categorical inputs:
    - `country` (France, Germany, Spain).  
    - `gender` (Male, Female).  
    - `productsnumber` (1–4).  
    - `creditcard` (Yes/No).  
    - `activemember` (Yes/No).  
- Helper `to_bool_01` converts Yes/No choices to 1/0 for boolean features.  
- When **Predict** is clicked:
  - Builds a one‑row `DataFrame` with column names aligned to training.  
  - Runs `pipeline.predict_proba` to get churn probability.  
  - Compares with threshold to output **High Risk** / **Low Risk**.  
  - Displays:
    - A `st.metric` with churn probability as percentage.  
    - A short text describing the decision and threshold.  

### SHAP‑based explanation (for the entered customer)

- Transforms the row with `preprocess`.  
- Uses `shap.TreeExplainer` on the LightGBM estimator.  
- Builds a pandas `Series` of absolute SHAP values per feature, sorts and takes top 10.  
- Displays:
  - A table of the top contributing features and their absolute SHAP values.  
  - A horizontal bar chart of top 10 contributions.  
- If SHAP fails (e.g., environment mismatch), the app shows a friendly info message instead of crashing.

### Run the app

From the project root:

```bash
streamlit run streamlit_app/app.py
```

Then open the local URL shown in the terminal (typically `http://localhost:8501`) and interact with the form.

***

## How to Run the Notebooks

Typical order:

1. `01_data_preview.ipynb` – confirm data and basic sanity checks.  
2. `02_eda.ipynb` – in‑depth EDA and insights.  
3. `03_preprocessing.ipynb` – build and validate preprocessing transformer.  
4. `04_model_training.ipynb` – cross‑validation, Optuna tuning, threshold optimization, save artifacts.  
5. `05_evaluation.ipynb` – final evaluation + SHAP + MLflow configuration.  

All notebooks assume the working directory is `notebooks/` and use relative paths to the project root.

***

## Model Performance (example, LightGBM‑Optuna on test set)

Exact numbers may change with different random seeds or dataset variants, but the tuned LightGBM model achieves:

- Accuracy ≈ **0.79–0.80**.  
- Precision ≈ **0.50** (at F1‑tuned threshold ~0.65).  
- Recall ≈ **0.73–0.74** on churn class.  
- F1 ≈ **0.60+**.  
- ROC‑AUC ≈ **0.86**.  
- PR‑AUC ≈ **0.70**.  

These metrics balance recall (catching churners) with reasonable precision, making the model suitable as a prioritization tool for retention campaigns.

***

## Extending the Project

Ideas for future enhancements:

- Add MLflow logging in the training notebook (parameters, metrics, SHAP plots) and register the best model in the MLflow model registry.  
- Deploy the same `models/churnpipeline_lgbm_optuna.pkl` behind a **FastAPI** service, complementing the Streamlit UI.  
- Perform calibration (e.g., Platt scaling or isotonic regression) if business use requires well‑calibrated probabilities.  
- Experiment with alternative imbalance strategies: class weights vs. `SMOTE` / `SMOTEENN`, threshold optimization on cost‑sensitive metrics, etc.  
- Add automated tests for data schema validation (e.g., `great_expectations` or custom checks).  

***

## Running Style & Code Quality

The repository is set up for iterative, experiment‑driven ML:

- Jupyter notebooks for exploration and step‑by‑step development.  
- `black`, `isort`, and `flake8` listed in `requirements.txt` for consistent formatting and linting.  
- Artifacts (models, metrics, predictions, manifests) are saved under `models/` and `outputs/` for easy inspection and deployment.  

***

## License

Specify your chosen license here (e.g., MIT, Apache‑2.0, or “All rights reserved”) and any dataset‑specific terms if required.