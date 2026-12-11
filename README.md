# Machine Learning & Data Analytics Portfolio

**Python notebooks for exploratory data analysis, regression, classification, clustering, and model evaluation.**

A 22-notebook portfolio documenting end-to-end analytics workflows on tabular data. The work covers data-quality assessment, cleaning, feature engineering, exploratory analysis, model training, validation, and visualization. It demonstrates transferable data-analyst skills for operations-intensive industries, including shipping and terminal operations. **No shipping or terminal dataset is included in this repository.**

## Overview

- **Problem addressed:** converting raw, inconsistent tabular data into structured analysis and evidence-based model outputs.
- **Why it matters:** operational decisions depend on trustworthy data preparation, clear exploratory findings, and honest model evaluation. The same workflow is relevant to throughput, berth utilisation, workforce planning, customer segmentation, and cost forecasting.
- **What this repository accomplishes:** it implements data profiling, missing-value treatment, encoding, scaling, feature engineering, regression, classification, clustering, cross-validation, and visual reporting across restaurant, housing, retail, workforce, text, and built-in datasets.

| Quick fact | Detail |
|---|---|
| Analysis notebooks | 22 (excluding `.ipynb_checkpoints`) |
| Language | Python 3.x |
| Environment | Jupyter Notebook |
| Core libraries | pandas, NumPy, scikit-learn, Matplotlib, Seaborn, SciPy |
| Task types | EDA, preprocessing, regression, classification, clustering, cross-validation |
| Persisted outputs | `prediction.csv`, `X_train.csv`, `model_pickle`, `model_joblib` |
| Shipping/terminal data | Not included |
| Deployed application | Not implemented |

## Key Features

- **Exploratory data analysis** on restaurant, housing, retail, workforce, and text datasets, including distributions, grouped comparisons, crosstabs, and target relationships.
- **Data-quality diagnostics** for missing values, data types, descriptive statistics, and high-missingness features.
- **Preprocessing workflows** covering mean/median/mode imputation, missing-indicator flags, rare-category grouping, label encoding, dummy variables, one-hot encoding, log transforms, and temporal feature engineering.
- **Feature scaling** with `StandardScaler` and `MinMaxScaler`, including a visible comparison of KMeans before and after scaling.
- **Regression** with simple and multiple linear regression, one-hot-encoded categorical predictors, batch scoring, and model persistence.
- **Classification** with logistic regression (binary and multiclass), decision trees, K-nearest neighbours, Gaussian/Multinomial Naive Bayes, random forests, and support vector machines.
- **Clustering** with KMeans and an elbow/inertia analysis.
- **Model validation and comparison** using train/test splits, 3-fold stratified cross-validation, `cross_val_score`, confusion matrices, classification reports, and error-rate curves.
- **Output generation**: batch predictions saved to `prediction.csv`, a transformed feature table saved to `X_train.csv`, and regression models saved with both `pickle` and `joblib`.
- **Visual communication** through scatter plots, line plots, bar charts, count plots, pie charts, histograms, box plots, confusion-matrix heatmaps, and elbow curves.

## Technology Stack

| Category | Tools actually used |
|---|---|
| Programming language | Python 3.x |
| Notebook environment | Jupyter Notebook |
| Data manipulation | pandas, NumPy |
| Machine learning | scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Scientific computing | SciPy |
| Number-word conversion | `word2number` |
| Model persistence | `pickle`, `joblib` |
| Excel input | `pandas.read_excel` (an Excel engine such as `openpyxl` is required) |
| Version control | Git / GitHub |
| Databases, APIs, web frameworks, dashboards | None used |

## Project Architecture / Workflow

The repository is notebook-based rather than a packaged application. The workflow below is derived from the code in the notebooks.

```mermaid
flowchart TD
    A["Raw data: CSV, XLSX, scikit-learn datasets"] --> B["Load with pandas"]
    B --> C["Profile: shape, dtypes, missing values, descriptive statistics"]
    C --> D["Clean and prepare data"]
    D --> D1["Missing-value imputation / flags"]
    D --> D2["Label, dummy, and one-hot encoding"]
    D --> D3["StandardScaler / MinMaxScaler"]
    D --> D4["Temporal age, log, rare-category transforms"]
    D1 --> E["Exploratory analysis and visualization"]
    D2 --> E
    D3 --> E
    D4 --> E
    E --> F["Separate features and target"]
    F --> G["Holdout split or K-fold / StratifiedKFold"]
    G --> H{"Task type"}
    H -->|Regression| I["Linear Regression"]
    H -->|Classification| J["Logistic Regression, Decision Tree, KNN, Naive Bayes, Random Forest, SVM"]
    H -->|Clustering| K["KMeans"]
    I --> L["Evaluate: R2, accuracy, confusion matrix, classification report, CV scores, inertia"]
    J --> L
    K --> L
    L --> M["Outputs: charts, prediction.csv, X_train.csv, model_pickle, model_joblib"]
```

## Data Analysis / Methodology

### Data sources

| Dataset | Task | Rows | Columns | Files |
|---|---|---:|---:|---|
| Zomato restaurants | EDA / market analysis | 9,551 | 21 | `EDA/zomato.csv`, `EDA/Country-Code.xlsx` |
| Ames housing | EDA / feature engineering | 1,460 train; 1,459 test | 81; 80 | `EDA/Advance_house_price_prediction/` |
| Black Friday retail | EDA / preprocessing | 550,068 train; 233,599 test | 12; 11 | `EDA/black_friday/` |
| Titanic passengers | Classification | 891 | 12 | `decisiontree/survival/passengers.csv`, `Naive Bayes/titanic.csv` |
| SMS spam | Text classification | 5,572 | 2 | `Naive Bayes/spam_ham_datasets.csv` |
| HR attrition | Classification / EDA | 14,999 | 10 | `logistic_regression/exercise/HR_comma_sep.csv` |
| Insurance purchase | Binary classification | 27 | 2 | `logistic_regression/insurancedata.csv` |
| Home prices (one-hot) | Regression | 13 | 3 | `one_hot_encoding/homeprices.csv` |
| Car prices | Regression | 13 | 4 | `one_hot_encoding/exercise/cars.csv` |
| Salary level | Classification | 16 | 4 | `decisiontree/salaries.csv` |
| Income segmentation | Clustering | 22 | 3 | `Kmeans/income.csv` |
| Home prices (multi-variable) | Regression | 6 | 4 | `linear_regression_multivar/homeprice.csv` |
| Job-salary exercise | Regression | 8 | 4 | `linear_regression_multivar/homeprice2.csv` |
| Classified data | KNN classification | 1,000 | 11 | `KNN/Classified Data` |
| Digits | Classification / model comparison | 1,797 | 64 | scikit-learn built-in |
| Iris | Classification / SVM | 150 | 4 | scikit-learn built-in |

The Black Friday train and test files are appended in the notebook to form a combined 783,667-row frame for preprocessing.

### Data preprocessing and cleaning

- Categorical missing values filled with `"Missing"` and numeric missing values imputed with the median, plus missing-indicator flags, in the Ames housing notebook.
- Mean/median imputation in Titanic and multi-variable home-price exercises; mode imputation in the Black Friday notebook.
- Temporal variables converted to age at sale using `YrSold - YearBuilt`, `YrSold - YearRemodAdd`, and `YrSold - GarageYrBlt`.
- Rare categories grouped into `"Rare_var"` when their frequency is at or below 1% in the Ames housing feature-engineering notebook.
- Log transforms applied to selected continuous variables and to `SalePrice`.
- Label encoding, manual dummy variables, and scikit-learn `OneHotEncoder`/`ColumnTransformer` used in different notebooks.
- Feature scaling with `StandardScaler` for KNN and Black Friday, and `MinMaxScaler` for KMeans and Ames housing.
- Train/test splits used across regression and classification notebooks; 3-fold `StratifiedKFold` and `cross_val_score` used on the digits dataset.
- The notebooks do not consistently apply a leakage-safe pipeline, duplicate handling, or formal outlier removal.

### Exploratory analysis

- **Zomato:** country distribution, rating counts and colours, zero-rating restaurants, online-delivery availability, currency-by-country mapping, and cuisine frequency.
- **Ames housing:** missingness rates, year features, discrete and continuous feature behaviour, and median `SalePrice` by category.
- **Black Friday:** purchase behaviour by age, occupation, product category, and gender.
- **HR attrition:** grouped means and cross-tabulations of attrition by salary band and department.
- **Text data:** class distribution for ham/spam and example message inspection.

### Statistical methods

- Descriptive statistics: mean, median, mode, standard deviation, variance, and percentiles.
- Grouped means and crosstab counts for categorical comparisons.
- Missingness rates and data-type profiling.
- Model evaluation with accuracy, R², confusion matrices, precision/recall/F1, inertia/SSE, and cross-validation scores.
- No hypothesis tests, confidence intervals, p-values, effect sizes, correlation matrix, or regression error metrics such as MAE/RMSE are implemented.

### Visualization techniques

- Scatter plots and fitted regression lines.
- Bar charts and count plots for categorical comparisons.
- Pie chart for country share.
- Histograms and box plots for distributions and spread.
- Confusion-matrix heatmaps.
- Elbow curve for KMeans cluster selection.
- All visualizations use Matplotlib and/or Seaborn.

### Models and validation

| Model family | Library | Example notebooks | Task |
|---|---|---|---|
| Linear Regression | `sklearn.linear_model` | `linear_regression.ipynb`, `linear_regression_multivar/`, `one_hot_encoding/` | Price and salary prediction |
| Logistic Regression | `sklearn.linear_model` | `logistic_regression/`, `logistic_regression_with_multiclass/` | Binary and multiclass classification |
| Decision Tree | `sklearn.tree` | `decisiontree/`, `decisiontree/survival/` | Classification |
| K-Nearest Neighbours | `sklearn.neighbors` | `KNN/` | Classification |
| Naive Bayes | `sklearn.naive_bayes` | `Naive Bayes/Spam Emails.ipynb`, `Naive Bayes/Titanic_survival.ipynb` | Text and tabular classification |
| Random Forest | `sklearn.ensemble` | `random_forest/` | Classification |
| Support Vector Machine | `sklearn.svm` | `SVM/` | Classification |
| KMeans | `sklearn.cluster` | `Kmeans/` | Clustering |
| Model selection | `sklearn.model_selection` | `kfold/` | KFold, StratifiedKFold, `cross_val_score` |
| Preprocessing | `sklearn.preprocessing`, `sklearn.compose` | `one_hot_encoding/`, Ames housing, KNN, KMeans | Encoding and scaling |

Hyperparameters are selected manually in the notebooks; no `GridSearchCV` or `RandomizedSearchCV` search is implemented.

## Key Results and Insights

### Verified analytical findings

- **Zomato:** the dataset contains 9,551 restaurants and 21 columns. India contributes 8,652 restaurants, the United States 434, and the United Kingdom 80. A total of 2,148 restaurants have a 0.0 aggregate rating, including 2,139 in India. Online delivery is recorded as "Yes" for 2,451 restaurants, of which 2,423 are in India and 28 in the UAE. The most frequent cuisine label is North Indian in India with 936 restaurants; North Indian + Chinese appears 511 times. The top-3 country pie chart displays 94.39%, 4.73%, and 0.87%, calculated relative to the top-3 plotted countries.
- **Ames housing:** the training file has 1,460 rows and 81 columns, with 38 numerical and 43 categorical features. Missingness is severe for `PoolQC` (99.52%), `Alley` (93.77%), `Fence` (80.75%), and `FireplaceQu` (47.26%). The feature-engineering notebook produces a transformed 1,460 × 84 table (`Id`, `SalePrice`, and 82 model features). No predictive house-price model is trained in these notebooks.
- **Black Friday:** the combined train and test frame has 783,667 rows. `Product_Category_2` is non-null for 537,685 rows and `Product_Category_3` for 237,858; `Purchase` exists only for the 550,068 training rows. The notebook performs preprocessing and exploratory charts but does not train a Black Friday predictive model.
- **HR attrition:** 3,571 employees left and 11,428 stayed. Mean satisfaction is 0.440 for leavers versus 0.667 for stayers; mean monthly hours are 207.42 for leavers versus 199.06 for stayers. The logistic-regression model scores 0.7808 on its holdout set.
- **Linear regression:** the simple area-price model is `price = 135.8553 × area + 153,223.6842`; a 3,300 sq ft input predicts 601,546.05. The per-capita model predicts 41,288.69 for 2020, which is an extrapolation beyond the 2016 endpoint of the data. The multi-variable home-price model predicts 579,201.20 for `[area=3000, bedrooms=3, age=15]`.
- **KMeans:** the 22-row income dataset is grouped into three clusters. The notebook compares unscaled and MinMax-scaled clustering and plots the elbow curve for `k = 1..9`. No ground-truth cluster labels or business interpretation are available.
- **KNN:** with `k=13`, the holdout accuracy is 0.94 on 300 test rows; the confusion matrix is `[[153, 9], [9, 129]]`.
- **Spam classification:** the SMS dataset contains 4,825 ham and 747 spam messages. The `CountVectorizer` + `MultinomialNB` model scores 0.9871 on its holdout set, and the same score is obtained with a scikit-learn `Pipeline`.
- **Titanic:** the decision-tree model scores 0.7430 on a 20% holdout; the Gaussian Naive Bayes model scores 0.7724 on a 30% holdout, with 5-fold cross-validation scores between 0.744 and 0.848.

### Verified model results

| Model and dataset | Result | Evaluation basis |
|---|---:|---|
| Linear Regression — home prices (one-hot) | R² = 0.9574 | In-sample, 13 rows |
| Linear Regression — car prices | R² = 0.9417 | In-sample, 13 rows |
| Logistic Regression — insurance purchase | Accuracy = 1.0000 | Holdout, 6 test rows |
| Logistic Regression — HR attrition | Accuracy = 0.7808 | Holdout, 10,500 test rows |
| Logistic Regression — iris (multiclass) | Accuracy = 0.9467 | Holdout, 75 test rows |
| Logistic Regression — digits (multiclass) | Accuracy = 0.9722 | Holdout, 540 test rows |
| KNN (k=13) — classified data | Accuracy = 0.9400 | Holdout, 300 test rows |
| Decision Tree — Titanic | Accuracy = 0.7430 | 20% holdout |
| Decision Tree — salary level | Accuracy = 1.0000 | In-sample, 16 rows |
| Gaussian Naive Bayes — Titanic | Accuracy = 0.7724 | 30% holdout |
| Multinomial Naive Bayes — SMS spam | Accuracy = 0.9871 | Holdout |
| Random Forest — digits | Accuracy = 0.9778 | 20% holdout |
| SVM — iris | Accuracy = 0.9667 baseline; 1.0000 with `C=10`, `gamma=1`, or `poly` kernel | Single 20% holdout, not cross-validated |
| KMeans — income | 3 clusters | No ground-truth metric; elbow curve produced |
| Digits — 3-fold stratified CV | Logistic: 0.895 / 0.953 / 0.910; Random Forest: 0.940 / 0.952 / 0.933; SVM: 0.381 / 0.411 / 0.513 | 3-fold `StratifiedKFold` |

### Interpretation notes

- Several results are **in-sample** or based on **single small holdout splits** and should not be read as production performance.
- The insurance holdout contains only six observations; a score of 1.0 is not a reliable generalisation estimate.
- The HR target is imbalanced (3,571 leavers versus 11,428 stayers), so accuracy alone is insufficient for decision-making.
- The SVM’s perfect result is from one holdout split and manual parameter changes, not a cross-validated search.
- No shipping or terminal operational results are claimed.

### Relevance to shipping and terminal operations

The following table maps demonstrated methods to potential use cases. These are **transferable applications, not implemented results** in this repository.

| Demonstrated capability | Where it appears | Potential application (not implemented) |
|---|---|---|
| EDA on large transactional data | Zomato (9,551 rows); Black Friday (783,667 rows) | Terminal throughput, gate transactions, container dwell-time analysis |
| Data-quality and missing-value handling | Ames housing; Black Friday | Incomplete vessel, container, or EDI records |
| Regression | House/car prices; per-capita income | Cost, volume, or turnaround-time forecasting |
| Classification | HR attrition; Titanic; spam | Delay/incident risk, equipment failure, customer churn |
| Clustering | Income segmentation | Customer, route, vessel, or berth segmentation |
| Cross-validation and model comparison | Digits | Pre-deployment reliability checks for operational models |
| Visualization | Charts across notebooks | Operations dashboards and stakeholder reporting |

## Project Structure

```text
ML/
├── EDA/
│   ├── Untitled.ipynb                         # Zomato restaurant EDA
│   ├── zomato.csv
│   ├── Country-Code.xlsx
│   ├── Advance_house_price_prediction/
│   │   ├── EDA.ipynb
│   │   ├── Feature Engineerig.ipynb
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── X_train.csv
│   └── black_friday/
│       ├── train.csv
│       ├── test.csv
│       └── Untitled.ipynb
├── decisiontree/
│   ├── Untitled.ipynb
│   ├── salaries.csv
│   └── survival/
│       ├── Untitled1.ipynb
│       └── passengers.csv
├── kfold/Untitled.ipynb
├── Kmeans/
│   ├── Untitled.ipynb
│   └── income.csv
├── KNN/
│   ├── Untitled.ipynb
│   └── Classified Data
├── linear_regression.ipynb
├── linear_regression_multivar/
│   ├── Untitled.ipynb
│   ├── homeprice.csv
│   └── homeprice2.csv
├── logistic_regression/
│   ├── Untitled.ipynb
│   ├── insurancedata.csv
│   └── exercise/
│       ├── Untitled.ipynb
│       └── HR_comma_sep.csv
├── logistic_regression_with_multiclass/
│   ├── Untitled.ipynb
│   └── exercise.ipynb
├── Naive Bayes/
│   ├── Spam Emails.ipynb
│   ├── Titanic_survival.ipynb
│   ├── spam_ham_datasets.csv
│   └── titanic.csv
├── one_hot_encoding/
│   ├── ohe.ipynb
│   ├── homeprices.csv
│   └── exercise/
│       ├── cars_price_prediction.ipynb
│       └── cars.csv
├── random_forest/Untitled.ipynb
├── SVM/Untitled.ipynb
├── assets/readme/                             # README gallery images from notebook outputs
├── Untitled.ipynb                             # NumPy/SciPy fundamentals
├── price.csv
├── info.csv
├── prediction.csv
├── per_capita.csv
├── model_pickle
├── model_joblib
├── homeprice.xlsx
└── info.xlsx
```

## Installation and Setup

There is no `requirements.txt`, `environment.yml`, or `setup.py` in the repository. The commands below create an environment from the libraries imported by the notebooks.

```bash
git clone https://github.com/kmashfaque/ML.git
cd ML

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install jupyter pandas numpy matplotlib seaborn scikit-learn scipy word2number openpyxl
```

Notes:

- Library versions are not pinned. The notebooks reference an Anaconda/Jupyter environment in some saved warnings, but Anaconda itself is not required.
- `openpyxl` is included because several notebooks read `.xlsx` files.
- No database, API key, or external service is required.

## How to Run

The entry points are the Jupyter notebooks; there is no CLI, web application, or API.

```bash
jupyter notebook
```

Then open the notebook for the analysis you want and run all cells. Data paths are relative to each notebook’s directory.

Example launches from the repository root:

```bash
jupyter notebook EDA/Untitled.ipynb
jupyter notebook "KNN/Untitled.ipynb"
jupyter notebook "Naive Bayes/Spam Emails.ipynb"
jupyter notebook EDA/Advance_house_price_prediction/EDA.ipynb
```

The Black Friday notebook uses `DataFrame.append`, which is deprecated or removed in newer pandas versions; replace it with `pandas.concat` if the notebook does not run.

To reload the persisted simple-regression model:

```python
import pickle

with open("model_pickle", "rb") as f:
    model = pickle.load(f)

model.predict([[2020]])
```

## Screenshots / Visualizations

All images below are extracted from saved notebook outputs in this repository. They are not synthetic or recreated results.

<table>
  <tr>
    <td align="center"><img src="assets/readme/zomato_country_share.png" width="420"><br><sub>Zomato: share of the top-3 countries</sub></td>
    <td align="center"><img src="assets/readme/zomato_rating_count.png" width="420"><br><sub>Zomato: rating distribution</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/readme/house_sale_price_by_year.png" width="420"><br><sub>Ames housing: median SalePrice by year sold</sub></td>
    <td align="center"><img src="assets/readme/hr_attrition_by_salary.png" width="420"><br><sub>HR: attrition counts by salary band</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/readme/knn_error_rate_vs_k.png" width="420"><br><sub>KNN: error rate versus K</sub></td>
    <td align="center"><img src="assets/readme/kmeans_elbow.png" width="420"><br><sub>KMeans: elbow curve</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/readme/linear_regression_fit.png" width="420"><br><sub>Linear regression: fitted line over batch-scored areas</sub></td>
    <td align="center"><img src="assets/readme/black_friday_purchase_by_age.png" width="420"><br><sub>Black Friday: purchase by age and gender</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/readme/svm_iris_petal_scatter.png" width="420"><br><sub>SVM example: setosa versus versicolor petal measurements</sub></td>
    <td align="center"><img src="assets/readme/random_forest_confusion.png" width="420"><br><sub>Random forest: digits confusion matrix</sub></td>
  </tr>
</table>

Additional extracted charts:

- [Zomato rating-colour counts](assets/readme/zomato_rating_color_count.png)
- [Zomato zero-rating restaurants by country](assets/readme/zomato_zero_rating_by_country.png)
- [Ames housing missing-indicator comparison](assets/readme/house_missing_indicator_saleprice.png)
- [Ames housing continuous-feature histogram](assets/readme/house_continuous_feature_histogram.png)
- [HR attrition by department](assets/readme/hr_attrition_by_department.png)
- [KMeans before scaling](assets/readme/kmeans_unscaled_clusters.png)
- [KMeans after scaling](assets/readme/kmeans_scaled_clusters.png)
- [Insurance age scatter](assets/readme/insurance_age_scatter.png)
- [Iris multiclass confusion matrix](assets/readme/iris_confusion_matrix.png)
- [Digits multiclass confusion matrix](assets/readme/digits_multiclass_confusion.png)
- [Black Friday purchase by occupation](assets/readme/black_friday_purchase_by_occupation.png)
- [SVM iris sepal scatter](assets/readme/svm_iris_sepal_scatter.png)
- [Simple regression area scatter](assets/readme/linear_regression_area_scatter.png)

## Limitations and Future Improvements

| Current limitation (verified) | Proposed improvement (not implemented) |
|---|---|
| No shipping or terminal dataset is present; domain-specific claims are not supported. | Add a shipping/terminal case study using real operational data if available. |
| Notebook-based analysis only; no packaged application, API, or dashboard. | Build a reusable analytics package and/or a dashboard for stakeholders. |
| No `requirements.txt`, environment lock, or pinned library versions. | Add a pinned `requirements.txt` or `pyproject.toml` and document the environment. |
| Many models use small datasets and single train/test splits; scores are unstable. | Apply repeated cross-validation and report variability or confidence intervals. |
| Some scores are in-sample (`Decision Tree — salary`, one-hot regression R²). | Report holdout or cross-validated metrics only for generalisation claims. |
| HR accuracy is reported on an imbalanced target; insurance accuracy uses six test rows. | Add precision, recall, F1, ROC-AUC, and class-balanced evaluation. |
| Black Friday preprocessing only; no predictive model. The `Product_Category_3` line reuses `Product_Category_2` after imputation. | Fix the imputation logic and train/evaluate a purchase model. |
| Ames housing has EDA and feature engineering but no predictive model; `X_train.csv` contains the full transformed dataset despite the name. | Create a leakage-safe train/test pipeline and train a house-price model. |
| The K-fold SVM comparison uses unscaled digit pixels and performs poorly. | Add scaling to the SVM pipeline and compare tuned models fairly. |
| No hypothesis tests, correlation analysis, MAE/RMSE, or statistical significance reporting. | Add inferential statistics, effect sizes, correlation analysis, and regression error metrics. |
| No automated tests or CI; repeated code and many generic `Untitled.ipynb` filenames. | Refactor shared preprocessing, add tests, and rename notebooks descriptively. |
| Some files are unused by the notebooks: checkpoint folders, JSON files, ZIP archive, and duplicate XLSX versions. | Remove unused artefacts and keep a clean, documented repository. |

## Author

**K. M. Ashfaque Rahaman**  
GitHub: [https://github.com/kmashfaque](https://github.com/kmashfaque)  
Repository: [https://github.com/kmashfaque/ML](https://github.com/kmashfaque/ML)

---

**Verification note:** Dataset sizes, missing-value counts, model scores, and predictions in this README were taken from notebook outputs and repository files. Metrics that are in-sample or based on a single small holdout are labelled accordingly. No shipping or terminal operational results are claimed.
