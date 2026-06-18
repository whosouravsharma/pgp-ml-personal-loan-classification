# Personal Loan Prediction — AllLife Bank

> **PostGraduate Program in Machine Learning & Data Science — Supervised Learning (Classification) project.**
> Predict which liability (deposit) customers are most likely to accept a personal loan, so the marketing team can target campaigns efficiently.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-DecisionTree-orange)
![pandas](https://img.shields.io/badge/pandas-EDA-150458)
![Task](https://img.shields.io/badge/Task-Binary%20Classification-green)

---

## Table of Contents

1. [Problem Definition & Objectives](#1-problem-definition--objectives)
2. [Data Background & Dictionary](#2-data-background--dictionary)
3. [Repository Structure](#3-repository-structure)
4. [Methodology / Workflow](#4-methodology--workflow)
5. [Univariate Analysis](#5-univariate-analysis)
6. [Bivariate Analysis](#6-bivariate-analysis)
7. [Data Preprocessing & Feature Engineering](#7-data-preprocessing--feature-engineering)
8. [Model Building — Decision Tree](#8-model-building--decision-tree)
9. [Model Performance, Pruning & Comparison](#9-model-performance-pruning--comparison)
10. [Feature Importance](#10-feature-importance)
11. [Actionable Insights & Recommendations](#11-actionable-insights--recommendations)
12. [Conclusion & Business Impact](#12-conclusion--business-impact)
13. [How to Run](#13-how-to-run)
14. [Tech Stack](#14-tech-stack)

---

## 1. Problem Definition & Objectives

AllLife Bank is a US bank with a growing customer base. The majority of these customers are **liability customers (depositors)** with varying deposit sizes. The number of customers who are also **borrowers (asset customers)** is quite small, and the bank wants to expand this base rapidly to grow loan business and earn more through interest. Management is specifically interested in converting liability customers into **personal-loan customers** while retaining them as depositors.

A campaign run last year achieved a healthy conversion rate of **over 9%**, which encouraged the retail marketing department to design better-targeted campaigns to raise the success ratio.

**Objective:** As a data scientist at AllLife Bank, build a model that helps the marketing department:

- **Predict** whether a liability customer will buy a personal loan.
- **Understand** which customer attributes most strongly drive purchases.
- **Identify** the customer segments to target more aggressively.

This is a **binary classification** problem (`Personal_Loan` ∈ {0, 1}) on an imbalanced dataset.

---

## 2. Data Background & Dictionary

The dataset (`data/Loan_Modelling.csv`) contains **5,000 customer records** across **14 columns**. The target variable is heavily imbalanced, reflecting the real-world ~9.6% conversion rate:

| `Personal_Loan` | Count | Share |
|:---:|:---:|:---:|
| 0 — did **not** accept | 4,520 | 90.4% |
| 1 — **accepted** the loan | 480 | 9.6% |

### Data Dictionary

| Column | Description |
|---|---|
| `ID` | Customer ID |
| `Age` | Customer's age in completed years |
| `Experience` | # years of professional experience |
| `Income` | Annual income of the customer (in \$ thousands) |
| `ZIPCode` | Home address ZIP code |
| `Family` | Family size of the customer |
| `CCAvg` | Average monthly spending on credit cards (in \$ thousands) |
| `Education` | Education level — 1: Undergrad, 2: Graduate, 3: Advanced/Professional |
| `Mortgage` | Value of house mortgage, if any (in \$ thousands) |
| `Personal_Loan` | **Target** — did the customer accept the personal loan in the last campaign? |
| `Securities_Account` | Does the customer have a securities account with the bank? |
| `CD_Account` | Does the customer have a certificate of deposit (CD) account? |
| `Online` | Does the customer use internet banking? |
| `CreditCard` | Does the customer use a credit card from another bank? |

---

## 3. Repository Structure

```
pgp-ml-personal-loan-classification/
├── data/
│   └── Loan_Modelling.csv              # 5,000 records, 14 columns
├── images/                             # EDA & model diagrams (exported from the notebook)
├── personal_loan_classification.ipynb  # full analysis notebook
├── .gitignore
└── README.md
```

---

## 4. Methodology / Workflow

```
Problem framing
      │
      ▼
Data ingestion & dictionary review
      │
      ▼
Univariate analysis  ──►  Bivariate analysis (vs. target)
      │
      ▼
Preprocessing: missing-value check · IQR outlier capping ·
negative-experience fix · feature engineering · one-hot encoding
      │
      ▼
Train/test split (70/30, stratified)
      │
      ▼
Decision Tree (baseline) ──► Pre-pruning ──► Post-pruning (ccp_alpha)
      │
      ▼
Evaluation (accuracy, ROC-AUC, precision/recall) & model comparison
      │
      ▼
Feature importance ──► Actionable business recommendations
```

---

## 5. Univariate Analysis

### Continuous variables

Distributions (histogram + KDE) for `Age`, `Experience`, `Income`, `CCAvg`, and `Mortgage`.

| | |
|:---:|:---:|
| ![Age](images/univariate_continuous_age.png) | ![Experience](images/univariate_continuous_experience.png) |
| ![Income](images/univariate_continuous_income.png) | ![CCAvg](images/univariate_continuous_ccavg.png) |
| ![Mortgage](images/univariate_continuous_mortgage.png) | |

**Observations**

- `Income`, `CCAvg`, and `Mortgage` are **right-skewed** — most values cluster at the low end with a few large outliers.
- `Age` and `Experience` are roughly **normally distributed**, though `Experience` contains **negative values** that need correcting.

### Categorical variables

Count plots for `Family`, `Education`, `Securities_Account`, `CD_Account`, `Online`, and `CreditCard`.

| | |
|:---:|:---:|
| ![Family](images/univariate_categorical_family.png) | ![Education](images/univariate_categorical_education.png) |
| ![Securities Account](images/univariate_categorical_securities_account.png) | ![CD Account](images/univariate_categorical_cd_account.png) |
| ![Online](images/univariate_categorical_online.png) | ![CreditCard](images/univariate_categorical_creditcard.png) |

**Observations**

- Most customers have family sizes of **1 or 2**.
- **Education level 1 (Undergrad)** is the most common.
- The majority **do not** hold a securities or CD account.
- Around **60%** use online banking, while **~30%** use a credit card from another bank.

---

## 6. Bivariate Analysis

### Continuous features vs. `Personal_Loan`

Box plots comparing each continuous feature across loan acceptors vs. non-acceptors.

| | |
|:---:|:---:|
| ![Age vs Loan](images/bivariate_age_vs_loan.png) | ![Experience vs Loan](images/bivariate_experience_vs_loan.png) |
| ![Income vs Loan](images/bivariate_income_vs_loan.png) | ![CCAvg vs Loan](images/bivariate_ccavg_vs_loan.png) |
| ![Mortgage vs Loan](images/bivariate_mortgage_vs_loan.png) | |

**Observations**

- Customers who accepted loans tend to have **higher income, higher CCAvg, and slightly higher mortgage**.
- `Age` and `Experience` show **no clear visual difference** between the two groups.

### Categorical features vs. `Personal_Loan`

Loan acceptance rate by each categorical feature.

| | |
|:---:|:---:|
| ![Family vs Loan](images/bivariate_family_vs_loan.png) | ![Education vs Loan](images/bivariate_education_vs_loan.png) |
| ![Securities vs Loan](images/bivariate_securities_account_vs_loan.png) | ![CD Account vs Loan](images/bivariate_cd_account_vs_loan.png) |
| ![Online vs Loan](images/bivariate_online_vs_loan.png) | ![CreditCard vs Loan](images/bivariate_creditcard_vs_loan.png) |

**Observations**

- **Education level 3 (Advanced)** has the highest loan acceptance rate.
- **CD Account holders** show a strong likelihood of accepting a loan (acceptance rate jumps from ~7% to ~46%).
- Slightly higher acceptance among online-banking and credit-card users.

---

## 7. Data Preprocessing & Feature Engineering

| Step | Detail |
|---|---|
| **Missing values** | None — the dataset has no nulls in any column. |
| **Outlier capping** | `Income`, `CCAvg`, and `Mortgage` capped using the **IQR method** (`[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`) to reduce the influence of extreme values. |
| **Negative experience fix** | Negative `Experience` values replaced with the **median** of non-negative experience. |
| **Feature engineering** | New feature `Income_per_Family = Income / Family` (per-capita income signal). |
| **Dropped columns** | `ID` (identifier) and `ZIPCode` (not meaningful for this model). |
| **Encoding** | Categorical columns (`Family`, `Education`, `Securities_Account`, `CD_Account`, `Online`, `CreditCard`) **one-hot encoded** with `drop_first=True`. |

---

## 8. Model Building — Decision Tree

- **Algorithm:** `DecisionTreeClassifier` (scikit-learn).
- **Split:** `train_test_split(test_size=0.3, random_state=42, stratify=y)` → **3,500 train / 1,500 test**, stratified to preserve the ~9.6% positive rate.

**Baseline (unconstrained) tree — test performance**

| Metric | Value |
|---|---|
| Accuracy | **0.983** |
| ROC-AUC | **0.963** |
| Precision (loan = 1) | 0.89 |
| Recall (loan = 1) | 0.94 |
| F1 (loan = 1) | 0.92 |

<p align="center"><img src="images/confusion_matrix.png" width="480" alt="Confusion matrix"></p>

The fully-grown baseline tree (visualized below) fits the training data perfectly and is prone to **overfitting**, motivating the pruning experiments that follow.

<p align="center"><img src="images/decision_tree_full.png" width="820" alt="Full decision tree"></p>

---

## 9. Model Performance, Pruning & Comparison

To control overfitting, two pruning strategies were applied.

### Pre-Pruning (limit tree complexity)

`DecisionTreeClassifier(max_depth=5, min_samples_split=50, min_samples_leaf=10, random_state=42)`

| Metric | Value |
|---|---|
| Accuracy | **0.987** |
| ROC-AUC | **0.997** |
| Precision / Recall / F1 (loan = 1) | 0.96 / 0.90 / 0.93 |

### Post-Pruning (cost-complexity pruning, `ccp_alpha`)

The cost-complexity pruning path was computed and train/test accuracy plotted against `ccp_alpha`; an optimal value of **`ccp_alpha = 0.002`** was selected.

<p align="center"><img src="images/accuracy_vs_ccp_alpha.png" width="640" alt="Accuracy vs ccp_alpha"></p>

| Metric | Value |
|---|---|
| Accuracy | **0.984** |
| ROC-AUC | **0.994** |
| Precision / Recall / F1 (loan = 1) | 0.97 / 0.86 / 0.91 |

Final post-pruned tree (compact and interpretable):

<p align="center"><img src="images/decision_tree_post_pruned.png" width="820" alt="Post-pruned decision tree"></p>

### Model Comparison

| Model | Accuracy | ROC-AUC |
|---|:---:|:---:|
| Original (unpruned) | 0.9833 | 0.9629 |
| **Pre-Pruned** | **0.9867** | **0.9972** |
| Post-Pruned | 0.9840 | 0.9940 |

> **Takeaway:** Both pruned models outperform the unpruned baseline on ROC-AUC while being far simpler. The **pre-pruned** tree gives the best headline metrics, while the **post-pruned** tree offers the best balance of **interpretability and generalization** for business use — its higher precision (0.97) means fewer wasted marketing contacts.

---

## 10. Feature Importance

The most influential predictors of loan acceptance, from the baseline and post-pruned trees.

| Baseline tree | Post-pruned tree |
|:---:|:---:|
| ![Feature importance](images/feature_importance_full.png) | ![Feature importance pruned](images/feature_importance_post_pruned.png) |

`Income`, `CD_Account`, `Education`, `CCAvg`, and `Family` consistently emerge as the dominant drivers of loan acceptance.

---

## 11. Actionable Insights & Recommendations

### Key takeaways for the marketing team

1. **High income = high potential.** Customers with higher annual income are significantly more likely to accept loans — focus above the median income threshold.
2. **CD Account is the strongest signal.** Customers with a **Certificate of Deposit account** are *much* more likely to take a personal loan (≈46% vs ≈7%). Prioritize them.
3. **Advanced education converts better.** **Education Level 3 (Advanced/Professional)** customers convert at the highest rate.
4. **Digital & credit-card users convert slightly more.** Online-banking and other-bank credit-card holders show a small but positive lift.
5. **Per-capita income adds insight.** High `Income_per_Family` flags attractive candidates even when total income isn't extreme.

### Recommended campaign strategy

- **Segment smartly:** target customers who hold a CD account, are high-income earners, and/or have advanced degrees.
- **Personalized messaging:** custom emails/app notifications (pre-approved limits, easy documentation) tuned to each profile.
- **Double down on digital:** in-app banners, SMS, and email — especially for existing online-banking users.
- **Run A/B tests:** urgency-based vs. reward-based messaging for high- vs. low-scoring segments.
- **Re-engage past non-converters** who now show strong indicators, with improved offers.

---

## 12. Conclusion & Business Impact

This project demonstrates how data-driven insights and a Decision Tree model can help AllLife Bank identify promising personal-loan customers:

- Thorough **EDA** revealed the customer attributes that matter most.
- Key predictors — **Income**, **CD Account**, **Education**, and **Credit Card usage** — were confirmed to drive loan acceptance.
- A Decision Tree was built and refined with **pre-pruning and post-pruning** to avoid overfitting and improve generalization.
- The **post-pruned model** balances performance and interpretability, making it suitable for production use.

**Business impact:** by targeting the most promising customers, the marketing team can **reduce campaign costs**, **lift conversion rates**, and **improve ROI** on personal-loan promotions.

---

## 13. How to Run

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

# 2. Launch the notebook
jupyter notebook personal_loan_classification.ipynb
```

> **Note:** the notebook reads the dataset from a relative path. Ensure `Loan_Modelling.csv` is available where the notebook expects it (see `data/Loan_Modelling.csv`).

---

## 14. Tech Stack

**Python** · **pandas** · **NumPy** · **scikit-learn** (`DecisionTreeClassifier`, cost-complexity pruning) · **Matplotlib** · **Seaborn** · **Jupyter**

---

*Project completed as part of the PostGraduate Program in Machine Learning & Data Science (Supervised Learning — Classification).*
