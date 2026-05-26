```markdown
# Employee Leadership Opportunity & Attrition Analysis

A machine learning project that predicts employee attrition and identifies the organizational factors driving voluntary turnover, with a specific focus on the role of leadership opportunities and career advancement.

---

## Overview

Employee attrition costs organizations between 50–200% of an employee's annual salary per departure. This project applies data mining and classification techniques to a synthetic HR dataset to:

- Predict which employees are at risk of leaving
- Identify the strongest drivers of attrition
- Analyze whether limited leadership access increases attrition risk among high-performing employees
- Translate findings into actionable HR retention recommendations

**Research Questions:**
1. Do high-performing employees frequently leave due to a lack of leadership opportunities?
2. Is it possible to accurately predict which employees are at high risk of leaving?
3. Which factors are most correlated with an employee's choice to leave?

---

## Dataset

**Source:** [Synthetic Employee Attrition Classification Dataset — Kaggle](https://www.kaggle.com)

| File | Records | Description |
|------|---------|-------------|
| `train.csv` | 59,598 | Labeled training data |
| `test.csv` | 14,900 | Held-out evaluation data |
| **Total** | **74,498** | 25 attributes per record |

**Target Variable:** `Attrition` (binary: 0 = Stayed, 1 = Left)

**Feature Categories:**
- **Demographic:** Age, Gender, Marital Status, Education Level, Number of Dependents
- **Career:** Job Role, Job Level, Years at Company, Number of Promotions
- **Experience:** Leadership Opportunities, Innovation Opportunities, Work-Life Balance, Job Satisfaction
- **Work Conditions:** Remote Work, Distance from Home, Overtime
- **Compensation & Org:** Monthly Income, Company Size, Company Reputation, Employee Recognition

No missing values were found in either file; all 74,498 records were used in full.

---

## Project Structure

```
├── Employee_Attrition_Project_Final.ipynb   # Main analysis notebook
├── train.csv                                # Training dataset
├── test.csv                                 # Test dataset
├── Final_Project_Report.pdf                 # Full project report
└── README.md
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/employee-attrition-analysis.git
cd employee-attrition-analysis

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn statsmodels scipy
```

Then open the notebook:

```bash
jupyter notebook Employee_Attrition_Project_Final.ipynb
```

---

## Methodology

### Preprocessing
- Dropped `Employee_ID` (no predictive value)
- One-hot encoded all categorical variables (Job Role, Gender, Marital Status, Education Level, Work-Life Balance, Job Satisfaction, etc.)
- Applied `StandardScaler` for scale-sensitive models (Logistic Regression, LDA, Neural Network)
- Retained 273 outlier records (employees with 47+ years tenure) to avoid biasing the dataset

### Feature Engineering
A composite variable `Low_Leadership_Exposure` was created to flag employees who simultaneously had:
- Zero promotions (bottom 25th percentile), **and**
- No formal leadership opportunities

Chi-squared test confirmed statistical significance: **p < 0.001**

### Models Trained

| Model | Notes |
|-------|-------|
| Logistic Regression | Baseline; interpretable coefficients; `class_weight=balanced` |
| Random Forest | Ensemble; feature importance rankings; 200 trees |
| Naive Bayes | Gaussian; computational baseline |
| Neural Network | MLP (32→16 neurons), ReLU, Adam optimizer |
| Linear Discriminant Analysis (LDA) | Probabilistic; finds maximal class separation |

### Evaluation Metrics
- **ROC-AUC** — primary ranking metric (target ≥ 0.80)
- **Recall** — most operationally critical (minimize missed at-risk employees)
- **Precision**, **F1-Score**, **Accuracy** — secondary metrics
- **Confusion Matrix** — false negative analysis

### Hyperparameter Tuning
GridSearchCV with 5-fold stratified cross-validation was applied to Logistic Regression and Random Forest, using ROC-AUC as the scoring metric.

### Statistical Validation
- **ANOVA** — tested mean differences across numerical features between attrition groups
- **Chi-squared tests** — tested distributional differences across categorical features

---

## Results

### Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Logistic Regression** | **75.30%** | 73.02% | **75.58%** | **74.28%** | **0.8451** ✅ |
| LDA | 75.37% | 73.93% | 73.86% | 73.89% | 0.8448 ✅ |
| Random Forest | 75.05% | 73.99% | 72.70% | 73.34% | 0.8394 ✅ |
| Neural Network | 74.23% | 72.94% | 72.16% | 72.55% | 0.8306 ✅ |
| Naive Bayes | 72.86% | 69.23% | 76.49% | 72.68% | 0.8092 ✅ |

All five models exceeded the 0.80 ROC-AUC target.

**Selected Model: Logistic Regression**
- Highest ROC-AUC (0.8451) and recall (75.58%)
- Lowest false negative count (1,717) — fewest missed at-risk employees
- Cross-validation AUC: **0.8411 ± 0.0040** (stable and generalizable)
- Best tuned config: `C=0.1`, `L1 regularization`

### Top Feature Importances (Random Forest)

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | Distance from Home | 8.12% |
| 2 | Monthly Income | 7.78% |
| 3 | Company Tenure | 7.31% |
| 4 | Job Level Senior | 7.25% |
| 5 | Years at Company | 6.86% |
| 6 | Age | 6.82% |
| 7 | Marital Status Single | 5.52% |
| 8 | Remote Work | 4.72% |
| 9 | Number of Dependents | 4.29% |
| 10 | Number of Promotions | 3.72% |

### Leadership Exposure Analysis

| Group | Left | Stayed |
|-------|------|--------|
| Fair/Good Exposure | ~46% | ~54% |
| Low Exposure | ~50% | ~50% |

- Chi-squared: **χ² = 82.69, p = 9.62e-20**
- Logistic regression coefficient: **-0.1496** (≈14% lower odds of staying)
- Leadership exposure is a statistically significant contributing factor, but operates most powerfully in combination with other retention levers

---

## Key Findings

- **Job Level** is the strongest univariate predictor: entry-level employees leave at 63.2% vs. 20.3% for senior employees
- **Remote Work** has the largest single protective effect: on-site attrition is 52.9% vs. 24.9% for remote workers
- **Distance from Home** is the most statistically significant numerical predictor (F = 549.34, p = 6.18e-121)
- **Number of Promotions** is inversely related to attrition — employees with 0–1 promotions account for the largest attrition group
- **Work-Life Balance** is the strongest categorical predictor overall (chi-squared p < 10⁻²²⁰)
- **Age** and **Company Tenure** showed minimal standalone predictive power
- Decision boundaries in this HR dataset are largely linear — Logistic Regression and LDA tied for top AUC, outperforming Random Forest and Neural Network

---

## Recommendations

| Priority | Recommendation | Evidence |
|----------|---------------|---------|
| 🔴 High | **Expand remote/hybrid work** — especially for employees commuting 50+ miles | 28 pp attrition gap; #1 chi-squared categorical predictor |
| 🔴 High | **Compensation benchmarking** — targeted raises for high-risk segments | Monthly income = 2nd strongest RF feature |
| 🟡 Medium | **Structured promotion pathways** — for employees stagnant 3+ years | Zero-promotion group has highest attrition |
| 🟡 Medium | **Leadership development programs** — stretch assignments for low-exposure employees | 14% lower odds of staying; chi-squared p < 10⁻¹⁹ |
| 🟢 Ongoing | **Work-life balance initiatives** — flexible scheduling, workload management | Strongest categorical predictor overall |

---

## Technologies Used

- **Python 3.x**
- `pandas`, `numpy` — data manipulation
- `scikit-learn` — classification models, preprocessing, cross-validation
- `statsmodels` — logistic regression statistical output
- `scipy` — ANOVA, chi-squared tests
- `matplotlib`, `seaborn` — visualization

---
