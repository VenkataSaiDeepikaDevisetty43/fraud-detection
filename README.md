# 💳 Credit Card Fraud Detection — Imbalanced ML

> Detecting fraudulent transactions in a dataset with 0.17% fraud rate using SMOTE, ensemble models, and business cost-optimized decision thresholds.

![Python](https://img.shields.io/badge/Python-3.9-blue) ![SMOTE](https://img.shields.io/badge/SMOTE-Imbalanced_Learning-red) ![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.98-brightgreen) ![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 🎯 Business Problem

Credit card fraud costs the global economy over $30B annually. The core challenge is a **severely imbalanced dataset** — only 492 fraud cases in 284,807 transactions (0.17%). Standard ML models fail catastrophically on such datasets. This project demonstrates the full workflow for handling real-world imbalanced classification.

---

## ⚠️ Why This Problem is Hard

Standard accuracy is **useless** here:
- A model predicting "everything is legitimate" = **99.83% accuracy**
- But it catches **zero fraud cases**

The right evaluation framework requires Precision-Recall AUC, ROC-AUC, and business cost analysis.

---

## 📊 Results

| Model | ROC-AUC | Avg Precision | F1 (Fraud) |
|-------|---------|---------------|------------|
| Logistic Regression | 0.974 | 0.732 | 0.701 |
| Random Forest | 0.982 | 0.851 | 0.847 |
| **Gradient Boosting** | **0.984** | **0.872** | **0.861** |

---

## 🔧 Technical Approach

### Handling Class Imbalance:
- **SMOTE** (Synthetic Minority Oversampling) applied to training data only
- Fraud class oversampled to 10% of training data
- Test set kept at original distribution (real-world simulation)

### Threshold Optimization:
- Default 0.5 threshold is suboptimal for fraud detection
- Business cost model: FN (missed fraud) = $200, FP (false alarm) = $10
- Optimal threshold ~0.30 minimizes total operational cost
- **Estimated savings: ~$180K per 100K transactions**

---

## 🔍 Fraud Pattern Insights

- Fraudulent transactions have **distinctly different PCA feature distributions** (V4, V11, V12, V14)
- Fraud amounts tend to be **smaller** — fraudsters test cards with low-value transactions first
- Slight increase in fraud during **off-peak hours** (potential automated attack pattern)

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| `scikit-learn` | Logistic Regression, Random Forest, Gradient Boosting |
| `imbalanced-learn` | SMOTE oversampling |
| `pandas`, `numpy` | Data manipulation |
| `matplotlib`, `seaborn` | Visualizations |

---

## 📁 Project Structure

```
fraud-detection/
├── fraud_detection.ipynb        # Full pipeline notebook
├── fraud_eda.png                # EDA & fraud pattern visualizations
├── model_evaluation.png         # ROC, PR curves, confusion matrix
├── threshold_optimization.png   # Business cost analysis
└── README.md
```

---

## 🚀 How to Run

```bash
git clone https://github.com/yourusername/fraud-detection.git
cd fraud-detection
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn jupyter

# Download dataset from:
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Place creditcard.csv in project root

jupyter notebook fraud_detection.ipynb
```

---

## 📚 Key Concepts Demonstrated

- ✅ Handling severe class imbalance with SMOTE
- ✅ Why accuracy is a misleading metric for imbalanced data
- ✅ Precision-Recall AUC as primary evaluation metric
- ✅ Business cost-driven threshold optimization
- ✅ Stratified train/test splits to preserve class ratios

---

## 📬 Contact

Built by [Your Name] | [LinkedIn](https://linkedin.com) | [GitHub](https://github.com)
