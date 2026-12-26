# fraud-detection-api
Credit card fraud detection model with a cost-based alert threshold, served through a FastAPI scoring API (work in progress)

For each credit card transaction, the model receives 30 features (Time, V1 to V28, and Amount) and outputs a fraud score between 0 and 1. If the score is above a chosen threshold, the system raises an alert, meaning the transaction is suspected fraud and needs investigation. The user is an analyst team of 6 members working 8-hour shifts, and each alert takes about 10 minutes to review, so the team can handle at most 288 alerts per day. Assuming an analyst's time costs 30 euros per hour, one false alarm (an alert on a normal transaction) costs 5 euros. A missed fraud (a real fraud that raised no alert) costs the amount of the transaction. The dataset has 492 frauds over two days, and the team can review about 576 alerts over that time, which leaves little room for false alarms, so the threshold must be chosen carefully.

# Credit Card Fraud Detection (time-ordered, cost-aware)

A fraud-scoring model for card transactions, built to be judged the way a bank would judge it: how much fraud it stops and how much analyst time it wastes, not by accuracy. The plan is to serve the final model through a live scoring API.

**Status:** Phase 1 (baseline and metrics) complete. Phases 2 to 4 in progress. See the [roadmap](#roadmap).

---

## Problem statement

- **Input:** one card transaction, described by `Time`, `V1`-`V28` and `Amount` (30 features).
- **Output:** a fraud score between 0 and 1, and an alert (yes/no) when the score is above a chosen threshold.
- **User:** a fraud analyst team that can only review a limited number of alerts per day.
- **Costs (assumptions):**
  - A false alarm costs analyst time: TODO (minutes per alert x cost per minute = about EUR X per alert).
  - A missed fraud costs the transaction amount.
  - Analyst capacity: TODO (alerts per day, and how that compares with roughly 246 frauds per day in this data).
- **Goal:** the lowest total cost within the alert capacity. The threshold is chosen from these costs in Phase 2.

## Data

- Source: Kaggle "Credit Card Fraud Detection" (European cardholders, two days of transactions in September 2013).
- 284,807 transactions, 492 of them fraud (0.172%).
- `V1`-`V28` are PCA outputs, so the original features are anonymized and cannot be interpreted. `Time` is seconds since the first transaction, and `Amount` is in euros.
- The data file is not committed (see `.gitignore`). To reproduce, download `creditcard.csv` from Kaggle into `data/`.

## Why accuracy is not the metric

A model that predicts "not fraud" for every transaction scores about **99.83% accuracy** and catches **0 of the frauds**. Accuracy rewards the huge majority of easy normal transactions and hides what matters, so this project uses:

| Metric | Why |
|---|---|
| **PR-AUC** (average precision) | Main metric. Summarizes the precision/recall tradeoff and ignores the pile of easy normal transactions. |
| **ROC-AUC** | Sanity check on ranking quality. It can look excellent even when precision is poor on rare-class data. |
| **Precision / recall / F1** at a threshold | Describe the real decision: wasted analyst time (precision) and frauds stopped (recall). |

## Method

**Duplicates.** TODO: state what you did (for example, "removed N exact duplicate rows, leaving 283,726 rows and 473 frauds") and why.

**Time-ordered split (no peeking at the future).** Rows are sorted by `Time`. A random split would let training use transactions that happened after test ones, and near-identical rows from the same fraud burst could land on both sides, which inflates scores.

- **Development set:** the earliest 5/6 of the rows. All modeling decisions use only this.
- **Final test (sealed):** the latest chunk, 47,287 rows with 61 frauds. It is scored once, at the very end.
- **Cross-validation:** 4 expanding-window folds on the development set (`TimeSeriesSplit`, each fold trains on the past and validates on the next chunk).

| Fold | Train frauds | Validation frauds |
|---|---|---|
| 1 | 146 | 71 |
| 2 | 217 | 46 |
| 3 | 263 | 89 |
| 4 | 352 | 60 |

The fraud rate is not constant over time (about 0.3% in the first chunk, about 0.1% to 0.2% later), so precision is not directly comparable across folds. TODO: confirm these rates from your data.

**Implementation notes.**
- Logistic regression implemented from scratch (`src/logistic_scratch.py`) and validated against scikit-learn on toy data (`tests/test_logistic_scratch.py`): slopes and intercept agree to about 3 decimals, probabilities to about 1e-3.
- The baseline uses a scikit-learn pipeline (`StandardScaler` + `LogisticRegression`), fitted per fold so the scaler never sees validation data. Random seeds are fixed.

## Phase 1 results (baseline, folds 1-4)

TODO: paste your results here. Suggested layout:

Features	Metric	Fold 1	Fold 2	Fold 3	Fold 4	Mean	Std
With Time	PR-AUC	0.3789	0.5110	0.6780	0.7483	0.5790	0.1665
With Time	ROC-AUC	0.9330	0.9124	0.9489	0.9758	0.9425	0.0267
Without Time	PR-AUC	0.3607	0.5084	0.6722	0.7449	0.5716	0.1719
Without Time	ROC-AUC	0.9302	0.9161	0.9489	0.9760	0.9428	0.0259
Do-nothing	PR-AUC (= fraud rate)	0.0015	0.0010	0.0019	0.0013	



**Observations.** TODO: 2 to 4 sentences. For example, what happened at the 0.5 threshold, whether `Time` helped or hurt, how much the folds varied.

**Decision on `Time`.** TODO: keep or drop it, and why. A deployed model would see transactions later than any in its training data, so a raw time value is a questionable clue.

## Project structure

```
fraud-detection-api/
├── data/          # raw data, not committed
├── notebooks/     # exploration only
├── src/
│   ├── logistic_scratch.py
│   └── metrics.py          # TODO: add when you create it
├── tests/
│   └── test_logistic_scratch.py
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
# activate the environment, then:
pip install -r requirements.txt
python -m pytest
```

## Limitations

- The features are anonymized, so a flagged transaction cannot be explained in business terms to an analyst.
- Only two days of data from 2013: fraud patterns drift over time, and this data cannot show that.
- The final test contains only 61 frauds, so small differences in its score should not be over-interpreted.
- There is no customer or card ID, so each transaction is scored on its own, with no history.

## Roadmap
## phase 2 results 

### Phase 2a: class weights

Only 0.17% of transactions are fraud, so an ordinary model barely notices them during training. A **class weight** makes each fraud count more in the training loss. I compared three settings on folds 1-4 (without `Time`):

- no weights
- `class_weight="balanced"` (a fraud counts hundreds of times as much as a normal row)
- a cost-ratio weight of **23.81** = average fraud amount / cost of one false alarm

| Setting | PR-AUC mean (std) | ROC-AUC mean | Alerts per fold | Precision @0.5 | Recall @0.5 |
|---|---|---|---|---|---|
| No weights | 0.574 (0.168) | 0.942 | ~34 | 0.80 | 0.38 |
| Weight 23.81 | **0.745** (0.067) | 0.952 | ~86 | 0.64 | 0.79 |
| `"balanced"` | 0.729 (0.096) | 0.943 | ~1,134 | 0.06 | 0.84 |

**Takeaways.** Both weights beat no weights in every fold. The two weights rank about equally, because the PR-AUC gap is smaller than the fold-to-fold spread. At the default 0.5 cutoff, though, `"balanced"` raises about 1,100 alerts per fold at 6% precision, which analysts could not review. I keep 23.81 for now, and the final threshold will be chosen from costs.

## choosing the c value while regularization 

### Phase 2b: regularization

**Regularization** adds a penalty on large slopes so the model cannot lean too hard on a few examples. In scikit-learn the strength is set by `C`, and a smaller `C` means a stronger penalty. I compared L2 penalties on folds 1-4 (without `Time`, fraud weight 23.81).

| C | PR-AUC mean (std) | ROC-AUC mean | Alerts per fold @0.5 |
|---|---|---|---|
| 10 | 0.740 (0.071) | 0.952 | 86 |
| 1 | 0.746 (0.066) | 0.952 | 86 |
| 0.1 | 0.755 (0.063) | 0.954 | 84 |
| 0.01 | 0.759 (0.066) | 0.958 | 78 |
| **0.003** | **0.760** (0.065) | 0.961 | 75 |
| 0.001 | 0.759 (0.066) | 0.964 | 67 |

**Takeaways.** we started with c = 10 , a weak  penalty , with increasing the strength of penalty , there was rise in both PR-AUC and pecision 
indicating that a stronger penalty was yielding better metrics but as we go below c=0.01 , the PR-AUC plateaus and ultimately stops increasing , at c = 0.003 , PR-AUC was 0.760 (the best achieved ) , so we will pick c =0.003 

L1 regularization (C = 0.1, fold 4) set only 1 of 29 slopes (V18) to exactly zero. With so few features and plenty of data, I keep all features and use the L2 penalty with C = 0.003.

## XGboost v/s LOgistic Regression
XGBoost's PR-AUC exceeded logistic regression's in 3 of 4 folds (differences +0.051, +0.024, -0.023, +0.021; mean +0.018), but the differences vary more than their average, so I treat the two models as tied before tuning.
## settings after hyperparameter tuning

max_depth=4, learning_rate=0.05, n_estimators=600, min_child_weight=10, subsample=1.0, colsample_bytree=0.6, scale_pos_weight=23.810

### Phase 2e: cost-based threshold and final model choice

Cost = EUR 5 per false alarm + the `Amount` of every missed fraud, summed over the validation chunks of folds 1-4.

| Setting | Total cost (EUR) | Saving vs do nothing | Alerts per day (capacity 288) |
|---|---|---|---|
| Do nothing | 37,380 | 0% | 0 |
| Logistic @0.5 | 11,530 | 69.2% | 243.5 |
| XGBoost @0.5 | **10,485** | **72.0%** | 205.7 |

Per-fold cost:

| Setting | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|
| Do nothing | 9,111 | 7,160 | 10,206 | 10,904 |
| Logistic @0.5 | 2,128 | 1,284 | 5,586 | 2,532 |
| XGBoost @0.5 | 1,798 | 1,271 | 5,025 | 2,391 |

- **Threshold 0.5 is within 0.2% of each model's lowest cost** (logistic 11,510 at 0.495, XGBoost 10,470 at 0.51). This is expected, because the class weight was derived from the costs. A "middle of the low region" rule gave 0.45 and 0.34 without lowering the cost, so I rejected it and keep 0.5 for both.
- **Capacity holds** for both models at 0.5.
- **XGBoost was cheaper in all 4 folds** (gap +329, +13, +562, +141; mean 261, standard error 119, about 2.2 standard errors), roughly 9% cheaper overall. With only 4 overlapping folds this is moderate evidence, not proof, and it matches the PR-AUC direction.

**Selected model: tuned XGBoost at threshold 0.5.** TODO: confirm. Not run: kNN (low priority, and expensive on about 190,000 rows).
