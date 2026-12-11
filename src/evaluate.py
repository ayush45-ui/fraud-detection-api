import pandas as pd 
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_score, recall_score, f1_score)



def splits(dataset , n_splits= 4):
    dataset = dataset.sort_values(by ="Time" , ascending = True).reset_index(drop = True)
    n_final = len(dataset) // 6              # one chunk: 47,287 rows on your data
    dev_df = dataset.iloc[:-n_final]         # everything before the final chunk
    final_test_df = dataset.iloc[-n_final:]

    splits = list(TimeSeriesSplit(n_splits=n_splits).split(dev_df))   # row positions only
    return dev_df, final_test_df, splits

def run_cv(dev_df, splits, build_model, cols, threshold=0.5):
    """Score a model on every fold. Returns a DataFrame with one row per fold.
    build_model: a function that returns a fresh, unfitted model or pipeline."""
    rows = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        train_df = dev_df.iloc[train_idx]
        val_df = dev_df.iloc[val_idx]
        y_train, y_val = train_df["Class"], val_df["Class"]

        model = build_model()                              # a fresh model every fold
        model.fit(train_df[cols], y_train)
        scores = model.predict_proba(val_df[cols])[:, 1]   # fraud scores
        pred = (scores >= threshold).astype(int)           # alerts

        rows.append({
            "fold": fold_idx,
            "pr_auc": average_precision_score(y_val, scores),
            "roc_auc": roc_auc_score(y_val, scores),
            "floor": y_val.mean(),
            "alerts": pred.sum(),
            "precision": precision_score(y_val, pred, zero_division=0),
            "recall": recall_score(y_val, pred, zero_division=0),
            "f1": f1_score(y_val, pred, zero_division=0),
        })
    return pd.DataFrame(rows)

