import pandas as pd 
from sklearn.model_selection import TimeSeriesSplit



def folds(dataset):
    dataset = dataset.sort_values(by ="Time" , ascending = True).reset_index(drop = True)
    n_final = len(dataset) // 6              # one chunk: 47,287 rows on your data
    dev_df = dataset.iloc[:-n_final]         # everything before the final chunk
    final_test_df = dataset.iloc[-n_final:]

    tscv = TimeSeriesSplit(n_splits = 4)
    folds = []
    for fold_idx  , (train_idx , val_idx) in enumerate(tscv.split(dev_df)):
     train_df = dev_df.iloc[train_idx]
     val_df = dev_df.iloc[val_idx]
     train_ones = train_df["Class"].sum()
     val_ones = val_df["Class"].sum()
     folds.append((train_df , val_df))

     print(
        f"Fold{fold_idx +1}: "
        f"Train rows= {len(train_df)} (Class= 1 count : {train_ones}) |"
        f"Val rows = {len(val_df)} (Class = 1 count : {val_ones})"
     )