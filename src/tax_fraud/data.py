from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

TARGET = "target"

@dataclass
class DataConfig:
    train_csv: str = "data/train.csv"
    test_csv: str = "data/test.csv"
    target: str = TARGET
    test_size: float = 0.2
    random_state: int = 42

def load_train_test(cfg: DataConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(cfg.train_csv)
    if cfg.test_csv and pathlib.Path(cfg.test_csv).exists():
        test = pd.read_csv(cfg.test_csv)
    else:
        train, test = train_test_split(train, test_size=cfg.test_size, random_state=cfg.random_state, stratify=train[cfg.target])
    return train, test

def build_preprocessor(df: pd.DataFrame, target: str = TARGET) -> ColumnTransformer:
    X = df.drop(columns=[target])
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])

    pre = ColumnTransformer(
        transformers=[("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)]
    )
    return pre
