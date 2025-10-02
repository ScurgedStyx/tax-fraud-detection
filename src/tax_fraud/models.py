from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

@dataclass
class ModelConfig:
    algo: str = "xgb"  # 'logreg' | 'rf' | 'xgb'
    random_state: int = 42

def make_model(cfg: ModelConfig, scale_pos_weight: float | None = None):
    if cfg.algo == "logreg":
        return LogisticRegression(max_iter=200, class_weight="balanced", n_jobs=None)
    if cfg.algo == "rf":
        return RandomForestClassifier(n_estimators=300, max_depth=None, class_weight="balanced", random_state=cfg.random_state, n_jobs=-1)
    if cfg.algo == "xgb" and XGBClassifier is not None:
        return XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=cfg.random_state,
            tree_method="hist",
            scale_pos_weight=scale_pos_weight or 1.0,
            eval_metric="logloss",
            n_jobs=-1,
        )
    # fallback
    return RandomForestClassifier(n_estimators=300, random_state=cfg.random_state, n_jobs=-1)
