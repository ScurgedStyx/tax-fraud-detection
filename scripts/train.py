import argparse, yaml, os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
from tax_fraud.data import DataConfig, load_train_test, build_preprocessor, TARGET
from tax_fraud.models import ModelConfig, make_model
from tax_fraud.utils import save_model, save_json

def parse_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='configs/train.yaml')
    args = p.parse_args()

    cfg = parse_config(args.config)
    data_cfg = DataConfig(**cfg['data'])
    model_cfg = ModelConfig(**cfg['model'])
    artifacts = cfg.get('artifacts', 'artifacts')

    os.makedirs(artifacts, exist_ok=True)

    train, test = load_train_test(data_cfg)

    pre = build_preprocessor(train, target=data_cfg.target)
    X_train, y_train = train.drop(columns=[data_cfg.target]), train[data_cfg.target]

    # class imbalance
    classes = np.unique(y_train)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, cw)}

    # heuristic for XGB scale_pos_weight
    pos_ratio = (y_train == 1).mean()
    scale_pos_weight = (1 - pos_ratio) / max(pos_ratio, 1e-6)

    model = make_model(model_cfg, scale_pos_weight=scale_pos_weight)

    pipe = Pipeline([("pre", pre), ("clf", model)])
    pipe.fit(X_train, y_train)

    save_model(pipe, f"{artifacts}/model.joblib")
    save_json({"class_weights": class_weights, "scale_pos_weight": scale_pos_weight}, f"{artifacts}/training_info.json")
    print("Model saved to artifacts/model.joblib")

if __name__ == "__main__":
    main()
