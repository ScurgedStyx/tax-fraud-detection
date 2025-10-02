import argparse, yaml, os, json
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
from tax_fraud.data import DataConfig, load_train_test, TARGET, build_preprocessor
from tax_fraud.utils import load_model, save_json
from tax_fraud.metrics import compute_metrics

def parse_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def plot_curves(y_true, y_prob, outdir="artifacts"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC curve")
    plt.savefig(f"{outdir}/roc_curve.png", dpi=160); plt.close()

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR curve")
    plt.savefig(f"{outdir}/pr_curve.png", dpi=160); plt.close()

def try_shap(pipe, X_sample, outdir="artifacts"):
    try:
        import shap
        explainer = shap.Explainer(pipe.named_steps["clf"])
        shap_values = explainer(X_sample, check_additivity=False)
        shap.plots.beeswarm(shap_values, show=False)
        plt = shap.plots._utils.plt
        plt.savefig(f"{outdir}/shap_beeswarm.png", dpi=160); plt.close()
    except Exception as e:
        print(f"SHAP skipped: {e}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='configs/eval.yaml')
    args = p.parse_args()

    cfg = parse_config(args.config)
    data_cfg = DataConfig(**cfg['data'])
    artifacts = cfg.get('artifacts', 'artifacts')
    os.makedirs(artifacts, exist_ok=True)

    train, test = load_train_test(data_cfg)
    model = load_model(f"{artifacts}/model.joblib")

    X_test, y_test = test.drop(columns=[data_cfg.target]), test[data_cfg.target]
    y_prob = model.predict_proba(X_test)[:,1]
    metrics = compute_metrics(y_test.values, y_prob, threshold=cfg.get("threshold", 0.5))
    save_json(metrics, f"{artifacts}/metrics.json")

    plot_curves(y_test.values, y_prob, artifacts)

    # SHAP on small sample of transformed features (best-effort)
    try_shap(model, model.named_steps["pre"].transform(X_test)[:200], artifacts)

    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
