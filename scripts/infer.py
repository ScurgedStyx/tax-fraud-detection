import argparse, pandas as pd, os
from tax_fraud.utils import load_model

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, default='artifacts/model.joblib')
    p.add_argument('--input', type=str, required=True, help='CSV avec mêmes features que le train, sans target')
    p.add_argument('--output', type=str, default='artifacts/predictions.csv')
    args = p.parse_args()

    pipe = load_model(args.model)
    df = pd.read_csv(args.input)
    probs = pipe.predict_proba(df)[:,1]
    out = df.copy()
    out['fraud_prob'] = probs
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")

if __name__ == "__main__":
    main()
