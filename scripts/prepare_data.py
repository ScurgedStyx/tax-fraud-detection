import argparse, os, pandas as pd
from sklearn.model_selection import train_test_split

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=str, default='data/raw.csv')
    p.add_argument('--target', type=str, default='target')
    p.add_argument('--test_size', type=float, default=0.2)
    p.add_argument('--out_train', type=str, default='data/train.csv')
    p.add_argument('--out_test', type=str, default='data/test.csv')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.input)
    train, test = train_test_split(df, test_size=args.test_size, random_state=args.seed, stratify=df[args.target])
    os.makedirs('data', exist_ok=True)
    train.to_csv(args.out_train, index=False)
    test.to_csv(args.out_test, index=False)
    print(f"Saved {args.out_train} and {args.out_test}")

if __name__ == "__main__":
    main()
