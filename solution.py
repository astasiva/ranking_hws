#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
from catboost import CatBoostRanker

PARAMS = dict(
    loss_function="YetiRank",
    iterations=981,
    depth=6,
    learning_rate=0.05,
    random_seed=42,
    thread_count=6,
    allow_writing_files=False,
)

def train(data_dir, model_file):
    data = pd.read_csv(data_dir / "train.csv").sort_values("QueryId", kind="stable")
    x = data.drop(columns=["QueryId", "Label"]).astype("float32")
    model = CatBoostRanker(**PARAMS)
    model.fit(x, data.Label, group_id=data.QueryId, verbose=False)
    model.save_model(str(model_file))

def predict(data_dir, model_file, submission_file):
    model = CatBoostRanker()
    model.load_model(str(model_file))
    data = pd.read_csv(data_dir / "test.csv")
    x = data[model.feature_names_].astype("float32")
    scores = model.predict(x, thread_count=6)
    pd.DataFrame({"ObjectId": data.ObjectId, "Score": scores}).to_csv(submission_file, index=False)

def main():
    parser = argparse.ArgumentParser(description="HW3: learning to rank")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--model_file", type=Path, required=True)
    parser.add_argument("--submission_file", type=Path)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    if args.train:
        train(args.data_dir, args.model_file)
    else:
        predict(args.data_dir, args.model_file, args.submission_file)

if __name__ == "__main__":
    main()
