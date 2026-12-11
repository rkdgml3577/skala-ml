"""Leaderboard-oriented random-stratified OOF selection and final prediction."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import finalize
import search


NAMES = [
    "baseline_A",
    "baseline_B",
    "lgb_A_r3",
    "lgb_B_r3",
    "lgb_rich",
    "lgb_rich_deep",
]
OUT = search.OUT / "maximize_f1"


def greedy(y, predictions, steps=30):
    names = list(predictions)
    matrix = np.column_stack([predictions[name] for name in names])
    total = np.zeros(len(y))
    counts = np.zeros(len(names), dtype=int)
    best = None
    history = []
    for step in range(1, steps + 1):
        options = []
        for j in range(len(names)):
            p = (total + matrix[:, j]) / step
            threshold, f1 = search.best_th(y, p)
            options.append((f1, -abs(threshold - 0.5), j, threshold))
        f1, _, j, threshold = max(options)
        total += matrix[:, j]
        counts[j] += 1
        history.append(
            {"step": step, "added": names[j], "F1": f1, "threshold": threshold}
        )
        if best is None or f1 > best["oof_F1"]:
            best = {
                "models": {
                    names[k]: int(value) / step
                    for k, value in enumerate(counts)
                    if value
                },
                "threshold": threshold,
                "oof_F1": f1,
            }
    return best, pd.DataFrame(history)


def main():
    OUT.mkdir(exist_ok=True)
    _, y, blocks, groups, _ = search.load()
    rows = np.arange(len(y))
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(rows, y))
    oof = {}
    individual = []
    for name in NAMES:
        cache = OUT / f"oof_{name}.npy"
        if cache.exists():
            p = np.load(cache)
        else:
            p = np.zeros(len(y))
            for fold, (train, valid) in enumerate(folds, 1):
                p[valid], _ = search.fit_predict(
                    search.SPECS[name], blocks, y, groups, train, valid
                )
                print("OOF", name, fold, flush=True)
            np.save(cache, p)
        threshold, _ = search.best_th(y, p)
        individual.append({"model": name, **search.scores(y, p, threshold)})
        oof[name] = p

    selection, history = greedy(y, oof)
    (OUT / "selection_before_prediction.json").write_text(
        json.dumps(selection, indent=2)
    )
    pd.DataFrame(individual).sort_values("F1", ascending=False).to_csv(
        OUT / "individual_oof.csv", index=False
    )
    history.to_csv(OUT / "blend_search.csv", index=False)
    print("SELECTION", selection, flush=True)

    new = pd.read_csv(search.ROOT / "predict_input.csv")
    feature_names = json.loads(
        (search.ROOT / "outputs/lgbm_two_features/feature_names.json").read_text()
    )
    new = new[["SMILES"] + search.ab.PROP + feature_names["provided"]]
    needed = set()
    for name in selection["models"]:
        needed.update(search.RECIPES[search.SPECS[name]["recipe"]])
    new_blocks = finalize.new_features(new, needed)

    predictions = {}
    for name in selection["models"]:
        predictions[name], model = search.fit_predict(
            search.SPECS[name], blocks, y, groups, rows, rows[:1]
        )
        # fit_predict above is used only to obtain an identically preprocessed fitted
        # model. Its one-row prediction is discarded.
        joblib.dump(model, OUT / f"final_{name}.joblib")
        predictions[name] = finalize.predict_saved(model, blocks, new_blocks)

    p = sum(
        predictions[name] * weight
        for name, weight in selection["models"].items()
    )
    label = (p >= selection["threshold"]).astype(int)
    detail = pd.DataFrame(
        {
            "SMILES": new.SMILES,
            **{f"proba_{name}": value for name, value in predictions.items()},
            "proba_nontoxic": p,
            "label": label,
        }
    )
    detail.to_csv(OUT / "prediction_details.csv", index=False)
    detail[["SMILES", "label"]].rename(columns={"label": "output"}).to_csv(
        OUT / "predict_output_최강희.csv", index=False
    )
    print("SAVED", len(detail), "labels", dict(pd.Series(label).value_counts()), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
