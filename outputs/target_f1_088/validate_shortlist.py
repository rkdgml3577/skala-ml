"""Validate a small, OOF-preselected shortlist without touching the legacy test."""
from itertools import combinations
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import search


NAMES = ["baseline_A", "lgb_A_r3", "lgb_rich", "lgb_rich_deep"]


def weight_vectors(names):
    # Single models, equal pairs, and coarse two-model weights. This intentionally
    # keeps the validation search small enough to avoid fitting validation noise.
    for name in names:
        yield {name: 1.0}
    for a, b in combinations(names, 2):
        for wa in (0.25, 0.5, 0.75):
            yield {a: wa, b: 1.0 - wa}


def main():
    _, y, blocks, groups, rows = search.load()
    train, valid = rows["train"], rows["valid"]
    oof = {name: np.load(search.OUT / f"oof_{name}.npy") for name in NAMES}
    pred = {}
    for name in NAMES:
        cache = search.OUT / f"short_valid_{name}.npy"
        model_path = search.OUT / f"short_valid_{name}.joblib"
        if cache.exists() and model_path.exists():
            pred[name] = np.load(cache)
            continue
        pred[name], model = search.fit_predict(
            search.SPECS[name], blocks, y, groups, train, valid
        )
        np.save(cache, pred[name])
        joblib.dump(model, model_path)
        print("FITTED", name, flush=True)

    records = []
    for weights in weight_vectors(NAMES):
        poof = sum(oof[name] * weight for name, weight in weights.items())
        pvalid = sum(pred[name] * weight for name, weight in weights.items())
        threshold, oof_f1 = search.best_th(y[train], poof)
        records.append(
            {
                "models": json.dumps(weights, sort_keys=True),
                "oof_F1": oof_f1,
                **search.scores(y[valid], pvalid, threshold),
            }
        )
    result = pd.DataFrame(records).sort_values(
        ["F1", "oof_F1"], ascending=False
    )
    result.to_csv(search.OUT / "shortlist_validation.csv", index=False)
    best = result.iloc[0].to_dict()
    (search.OUT / "shortlist_selection.json").write_text(
        json.dumps(best, indent=2, ensure_ascii=False)
    )
    print(result.head(10).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
