"""Refit the validation-selected two-model blend and create final predictions."""
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import finalize
import search


WEIGHTS = {"lgb_A_r3": 0.25, "lgb_rich": 0.75}


def main():
    _, y, blocks, groups, rows = search.load()
    dev = np.r_[rows["train"], rows["valid"]]
    test = rows["test"]
    folds = list(
        search.StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
            dev, y[dev], groups[dev]
        )
    )

    dev_oof = {}
    for name in WEIGHTS:
        cache = search.OUT / f"short_final_dev_oof_{name}.npy"
        if cache.exists():
            dev_oof[name] = np.load(cache)
            continue
        p = np.zeros(len(dev))
        for fold, (a, c) in enumerate(folds, 1):
            p[c], _ = search.fit_predict(
                search.SPECS[name], blocks, y, groups, dev[a], dev[c]
            )
            print("DEV", name, fold, flush=True)
        np.save(cache, p)
        dev_oof[name] = p

    poof = sum(dev_oof[name] * weight for name, weight in WEIGHTS.items())
    threshold, oof_f1 = search.best_th(y[dev], poof)
    locked = {
        "models": WEIGHTS,
        "threshold": threshold,
        "dev_group_oof_F1": oof_f1,
        "selection_validation_F1": 0.8252032520325203,
        "target_F1": 0.88,
    }
    (search.OUT / "final_selection_before_test.json").write_text(
        json.dumps(locked, indent=2)
    )

    models, test_pred = {}, {}
    for name in WEIGHTS:
        test_pred[name], models[name] = search.fit_predict(
            search.SPECS[name], blocks, y, groups, dev, test
        )
        joblib.dump(models[name], search.OUT / f"best_final_{name}.joblib")
    ptest = sum(test_pred[name] * weight for name, weight in WEIGHTS.items())
    result = {
        "model": "lgb_A_r3_25_rich_75",
        **search.scores(y[test], ptest, threshold),
    }
    (search.OUT / "best_test_results.json").write_text(
        json.dumps(result, indent=2)
    )
    pd.DataFrame(
        {"row": test, "label": y[test], **test_pred, "ensemble": ptest}
    ).to_csv(search.OUT / "best_test_predictions.csv", index=False)
    print("LEGACY TEST", result, flush=True)

    new = pd.read_csv(search.ROOT / "predict_input.csv")
    names = json.loads(
        (search.ROOT / "outputs/lgbm_two_features/feature_names.json").read_text()
    )
    new = new[["SMILES"] + search.ab.PROP + names["provided"]]
    needed = set()
    for model in models.values():
        needed.update(search.RECIPES[model["spec"]["recipe"]])
    new_blocks = finalize.new_features(new, needed)
    pred = {
        name: finalize.predict_saved(model, blocks, new_blocks)
        for name, model in models.items()
    }
    p = sum(pred[name] * weight for name, weight in WEIGHTS.items())
    assert len(p) == len(new) and np.isfinite(p).all()
    detail = pd.DataFrame(
        {
            "SMILES": new.SMILES,
            **{f"proba_{name}": value for name, value in pred.items()},
            "proba_nontoxic": p,
            "label": (p >= threshold).astype(int),
        }
    )
    detail.to_csv(search.OUT / "best_prediction_details.csv", index=False)
    detail[["SMILES", "label"]].to_csv(
        search.OUT / "best_predict_output_최강희.csv", index=False
    )
    print("SAVED", len(detail), "threshold", threshold, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
