"""Independent, dependency-free integrity checks for published Climate9704 tables.

This audits the *independent PRISM climate benchmark*, not the source-paper
HydroJEPA imagery or original model checkpoints. No mutation occurs.
"""
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "climate9704"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{path}: empty header")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, context):
    number = float(value)
    require(math.isfinite(number), f"Non-finite {context}")
    return number


def audit(root=ROOT):
    root = Path(root)
    data = root / "data" / "climate9704"
    sites = read_csv(data / "sites.csv")
    pred = read_csv(data / "predictions.csv")
    flags = read_csv(data / "quality_flags.csv")
    history = read_csv(root / "climate9704" / "history.csv")
    metrics = read_csv(root / "climate9704" / "metrics.csv")

    keys = [row["patch_id"] for row in sites]
    require(len(keys) == len(set(keys)) == 9704, "Expected 9704 unique site IDs")
    site_by_id = {r["patch_id"]: r for r in sites}
    splits = Counter(r["split"] for r in sites)
    require(splits == {"train": 5822, "val": 1941, "test": 1941},
            f"Unexpected splits: {splits}")
    block_splits = defaultdict(set)
    for s in sites:
        block_splits[s["block"]].add(s["split"])
        for variable in ("ppt_2022", "ppt_2023", "tmean_2022", "tmean_2023"):
            finite(s[variable], f"site {s['patch_id']} {variable}")
    require(len(block_splits) == 256 and all(len(x) == 1 for x in block_splits.values()),
            "Spatial block leakage or incorrect block count")

    pred_keys = [r["patch_id"] for r in pred]
    expected = {k for k, s in site_by_id.items() if s["split"] == "test"}
    require(len(pred_keys) == len(set(pred_keys)) == 1941, "Duplicate or missing prediction IDs")
    require(set(pred_keys) == expected, "Prediction/site test keys mismatch")

    negative = {}
    for r in pred:
        s = site_by_id[r["patch_id"]]
        require(all(r[field] == s[field] for field in ("state", "region", "block")),
                f"Wrong join for {r['patch_id']}")
        for variable in ("ppt", "tmean"):
            for suffix in ("observed", "JEPA", "persistence"):
                finite(r[f"{variable}_{suffix}"], f"{r['patch_id']} {variable}_{suffix}")
            for suffix, yr in (("observed", "2023"), ("persistence", "2022")):
                require(abs(float(r[f"{variable}_{suffix}"]) - float(s[f"{variable}_{yr}"])) < 1e-7,
                        f"Incorrect {variable} label for {r['patch_id']}")
        if float(r["ppt_JEPA"]) < 0:
            negative[r["patch_id"]] = r

    flagged = [r["patch_id"] for r in flags]
    require(len(flagged) == len(set(flagged)) == 23, "Expected 23 unique quality flags")
    require(set(flagged) == set(negative), "Negative precipitation flags differ from predictions")
    for f in flags:
        r = negative[f["patch_id"]]
        s = site_by_id[f["patch_id"]]
        require(f["flag"] == "negative_rain_estimate", "Incorrect flag label")
        require(all(f[k] == s[k] for k in ("region", "state", "lon", "lat")),
                "Flag metadata differs")
        for k in ("ppt_observed", "ppt_JEPA"):
            require(abs(float(f[k]) - float(r[k])) < 1e-7, "Flag value mismatch")

    epochs = [int(row["epoch"]) for row in history]
    require(epochs == list(range(1, 101)), "Expected sequential 100-epoch training history")
    best = min(history, key=lambda row: finite(row["val_prediction"], "validation loss"))
    require(int(best["epoch"]) == 84, "Best checkpoint epoch is not 84")
    require(len(metrics) == 28, "Expected 28 reported metric rows")
    regions = {r["region"] for r in sites}
    require(len(regions) == 6, "Expected six geographic analysis regions")
    expected_metric_keys = {(variable, method, region)
                            for variable in ("ppt", "tmean")
                            for method in ("JEPA", "persistence")
                            for region in regions | {"ALL"}}
    observed_metric_keys = [(r["variable"], r["method"], r["region"]) for r in metrics]
    require(len(set(observed_metric_keys)) == 28
            and set(observed_metric_keys) == expected_metric_keys,
            "Missing or duplicated metric rows")

    for m in metrics:
        group = pred if m["region"] == "ALL" else [r for r in pred if r["region"] == m["region"]]
        require(int(m["n"]) == len(group), "Wrong region sample size")
        var, method = m["variable"], m["method"]
        y = [float(row[f"{var}_observed"]) for row in group]
        yp = [float(row[f"{var}_{method}"]) for row in group]
        n = len(y)
        err = [a - b for a, b in zip(yp, y)]
        mean = sum(y) / n
        total = sum((v - mean) ** 2 for v in y)
        vals = {"r2": 1 - sum(e * e for e in err) / total if total > 0 else float("nan"),
                "rmse": math.sqrt(sum(e * e for e in err) / n),
                "mae": sum(abs(e) for e in err) / n,
                "bias": sum(err) / n}
        for key, calculated in vals.items():
            require(abs(finite(m[key], key) - calculated) < 1e-8,
                    f"Metric differs: {var}/{method}/{m['region']}/{key}")

    return {"sites": len(sites), "test_predictions": len(pred),
            "negative_rain_flags": len(flags), "metric_values": 28 * 4,
            "epochs": len(history), "best_epoch": 84}


if __name__ == "__main__":
    print("Climate9704 table audit PASS:", audit())
