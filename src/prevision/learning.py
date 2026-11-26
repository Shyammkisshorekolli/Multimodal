import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .analysis import FEATURE_NAMES, _correlations, _top_k_memberships


MODEL_FEATURES = (*FEATURE_NAMES, "quality")
MINIMUM_IMAGE_GROUPS = 10
RANDOM_SEED = 20261125


def make_image_group_split(image_ids: list[str], seed: int = RANDOM_SEED,
                           minimum_groups: int = MINIMUM_IMAGE_GROUPS) -> dict[str, list[str]]:
    groups = sorted(set(image_ids))
    if len(groups) < minimum_groups:
        raise ValueError(
            f"At least {minimum_groups} independent images are required for a train/validation/test split; "
            f"found {len(groups)}. Add more images; do not split blocks from the same image across sets."
        )
    shuffled = np.random.default_rng(seed).permutation(groups).tolist()
    test_count = max(2, math.ceil(len(groups) * 0.2))
    validation_count = max(2, math.ceil(len(groups) * 0.2))
    train_count = len(groups) - test_count - validation_count
    if train_count < 6:
        raise ValueError("At least six training images are required after reserving validation and test images")
    split = {
        "train": sorted(shuffled[:train_count]),
        "validation": sorted(shuffled[train_count:train_count + validation_count]),
        "test": sorted(shuffled[train_count + validation_count:]),
    }
    sets = {key: set(value) for key, value in split.items()}
    if sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"]:
        raise AssertionError("Image-level split leaked image IDs between partitions")
    if set.union(*sets.values()) != set(groups):
        raise AssertionError("Image-level split omitted source images")
    return split


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=np.float64).ravel()
    predicted = np.asarray(predicted, dtype=np.float64).ravel()
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Regression metrics require non-empty arrays with matching shapes")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Regression metrics require finite values")
    count_10 = max(1, int(math.ceil(actual.size * 0.10)))
    count_20 = max(1, int(math.ceil(actual.size * 0.20)))
    result = _correlations(predicted, actual)
    for fraction, count in ((10, count_10), (20, count_20)):
        predicted_membership = _top_k_memberships(predicted, count)
        if np.ptp(actual) == 0:
            precision = recall = jaccard = None
        else:
            actual_membership = _top_k_memberships(actual, count)
            overlap = float(np.minimum(predicted_membership, actual_membership).sum())
            union = float(np.maximum(predicted_membership, actual_membership).sum())
            precision = recall = overlap / count
            jaccard = overlap / union if union else None
        result.update({
            f"top_{fraction}_percent_precision": precision,
            f"top_{fraction}_percent_recall": recall,
        })
        if fraction == 20:
            result[f"top_{fraction}_percent_jaccard"] = jaccard
    result.update({
        "mae": float(np.mean(np.abs(predicted - actual))),
        "rmse": float(np.sqrt(np.mean((predicted - actual) ** 2))),
        "r2": float(1 - np.sum((actual - predicted) ** 2) / np.sum((actual - actual.mean()) ** 2)) if np.ptp(actual) else None,
        "actual_mean": float(actual.mean()),
        "actual_median": float(np.median(actual)),
        "actual_minimum": float(actual.min()),
        "actual_maximum": float(actual.max()),
        "actual_percentile_90": float(np.percentile(actual, 90)),
        "actual_percentile_95": float(np.percentile(actual, 95)),
        "actual_standard_deviation": float(actual.std()),
        "predicted_mean": float(predicted.mean()),
        "predicted_median": float(np.median(predicted)),
        "predicted_minimum": float(predicted.min()),
        "predicted_maximum": float(predicted.max()),
        "predicted_percentile_90": float(np.percentile(predicted, 90)),
        "predicted_percentile_95": float(np.percentile(predicted, 95)),
        "predicted_standard_deviation": float(predicted.std()),
        "sample_count": int(actual.size),
        "top_k_tie_method": "Fractional boundary-tie membership; fuzzy intersection/union.",
        "top_k_undefined_reason": "Actual damage is constant; top-k metrics are null." if np.ptp(actual) == 0 else None,
    })
    return result


def _load_dataset(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset CSV does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("Dataset contains no block rows")
    required = {"image_id", "image_category", "quality", "actual_jpeg_mse", "analytical_dct_predicted_mse",
                *FEATURE_NAMES}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    for row in rows:
        for name in (*FEATURE_NAMES, "quality", "actual_jpeg_mse", "analytical_dct_predicted_mse", "feature_based_vulnerability"):
            value = float(row[name])
            if not math.isfinite(value):
                raise ValueError(f"Dataset column {name} contains NaN or infinity")
            row[name] = value
    return rows


def _make_estimator(name: str):
    if name == "ridge":
        return Pipeline([("scale", StandardScaler()), ("regressor", Ridge(alpha=1.0))])
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=120, min_samples_leaf=5, max_features=0.8,
                                     random_state=RANDOM_SEED, n_jobs=1)
    if name == "extra_trees":
        return ExtraTreesRegressor(n_estimators=120, min_samples_leaf=5, max_features=0.8,
                                   random_state=RANDOM_SEED, n_jobs=1)
    raise ValueError(f"Unknown model: {name}")


def _model_metrics_by_scope(rows: list[dict], predictions: np.ndarray, model_name: str) -> list[dict]:
    output = []
    scopes = [
        ("image_quality", lambda row: (row["image_id"], row["image_category"], row["quality"])),
        ("category_quality", lambda row: (row["image_category"], row["quality"])),
        ("quality", lambda row: (row["quality"],)),
        ("overall", lambda row: ("all",)),
    ]
    for scope_name, key_function in scopes:
        indices_by_key = {}
        for index, row in enumerate(rows):
            indices_by_key.setdefault(key_function(row), []).append(index)
        for key, indices in sorted(indices_by_key.items(), key=lambda pair: str(pair[0])):
            selected = [rows[index] for index in indices]
            actual = np.array([row["actual_jpeg_mse"] for row in selected])
            result = regression_metrics(actual, predictions[indices])
            entry = {"model": model_name, "scope": scope_name, **result}
            if scope_name == "image_quality":
                entry.update({"image_id": key[0], "image_category": key[1], "quality": key[2]})
            elif scope_name == "category_quality":
                entry.update({"image_category": key[0], "quality": key[1]})
            elif scope_name == "quality":
                entry["quality"] = key[0]
            output.append(entry)
    return output


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def train_and_evaluate(dataset_path: Path, output_dir: Path) -> dict:
    rows = _load_dataset(dataset_path)
    image_ids = sorted({str(row["image_id"]) for row in rows})
    output_dir.mkdir(parents=True, exist_ok=True)
    if len(image_ids) < MINIMUM_IMAGE_GROUPS:
        status = {
            "status": "training_skipped_insufficient_images",
            "independent_image_count": len(image_ids),
            "minimum_required": MINIMUM_IMAGE_GROUPS,
            "reason": "There are too few independent images for separate image-level train, validation, and test groups.",
            "next_step": "Add more independent images and regenerate the block dataset; never split blocks from one image across partitions.",
        }
        (output_dir / "training_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status

    split = make_image_group_split(image_ids)
    index_sets = {name: {i for i, row in enumerate(rows) if row["image_id"] in group_ids}
                  for name, group_ids in split.items()}
    train_indices = sorted(index_sets["train"])
    validation_indices = sorted(index_sets["validation"])
    test_indices = sorted(index_sets["test"])
    feature_names = list(MODEL_FEATURES)
    features = np.array([[row[name] for name in feature_names] for row in rows], dtype=np.float64)
    targets = np.array([row["actual_jpeg_mse"] for row in rows], dtype=np.float64)
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError("Training dataset contains NaN or infinite values")

    candidates = ["ridge", "random_forest", "extra_trees"]
    validation_results = []
    for name in candidates:
        estimator = _make_estimator(name)
        estimator.fit(features[train_indices], targets[train_indices])
        prediction = np.maximum(0.0, estimator.predict(features[validation_indices]))
        metrics = regression_metrics(targets[validation_indices], prediction)
        validation_results.append({"model": name, **metrics})
    usable = [row for row in validation_results if row["spearman_rank_correlation"] is not None]
    if not usable:
        raise ValueError("All validation Spearman correlations are undefined; cannot select a model")
    selected_name = max(usable, key=lambda row: (row["spearman_rank_correlation"], row["pearson_correlation"] or -1))["model"]

    train_validation_indices = sorted(train_indices + validation_indices)
    test_rows = [rows[index] for index in test_indices]
    test_features = features[test_indices]
    test_targets = targets[test_indices]
    test_predictions = {}
    comparison_rows = []
    for name in candidates:
        estimator = _make_estimator(name)
        estimator.fit(features[train_validation_indices], targets[train_validation_indices])
        predicted = np.maximum(0.0, estimator.predict(test_features))
        test_predictions[name] = predicted
        comparison_rows.extend(_model_metrics_by_scope(test_rows, predicted, name))

    analytical = np.array([row["analytical_dct_predicted_mse"] for row in test_rows])
    comparison_rows.extend(_model_metrics_by_scope(test_rows, analytical, "analytical_dct_baseline"))
    _write_csv(output_dir / "test_model_comparison.csv", comparison_rows)
    _write_csv(output_dir / "validation_model_comparison.csv", validation_results)

    final_model = _make_estimator(selected_name)
    final_model.fit(features[train_validation_indices], targets[train_validation_indices])
    final_test_prediction = np.maximum(0.0, final_model.predict(test_features))
    bundle_path = output_dir / "trained_model.joblib"
    joblib.dump({"model": final_model, "feature_names": feature_names,
                 "selected_model": selected_name, "random_seed": RANDOM_SEED}, bundle_path)
    selected_rows = _model_metrics_by_scope(test_rows, final_test_prediction, selected_name)
    _write_csv(output_dir / "selected_model_test_metrics.csv", selected_rows)
    _write_csv(output_dir / "test_block_predictions.csv", [
        {**{key: row[key] for key in ("image_id", "image_category", "quality", "block_row", "block_column")},
         "actual_jpeg_mse": row["actual_jpeg_mse"], "predicted_jpeg_mse": float(value)}
        for row, value in zip(test_rows, final_test_prediction)
    ])

    importance = _importance(final_model, feature_names)
    _write_csv(output_dir / "feature_importance.csv", importance)
    _save_training_visualizations(output_dir, features[train_indices], feature_names,
                                  test_targets, final_test_prediction, comparison_rows,
                                  importance, selected_name)
    metadata = {
        "status": "trained_and_tested",
        "dataset": str(dataset_path),
        "independent_image_count": len(image_ids),
        "split_image_ids": split,
        "block_counts": {name: len(indices) for name, indices in index_sets.items()},
        "feature_names": feature_names,
        "quality_is_known_prediction_input": True,
        "excluded_prediction_inputs": ["actual_jpeg_mse", "analytical_dct_predicted_mse", "compressed image pixels"],
        "validation_selection_metric": "Highest validation Spearman correlation; fixed model settings.",
        "selected_model": selected_name,
        "candidate_models": candidates,
        "model_parameters": {name: _make_estimator(name).get_params(deep=True) for name in candidates},
        "random_seed": RANDOM_SEED,
        "final_fit_images": split["train"] + split["validation"],
        "test_images_are_unseen": True,
        "per_image_test_metrics_available": True,
        "confidence_intervals": "Not estimated; report per-image metrics and variability. Use more independent test images for stable intervals.",
        "model_bundle": str(bundle_path),
    }
    serializable = json.loads(json.dumps(metadata, default=lambda value: value.item() if hasattr(value, "item") else str(value)))
    (output_dir / "training_metadata.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return {"status": metadata["status"], "selected_model": selected_name,
            "test_image_count": len(split["test"]), "output_directory": str(output_dir)}


def _importance(model, feature_names: list[str]) -> list[dict]:
    estimator = model.named_steps["regressor"] if isinstance(model, Pipeline) else model
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        method = "impurity-based feature importance"
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_)
        method = "absolute standardized ridge coefficient"
    else:
        values = np.zeros(len(feature_names))
        method = "unavailable"
    return [{"feature": name, "importance": float(value), "method": method}
            for name, value in zip(feature_names, values)]


def _save_training_visualizations(output_dir: Path, train_features: np.ndarray,
                                  feature_names: list[str], actual: np.ndarray,
                                  predicted: np.ndarray, comparison_rows: list[dict],
                                  importance: list[dict], selected_name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(RANDOM_SEED)
    indices = np.arange(actual.size)
    if indices.size > 10000:
        indices = np.sort(rng.choice(indices, 10000, replace=False))
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual[indices], predicted[indices], s=7, alpha=0.25)
    axis.set(xlabel="Actual JPEG block MSE (intensity²)", ylabel="Predicted MSE (intensity²)",
             title=f"Held-out test: {selected_name}")
    figure.tight_layout()
    figure.savefig(output_dir / "predicted_vs_actual.png", dpi=150)
    plt.close(figure)

    correlation = np.full((len(feature_names), len(feature_names)), np.nan, dtype=np.float64)
    for first in range(len(feature_names)):
        if np.ptp(train_features[:, first]) > 0:
            correlation[first, first] = 1.0
        for second in range(first + 1, len(feature_names)):
            if np.ptp(train_features[:, first]) > 0 and np.ptp(train_features[:, second]) > 0:
                value = float(np.corrcoef(train_features[:, first], train_features[:, second])[0, 1])
                correlation[first, second] = value
                correlation[second, first] = value
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.set_facecolor("lightgray")
    image = axis.imshow(np.ma.masked_invalid(correlation), cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(feature_names)), feature_names, rotation=45, ha="right")
    axis.set_yticks(range(len(feature_names)), feature_names)
    axis.set_title("Training-set feature correlation (gray = undefined)")
    figure.colorbar(image, ax=axis, label="Pearson correlation")
    figure.tight_layout()
    figure.savefig(output_dir / "feature_correlation.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    ordered = sorted(importance, key=lambda item: item["importance"])
    axis.barh([item["feature"] for item in ordered], [item["importance"] for item in ordered])
    axis.set_title("Selected model feature importance")
    axis.set_xlabel(ordered[0]["method"] if ordered else "Importance")
    figure.tight_layout()
    figure.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close(figure)

    image_quality_rows = [row for row in comparison_rows if row["scope"] == "image_quality"]
    model_names = sorted({row["model"] for row in image_quality_rows})
    mean_spearman = [np.nanmean([row["spearman_rank_correlation"] for row in image_quality_rows
                                 if row["model"] == name and row["spearman_rank_correlation"] is not None])
                     if any(row["model"] == name and row["spearman_rank_correlation"] is not None
                            for row in image_quality_rows) else np.nan for name in model_names]
    figure, axis = plt.subplots(figsize=(10, 5))
    defined = [(name, value) for name, value in zip(model_names, mean_spearman) if np.isfinite(value)]
    if defined:
        axis.bar([item[0] for item in defined], [item[1] for item in defined])
    else:
        axis.text(0.5, 0.5, "No defined per-image Spearman values", ha="center", va="center")
    axis.set_ylabel("Mean per-image Spearman correlation")
    missing = [name for name, value in zip(model_names, mean_spearman) if not np.isfinite(value)]
    axis.set_title("Held-out model comparison" + (f"; undefined omitted: {', '.join(missing)}" if missing else ""))
    axis.tick_params(axis="x", labelrotation=35)
    figure.tight_layout()
    figure.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(figure)


def predict_image_from_bundle(image: np.ndarray, quality: int, bundle: dict) -> tuple[np.ndarray, dict]:
    from .analysis import extract_features
    features, _ = extract_features(image, quality)
    feature_row = np.array([[features[name].reshape(-1)[index] for name in bundle["feature_names"][:-1]]
                            + [quality] for index in range(features[FEATURE_NAMES[0]].size)], dtype=np.float64)
    prediction = np.maximum(0.0, bundle["model"].predict(feature_row))
    block_grid = features[FEATURE_NAMES[0]].shape
    return prediction.reshape(block_grid), {"model": bundle["selected_model"], "quality": quality,
                                            "feature_names": bundle["feature_names"]}


def predict_image(image: np.ndarray, quality: int, model_path: Path) -> tuple[np.ndarray, dict]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model bundle does not exist: {model_path}")
    return predict_image_from_bundle(image, quality, joblib.load(model_path))
