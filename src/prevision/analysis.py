from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn
from scipy.stats import rankdata, spearmanr


BLOCK_SIZE = 8
FEATURE_NAMES = (
    "high_frequency_ratio",
    "local_variance",
    "edge_density",
    "quantization_sensitivity",
)
ABLATIONS = {
    "high_frequency_only": ("high_frequency_ratio",),
    "variance_only": ("local_variance",),
    "edge_density_only": ("edge_density",),
    "quantization_sensitivity_only": ("quantization_sensitivity",),
    "high_frequency_plus_variance": ("high_frequency_ratio", "local_variance"),
    "high_frequency_plus_edges": ("high_frequency_ratio", "edge_density"),
    "all_four_features": FEATURE_NAMES,
}
TOP_K_TIE_METHOD = "Boundary ties receive fractional membership so selected mass is exactly k."


def _validate_block_size(block_size: int) -> None:
    if isinstance(block_size, (bool, np.bool_)) or not isinstance(block_size, (int, np.integer)) or block_size != BLOCK_SIZE:
        raise ValueError(f"PRE-VISION requires {BLOCK_SIZE}x{BLOCK_SIZE} JPEG blocks")


def _validated_image_array(image: np.ndarray, block_size: int) -> np.ndarray:
    values = np.asarray(image)
    _validate_block_size(block_size)
    if values.ndim != 2 or values.size == 0 or any(dimension <= 0 for dimension in values.shape):
        raise ValueError("Expected a non-empty two-dimensional luminance image")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("Luminance image must contain only finite numeric values")
    if np.min(values) < 0 or np.max(values) > 255:
        raise ValueError("Luminance values must be within [0, 255]")
    return values


def load_luminance(path: Path, block_size: int = BLOCK_SIZE) -> np.ndarray:
    _validate_block_size(block_size)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {path}")
    with Image.open(path) as source:
        image = source.convert("YCbCr")
        luminance = np.asarray(image, dtype=np.float32)[:, :, 0]
    height = luminance.shape[0] // block_size * block_size
    width = luminance.shape[1] // block_size * block_size
    if height == 0 or width == 0:
        raise ValueError(f"Image must be at least {block_size}x{block_size} pixels")
    return luminance[:height, :width]


def blocks_of(image: np.ndarray, block_size: int = BLOCK_SIZE) -> np.ndarray:
    image = _validated_image_array(image, block_size)
    height, width = image.shape
    if height % block_size or width % block_size:
        raise ValueError(f"Image dimensions must be divisible by {block_size}")
    return image.reshape(height // block_size, block_size, width // block_size, block_size).transpose(0, 2, 1, 3)


def jpeg_luminance_quantization_table(quality: int) -> np.ndarray:
    if isinstance(quality, (bool, np.bool_)) or not isinstance(quality, (int, np.integer)) or not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be an integer from 1 through 100")
    base = np.array([
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ], dtype=np.float32)
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.floor((base * scale + 50) / 100).clip(1, 255)


def _feature_context(image: np.ndarray, block_size: int) -> dict[str, np.ndarray]:
    image = _validated_image_array(image, block_size)
    blocks = blocks_of(image, block_size)
    coefficients = dctn(blocks - 128.0, axes=(-2, -1), norm="ortho")
    frequencies = np.add.outer(np.arange(block_size), np.arange(block_size))
    high_frequency = frequencies >= block_size
    energy = coefficients**2
    total_energy = energy.sum(axis=(-2, -1))
    high_frequency_ratio = energy[..., high_frequency].sum(axis=-1) / (total_energy + 1e-12)
    local_variance = blocks.var(axis=(-2, -1))

    horizontal = np.diff(image, axis=1, prepend=image[:, :1])
    vertical = np.diff(image, axis=0, prepend=image[:1, :])
    gradient = np.hypot(horizontal, vertical)
    edge_density = blocks_of((gradient > 24).astype(np.float32), block_size).mean(axis=(-2, -1))

    return {
        "blocks": blocks,
        "coefficients": coefficients,
        "total_energy": total_energy,
        "high_frequency_ratio": high_frequency_ratio,
        "local_variance": local_variance,
        "edge_density": edge_density,
    }


def _features_for_quality(context: dict[str, np.ndarray], quality: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    table = jpeg_luminance_quantization_table(quality)
    blocks = context["blocks"]
    coefficients = context["coefficients"]
    total_energy = context["total_energy"]
    quantized = table * np.round(coefficients / table)
    residual = coefficients - quantized
    residual_energy = (residual**2).sum(axis=(-2, -1))
    quantization_sensitivity = residual_energy / (total_energy + 1e-12)
    analytical_blocks = np.clip(idctn(quantized, axes=(-2, -1), norm="ortho") + 128.0, 0.0, 255.0)
    analytical_mse = ((blocks - analytical_blocks) ** 2).mean(axis=(-2, -1))

    features = {
        "high_frequency_ratio": context["high_frequency_ratio"],
        "local_variance": context["local_variance"],
        "edge_density": context["edge_density"],
        "quantization_sensitivity": quantization_sensitivity,
    }
    if not np.isfinite(analytical_mse).all() or any(not np.isfinite(values).all() for values in features.values()):
        raise FloatingPointError("Feature extraction produced NaN or infinite values")
    return features, analytical_mse


def extract_features_for_qualities(
    image: np.ndarray, qualities: list[int] | tuple[int, ...], block_size: int = BLOCK_SIZE
) -> dict[int, tuple[dict[str, np.ndarray], np.ndarray]]:
    """Compute image-only transforms once, then reuse them for each JPEG quality."""
    if not qualities:
        raise ValueError("Provide at least one JPEG quality")
    for quality in qualities:
        jpeg_luminance_quantization_table(quality)
    context = _feature_context(image, block_size)
    return {
        quality: _features_for_quality(context, quality)
        for quality in qualities
    }


def extract_features(image: np.ndarray, quality: int, block_size: int = BLOCK_SIZE) -> tuple[dict[str, np.ndarray], np.ndarray]:
    return extract_features_for_qualities(image, [quality], block_size)[quality]


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Cannot normalize an empty map or values containing NaN/infinity")
    low, high = float(np.min(values)), float(np.max(values))
    if high - low < 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values - low) / (high - low)


def predict_features(features: dict[str, np.ndarray], names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    if not names or any(name not in features for name in names):
        raise ValueError("Prediction requires one or more known image feature maps")
    shape = features[names[0]].shape
    if any(features[name].shape != shape for name in names):
        raise ValueError("Feature maps must have identical shapes")
    prediction = np.mean([normalize(features[name]) for name in names], axis=0)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Feature prediction produced NaN or infinite values")
    return prediction


def percentile_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    flat = values.ravel()
    if flat.size == 0 or not np.isfinite(flat).all():
        raise ValueError("Cannot rank an empty map or values containing NaN/infinity")
    if flat.size == 1:
        return np.full(values.shape, 0.5, dtype=np.float64)
    ranks = (rankdata(flat, method="average") - 1.0) / (flat.size - 1.0)
    return ranks.reshape(values.shape)


def _correlations(prediction: np.ndarray, actual: np.ndarray) -> dict[str, float | None]:
    first = np.asarray(prediction, dtype=np.float64).ravel()
    second = np.asarray(actual, dtype=np.float64).ravel()
    if first.size == 0 or second.size == 0:
        raise ValueError("Correlation requires non-empty arrays")
    if first.shape != second.shape:
        raise ValueError("Prediction and actual arrays must have identical shapes")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Correlation inputs must contain only finite values")
    if first.size < 2 or np.ptp(first) == 0 or np.ptp(second) == 0:
        pearson = None
        spearman = None
    else:
        pearson = float(np.corrcoef(first, second)[0, 1])
        rank_result = spearmanr(first, second)
        spearman = float(rank_result.statistic) if np.isfinite(rank_result.statistic) else None
        pearson = pearson if np.isfinite(pearson) else None
    return {"pearson_correlation": pearson, "spearman_rank_correlation": spearman}


def _top_k_memberships(values: np.ndarray, count: int) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).ravel()
    threshold = np.partition(flat, flat.size - count)[flat.size - count]
    selected = np.zeros(flat.shape, dtype=np.float64)
    above = flat > threshold
    tied = flat == threshold
    remaining_mass = count - int(np.count_nonzero(above))
    selected[above] = 1.0
    selected[tied] = remaining_mass / int(np.count_nonzero(tied))
    return selected


def evaluation_metrics(prediction: np.ndarray, actual: np.ndarray) -> dict[str, float | int | str | None]:
    prediction = np.asarray(prediction, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if prediction.shape != actual.shape:
        raise ValueError(f"Prediction shape {prediction.shape} differs from actual shape {actual.shape}")
    if prediction.size == 0 or not np.isfinite(prediction).all() or not np.isfinite(actual).all():
        raise ValueError("Evaluation requires non-empty prediction and damage maps with only finite values")
    predicted = prediction.ravel()
    damage = actual.ravel()
    count = max(1, int(np.ceil(predicted.size * 0.2)))
    predicted_membership = _top_k_memberships(predicted, count)
    actual_is_constant = np.ptp(damage) == 0
    actual_membership = _top_k_memberships(damage, count)
    overlap = float(np.minimum(predicted_membership, actual_membership).sum())
    union = float(np.maximum(predicted_membership, actual_membership).sum())
    if actual_is_constant:
        precision = recall = jaccard = None
    else:
        precision = overlap / count
        recall = overlap / count
        jaccard = overlap / union if union else None
    return {
        **_correlations(predicted, damage),
        "top_20_percent_precision": precision,
        "top_20_percent_recall": recall,
        "top_20_percent_jaccard": jaccard,
        "top_20_percent_tie_method": TOP_K_TIE_METHOD,
        "top_20_percent_undefined_reason": "Actual damage is constant; no meaningful top-k damage ranking exists." if actual_is_constant else None,
        "block_count": int(predicted.size),
    }


def actual_damage_statistics(actual: np.ndarray) -> dict[str, float]:
    values = np.asarray(actual, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Actual damage statistics require non-empty finite values")
    return {
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "percentile_90": float(np.percentile(values, 90)),
        "percentile_95": float(np.percentile(values, 95)),
    }


def measure_jpeg_damage(image: np.ndarray, quality: int, output_path: Path, block_size: int = BLOCK_SIZE) -> tuple[np.ndarray, np.ndarray]:
    jpeg_luminance_quantization_table(quality)
    image = _validated_image_array(image, block_size)
    original_blocks = blocks_of(image, block_size)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="L")
    source.save(output_path, format="JPEG", quality=quality, subsampling=0, optimize=False)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise OSError(f"JPEG encoder did not create output: {output_path}")
    with Image.open(output_path) as decoded:
        reconstructed = np.asarray(decoded.convert("L"), dtype=np.float32)
    if reconstructed.shape != image.shape:
        raise ValueError(f"JPEG dimensions {reconstructed.shape} do not match source {image.shape}")
    reconstructed_blocks = blocks_of(reconstructed, block_size)
    if original_blocks.shape != reconstructed_blocks.shape:
        raise ValueError("Original and reconstructed block grids differ")
    actual_mse = ((original_blocks - reconstructed_blocks) ** 2).mean(axis=(-2, -1))
    return reconstructed, actual_mse
