from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _expand(block_map: np.ndarray, image_shape: tuple[int, int], block_size: int) -> np.ndarray:
    expanded = np.repeat(np.repeat(block_map, block_size, axis=0), block_size, axis=1)
    if expanded.shape != image_shape:
        raise ValueError(f"Expanded map shape {expanded.shape} does not match image {image_shape}")
    return expanded


def save_clean_prediction_actual_comparison(
    original: np.ndarray,
    predicted_mse: np.ndarray,
    actual_mse: np.ndarray,
    output_path: Path,
    block_size: int = 8,
) -> None:
    original = np.asarray(original, dtype=np.float64)
    predicted_mse = np.asarray(predicted_mse, dtype=np.float64)
    actual_mse = np.asarray(actual_mse, dtype=np.float64)
    if original.ndim != 2 or original.size == 0 or not np.isfinite(original).all():
        raise ValueError("Original luminance must be a non-empty finite 2D array")
    if predicted_mse.ndim != 2 or predicted_mse.size == 0 or not np.isfinite(predicted_mse).all():
        raise ValueError("Predicted map must be a non-empty finite 2D array")
    if actual_mse.shape != predicted_mse.shape:
        raise ValueError("Predicted and actual maps must have identical shapes")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("Block size must be a positive integer")

    predicted = _expand(predicted_mse, original.shape, block_size)
    actual = _expand(actual_mse, original.shape, block_size)
    difference = predicted - actual
    damage_max = max(float(np.max(predicted)), float(np.max(actual)), 1e-12)
    error_limit = max(float(np.max(np.abs(difference))), 1e-12)

    figure = plt.figure(figsize=(14, 9), facecolor="white")
    panel_positions = [(0.06, 0.53), (0.54, 0.53), (0.06, 0.07), (0.54, 0.07)]
    panel_specs = [
        (original, "gray", 0.0, 255.0),
        (predicted, "magma", 0.0, damage_max),
        (actual, "magma", 0.0, damage_max),
        (difference, "coolwarm", -error_limit, error_limit),
    ]
    headings = (
        "Original luminance",
        "Predicted JPEG damage",
        "Actual JPEG damage",
        "Prediction − actual",
    )
    for (x, y), (values, color_map, low, high), heading in zip(panel_positions, panel_specs, headings):
        figure.text(x + 0.20, y + 0.405, heading, ha="center", va="bottom", fontsize=10, color="#202020")
        image_axis = figure.add_axes([x, y, 0.40, 0.40])
        rendered = image_axis.imshow(values, cmap=color_map, vmin=low, vmax=high, interpolation="nearest")
        image_axis.set_axis_off()
        color_axis = figure.add_axes([x + 0.405, y, 0.015, 0.40])
        colorbar = figure.colorbar(rendered, cax=color_axis)
        colorbar.ax.tick_params(labelsize=8, length=2, pad=2)
        colorbar.outline.set_linewidth(0.5)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170, facecolor="white")
    plt.close(figure)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise OSError(f"Comparison figure was not saved: {output_path}")
