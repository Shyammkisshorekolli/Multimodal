from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from pillow_heif import register_heif_opener
except ImportError:
    HEIF_FORMATS = set()
else:
    register_heif_opener()
    HEIF_FORMATS = {"HEIF", "HEIC"}


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from prevision.analysis import BLOCK_SIZE, measure_jpeg_damage
from prevision.learning import predict_image_from_bundle, regression_metrics
from prevision.visualization_clean import save_clean_prediction_actual_comparison


MODEL_PATH = ROOT / "models" / "trained_model.joblib"
QUALITY_CHOICES = (30, 50, 70, 90)
SUPPORTED_FORMATS = {
    "AVIF", "BMP", "CUR", "DCX", "DDS", "DIB", "GIF", "HEIF", "ICO", "IM",
    "JPEG", "JPEG2000", "MPO", "MSP", "PCD", "PCX", "PIXAR", "PNG", "PPM",
    "PSD", "QOI", "SGI", "SUN", "TGA", "TIFF", "WEBP", "XBM", "XPM",
} | HEIF_FORMATS
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 4_000_000


st.set_page_config(page_title="PRE-VISION", page_icon="🖼️", layout="wide")
st.title("PRE-VISION")
st.subheader("Predict JPEG damage before encoding")
st.write("Upload an image to estimate block-level luminance error at a selected JPEG quality.")
st.caption("Supports common raster formats including JPEG, PNG, GIF, BMP, TIFF, WebP, AVIF, JPEG 2000, ICO, PSD, PCX, PPM, and QOI. HEIC/HEIF requires pillow-heif. Uses the first frame/page; SVG, PDF, and camera RAW files are not supported.")
st.info("Uploaded images are processed by the server running this app. This app keeps no result files after analysis; download the result ZIP if you want a copy.")


@st.cache_resource(show_spinner="Loading trained PRE-VISION model…")
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file is missing: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def analyze_upload(filename: str, image_bytes: bytes, quality: int, bundle: dict) -> dict:
    if not image_bytes or len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Choose an image smaller than 20 MB.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.format not in SUPPORTED_FORMATS:
                supported = ", ".join(sorted(SUPPORTED_FORMATS))
                raise ValueError(f"This raster format is not supported. Supported formats: {supported}.")
            width, height = source.size
            if width * height > MAX_PIXELS:
                raise ValueError("Image dimensions exceed the 4-megapixel limit.")
            source.seek(0)
            frame = ImageOps.exif_transpose(source)
            if "A" in frame.getbands() or "transparency" in frame.info:
                rgba = frame.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                frame = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                frame = frame.convert("RGB")
            luminance = np.asarray(frame.convert("YCbCr"), dtype=np.float32)[:, :, 0]
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The selected file is not a readable image.") from error

    analyzed_height = luminance.shape[0] // BLOCK_SIZE * BLOCK_SIZE
    analyzed_width = luminance.shape[1] // BLOCK_SIZE * BLOCK_SIZE
    if analyzed_height < BLOCK_SIZE or analyzed_width < BLOCK_SIZE:
        raise ValueError("Image must be at least 8×8 pixels.")
    luminance = luminance[:analyzed_height, :analyzed_width]

    prediction, metadata = predict_image_from_bundle(luminance, quality, bundle)
    with tempfile.TemporaryDirectory(prefix="prevision_") as temporary:
        folder = Path(temporary)
        compressed_path = folder / "compressed.jpg"
        _, actual = measure_jpeg_damage(luminance, quality, compressed_path)
        figure_path = folder / "predicted_vs_actual.png"
        save_clean_prediction_actual_comparison(luminance, prediction, actual, figure_path, BLOCK_SIZE)
        metrics = regression_metrics(actual, prediction)
        record = {
            "input_image": Path(filename).name,
            "quality": quality,
            "model": metadata["model"],
            "analyzed_width": analyzed_width,
            "analyzed_height": analyzed_height,
            "cropped_right_pixels": width - analyzed_width,
            "cropped_bottom_pixels": height - analyzed_height,
            "block_count": int(actual.size),
            "actual_damage_measured_after_prediction": True,
            "prediction_uses_actual_damage": False,
            **metrics,
        }
        csv_buffer = io.StringIO(newline="")
        writer = csv.writer(csv_buffer)
        writer.writerow(("block_row", "block_column", "predicted_jpeg_mse", "actual_jpeg_mse", "signed_prediction_error"))
        for row in range(actual.shape[0]):
            for column in range(actual.shape[1]):
                writer.writerow((row, column, prediction[row, column], actual[row, column], prediction[row, column] - actual[row, column]))
        metrics_bytes = json.dumps(record, indent=2, allow_nan=False).encode("utf-8")
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
            output.writestr("metrics.json", metrics_bytes)
            output.writestr("block_predictions.csv", csv_buffer.getvalue())
            output.write(figure_path, "predicted_vs_actual.png")
            output.write(compressed_path, f"compressed_q{quality}.jpg")
        return {"record": record, "figure": figure_path.read_bytes(), "archive": archive.getvalue()}


uploaded = st.file_uploader("Choose an image", max_upload_size=20)
quality = st.select_slider("JPEG quality", options=QUALITY_CHOICES, value=50)

if uploaded is not None and st.button("Predict and compare", type="primary"):
    try:
        model_bundle = load_model()
        with st.spinner("Predicting damage, then measuring the local JPEG comparison…"):
            result = analyze_upload(uploaded.name, uploaded.getvalue(), quality, model_bundle)
        st.session_state["prevision_result"] = result
    except Exception as error:
        st.error(str(error))

result = st.session_state.get("prevision_result")
if result:
    record = result["record"]
    st.caption(f"{record['input_image']} · JPEG Q{record['quality']} · {record['model']} · {record['analyzed_width']}×{record['analyzed_height']} analyzed")
    columns = st.columns(4)
    values = (
        ("Predicted mean", record["predicted_mean"]),
        ("Measured mean", record["actual_mean"]),
        ("Spearman", record.get("spearman_rank_correlation")),
        ("MAE", record["mae"]),
    )
    for column, (label, value) in zip(columns, values):
        column.metric(label, "Undefined" if value is None else f"{value:.3f}")
    st.image(result["figure"], use_container_width=True, caption="Input · Predicted damage · Measured JPEG damage · Prediction − actual")
    st.download_button("Download results (ZIP)", result["archive"], file_name="prevision_results.zip", mime="application/zip")
    st.caption("Prediction is computed before JPEG encoding. Measured damage is shown only as a post-prediction comparison. MSE is not a human-perceived quality score.")
