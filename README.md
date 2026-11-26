# PRE-VISION Streamlit deployment

This directory is a minimal, self-contained deployment bundle. It includes the existing trained Random Forest model (about 300 MB) and the source modules needed for inference. It does not include image datasets or previous experiment outputs.

## Run locally

From this directory, run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open the local URL printed in the terminal. Keep the terminal open while using the app.

## Deploy on Streamlit Community Cloud

Community Cloud deploys from a GitHub repository. The model is larger than GitHub's ordinary per-file limit, so this bundle marks it for Git LFS. Install Git LFS, then from this directory:

```powershell
git lfs install
git init
git add .gitattributes README.md requirements.txt streamlit_app.py src models
git commit -m "Add PRE-VISION Streamlit app"
```

Create an empty GitHub repository, then push using the repository URL GitHub provides:

```powershell
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Then sign in at `https://share.streamlit.io`, choose **Create app**, select the repository, branch `main`, and entrypoint `streamlit_app.py`. In **Advanced settings**, select Python 3.12. After deployment finishes, use the `*.streamlit.app` address as the public app link.

The repo contains the trained model and project inference code. Use a private repository if you do not want the model/code publicly accessible, and grant Streamlit Community Cloud access to that private repo. Community Cloud supports Git LFS files.

## Image handling

The app accepts common raster formats including JPEG, PNG, GIF, BMP, TIFF, WebP, AVIF, JPEG 2000, ICO, PSD, PCX, PPM, QOI, and related pixel-image formats, up to 20 MB with no megapixel-count limit. HEIC/HEIF is enabled by `pillow-heif`. SVG, PDF, camera RAW, and arbitrary non-image files are not accepted. For animated or multi-page images, the first frame/page is used; EXIF orientation is applied and transparent pixels are composited over white. Dimensions below 8×8 are rejected; incomplete edge blocks are cropped. Predictions are generated before JPEG encoding. The app then measures the encoded image for an actual-damage comparison. During analysis it uses temporary files and removes them afterward; a ZIP with the plot, metrics, block CSV, and compressed JPEG is offered for download. On Community Cloud, uploaded image data is processed on the remote app server, not only on the user's computer.
