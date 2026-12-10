# SurfaceGuard AI - steel surface defect segmentation

Live app: https://surfaceguard-ai-model-demo.streamlit.app/

Upload an 800 x 128 grayscale image of a steel strip and press **Inspect strip**. The app marks four
types of surface defects (defect_a to defect_d) on the image and shows how sure the model is for each one.

This is the deployment of my IITM BS "Introduction to Deep Learning and Generative AI" project
(Kaggle competition SurfaceGuard AI).

## Model

- SegFormer-B3 (transformer encoder MiT-B3 + MLP decoder), started from Cityscapes weights and fine-tuned on
  11,393 steel images. 47.2M parameters.
- Output: 5-class softmax mask (background + 4 defects) and a presence head (is each defect in the image).
- Validation score 0.7692, Kaggle score 0.71490. It is my best single model; my final Kaggle submission was an
  ensemble of 6 models (0.73266), which is too slow for a free CPU server.
- Prediction: average of the normal and flipped image, then per-class pixel threshold, presence threshold and
  minimum area.

## Files

- `app.py` - Streamlit page and prediction code
- `model.py` - builds SegFormer-B3 (no download, weights come from `weights.pt`)
- `weights.pt` - trained weights (189 MB, stored with Git LFS)
- `requirements.txt` - CPU torch, Streamlit, segmentation-models-pytorch
- `.streamlit/config.toml` - page colours

## Run locally

```bash
git lfs install
git clone https://github.com/24f2001589/surfaceguard-ai-model-demo.git
cd surfaceguard-ai-model-demo
uv venv --python 3.12
uv pip install -r requirements.txt
uv run --no-project streamlit run app.py
```

Hosted on Streamlit Community Cloud (CPU, Python 3.12).
