# 🛞 Tire Tread Depth Estimator

Estimate a tire's remaining tread depth — in 32nds of an inch — from a single photo, using a fine-tuned **EfficientNet-B0** regression ensemble.

**▶️ Live demo:** https://huggingface.co/spaces/UnCodeSpecial/tire-tread-depth

---

## What it does

Upload a close-up photo of a tire's tread and the model predicts the remaining depth (2/32" – 10/32", the unit used in vehicle safety inspections). A CLIP-based input gate rejects non-tire photos, and each prediction averages **5 cross-validation models** over **4 test-time-augmentation views** for a stable estimate.

| ✅ Good photo | ❌ Bad photo |
|:---:|:---:|
| ![good](app/guide/good.png) | ![bad](app/guide/bad.png) |
| Tread facing the camera, filling the frame | Angled / sidewall view |

## Results (honest, leakage-free)

Measured with **5-fold cross-validation** — every image scored by a model that never trained on it:

| Metric | Baseline | Final ensemble |
|--------|:---:|:---:|
| Exact-match accuracy | 37.8% | **70.4%** |
| Within one step (±1/32") | 89.5% | **95.9%** |
| MAE (1/32") | 0.730 | **0.431** |
| RMSE (1/32") | 0.893 | **0.646** |
| R² | 0.807 | **0.900** |

> **A note on the numbers:** an earlier evaluation showed ~90% "accuracy," but that score included images the model had trained on — data leakage. Rebuilding the evaluation with leakage-free 5-fold cross-validation gave the trustworthy **~70%** above. The honest number is the one reported here.

## Approach

- **Transfer learning** — EfficientNet-B0 (ImageNet-pretrained) fine-tuned as a single-output regressor.
- **Small-data discipline** — only 730 images across 9 imbalanced classes, so: minimal augmentation (flip, mild rotation, light color jitter), a weighted sampler for rare depths, and ImageNet normalization.
- **Training** — head warm-up → full fine-tune with **cosine warm restarts** and an **exponential moving average (EMA)** of the weights.
- **Honest evaluation** — stratified **5-fold cross-validation**, out-of-fold scoring, **test-time augmentation**.
- **Deployment** — a **5-model ensemble** served with Gradio on Hugging Face Spaces, fronted by a **CLIP zero-shot "is this a tire?" gate** so non-tire uploads are rejected instead of returning a meaningless number.

## Tech stack

PyTorch · torchvision · EfficientNet-B0 · Hugging Face Transformers (CLIP) · Gradio · Hugging Face Spaces

## Repository structure

```
app/                   # the deployed Gradio app (mirrors the live Space)
  app.py               #   ensemble inference + CLIP input gate + UI
  requirements.txt
  guide/               #   good/bad photo examples shown in the UI
training/
  train_v7.py          # 5-fold CV training (EfficientNet-B0 + EMA + cosine restarts)
  evaluate_v7.py       # leakage-free out-of-fold evaluation
  resume_metrics.py    # baseline-vs-final metric comparison
  convert_heic.py      # one-time HEIC -> JPEG dataset conversion
```

## Data & weights (intentionally not included)

- **Model weights are private.** They are not committed here; the live app loads them at runtime from a private model repository. The public demo works, but the trained weights are not redistributed.
- **The training dataset is private** (proprietary tire photos) and is not included.

This repository is the **code and methodology** — try the model itself via the live demo above.

## Running it

With the (private) fold checkpoints and a `jpeg_images/<depth>-32/` dataset in place:

```bash
pip install -r app/requirements.txt
python training/train_v7.py      # train the 5 cross-validation folds
python training/evaluate_v7.py   # honest out-of-fold metrics
python app/app.py                # launch the web app locally
```

## License

Released under **CC BY-NC 4.0** — free to use and adapt **with attribution, for non-commercial purposes**. See [LICENSE](LICENSE).
