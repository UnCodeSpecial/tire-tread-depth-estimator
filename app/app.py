"""
Tire Tread Depth Estimator — Gradio app (v7 5-fold ensemble)
-------------------------------------------------------------
Upload a photo of a tire's tread and the app estimates the remaining tread
depth in 32nds of an inch (the unit tire shops use).

How it works (same recipe as evaluate_v7.py, just wrapped in a UI):
  - Loads all 5 cross-validation fold models (EfficientNet-B0 regressors).
  - For each photo it builds 4 Test-Time-Augmentation views
    (original, horizontal flip, +10 deg, -10 deg).
  - Runs every view through every model -> 4 x 5 = 20 predictions, then averages.
    Ensembling cancels out the individual models' mistakes, so the combined
    estimate is steadier than any single model.

Honest accuracy (leakage-free 5-fold cross-validation): ~0.435 /32" mean
absolute error, exact whole-number match ~70% of the time.

Run locally:   python app.py
On Hugging Face Spaces this file is auto-detected and launched.
"""

import os
import glob

import torch
import torch.nn as nn
from torchvision import transforms, models
import torchvision.transforms.functional as TF
from PIL import Image
import gradio as gr
from huggingface_hub import hf_hub_download
from transformers import CLIPModel, CLIPProcessor

# Let the app also open iPhone HEIC files if someone uploads one.
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

# ---------------------------------------------------------------------------
# Config — must match training/eval (evaluate_v7.py)
# ---------------------------------------------------------------------------
APP_DIR       = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE      = 320
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
DEVICE        = torch.device("cpu")   # HF Spaces free tier is CPU; plenty for B0
DEPTH_MIN, DEPTH_MAX = 2, 10          # the label range the model was trained on

BASE_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def build_model():
    m = models.efficientnet_b0(weights=None)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_f, 1))
    return m


# ---------------------------------------------------------------------------
# Load the 5-fold ensemble once at startup.
# Weights live in a PRIVATE Hugging Face model repo so they aren't publicly
# downloadable. The Space fetches them at startup using a secret read token
# (set as the HF_TOKEN secret in the Space settings). For local development the
# code falls back to weight files sitting next to app.py if they're present.
# ---------------------------------------------------------------------------
N_FOLDS      = 5
WEIGHTS_REPO = "UnCodeSpecial/tire-tread-weights"   # private model repo
# Read the Space secret. Treat blank/whitespace as "not set" so we get a clear
# error instead of an empty 'Bearer ' header.
HF_TOKEN     = (os.environ.get("HF_TOKEN") or "").strip() or None
print(f"[startup] HF_TOKEN detected: {HF_TOKEN is not None} "
      f"(length {len(HF_TOKEN) if HF_TOKEN else 0})")


def weight_path(i):
    local = os.path.join(APP_DIR, f"tire_model_v7_fold{i}.pth")
    if os.path.exists(local):
        return local  # local dev: use the file next to app.py
    return hf_hub_download(                          # on the Space: download privately
        repo_id=WEIGHTS_REPO,
        filename=f"tire_model_v7_fold{i}.pth",
        token=HF_TOKEN,
    )


MODELS = []
for i in range(N_FOLDS):
    m = build_model()
    m.load_state_dict(torch.load(weight_path(i), map_location=DEVICE, weights_only=True))
    m.eval().to(DEVICE)
    MODELS.append(m)
print(f"Loaded {len(MODELS)} fold models.")

# ---------------------------------------------------------------------------
# Input gate — a zero-shot CLIP check that the upload is actually a tire tread.
# A regressor outputs *some* number for ANY image (a scenic road scored ~4/32"),
# so we screen the photo first and reject non-tires with guidance instead of
# returning a bogus reading.
# ---------------------------------------------------------------------------
CLIP_NAME = "openai/clip-vit-base-patch32"
clip_model = CLIPModel.from_pretrained(CLIP_NAME, use_safetensors=True).to(DEVICE).eval()
clip_processor = CLIPProcessor.from_pretrained(CLIP_NAME, use_fast=True)

TIRE_PROMPTS = [
    "a close-up photo of a tire tread",
    "a car tire with the tread facing the camera",
]
OTHER_PROMPTS = [
    "a landscape or outdoor scenery",
    "a road or street",
    "a person",
    "an animal",
    "a building or indoor room",
    "an everyday object",
    "the smooth lettered sidewall of a tire",
]
ALL_PROMPTS    = TIRE_PROMPTS + OTHER_PROMPTS
# Tuned on real data: actual tires score ~0.39-0.58, clear non-tires ~0.01-0.02.
# 0.15 sits in the gap with margin — leniently passes real tires (incl. mounted-
# wheel shots with lots of background) while rejecting obvious non-tires.
TIRE_THRESHOLD = 0.15
print(f"Loaded CLIP gate ({CLIP_NAME}).")


@torch.no_grad()
def tire_score(image):
    """Return the share of CLIP's probability mass on the 'tire tread' prompts."""
    inputs = clip_processor(text=ALL_PROMPTS, images=image,
                            return_tensors="pt", padding=True).to(DEVICE)
    probs = clip_model(**inputs).logits_per_image.softmax(dim=1)[0]
    return float(probs[:len(TIRE_PROMPTS)].sum())


def safety_note(depth):
    """Plain-language guidance based on the rounded depth."""
    if depth <= 2:
        return "⚠️ **At or below the legal minimum (2/32\").** Replace the tire now."
    if depth <= 4:
        return "🟠 **Worn.** Still legal, but plan to replace soon."
    return "🟢 **Adequate tread remaining.**"


@torch.no_grad()
def predict(image):
    if image is None:
        return "Please upload a photo of a tire's tread."

    img = image.convert("RGB")

    # --- gate: is this actually a tire tread? ---
    score = tire_score(img)
    if score < TIRE_THRESHOLD:
        return (
            f"## 🤔 That doesn't look like a tire tread\n\n"
            f"*(tire-tread confidence: {score:.0%})*\n\n"
            f"This tool estimates depth from a **close-up of a tire's tread** — the "
            f"grooved surface. Please upload a photo where the tread faces the camera "
            f"and fills most of the frame. See **Tips for an accurate reading** below. ☟"
        )

    # 4 TTA views
    views = torch.stack([
        BASE_TF(img),
        BASE_TF(TF.hflip(img)),
        BASE_TF(TF.rotate(img,  10)),
        BASE_TF(TF.rotate(img, -10)),
    ]).to(DEVICE)

    # every view through every model -> 20 predictions
    preds = []
    for m in MODELS:
        preds.extend(m(views).squeeze(1).tolist())
    preds_t = torch.tensor(preds)

    mean = float(preds_t.mean())
    std  = float(preds_t.std())
    mean_c = max(DEPTH_MIN, min(DEPTH_MAX, mean))   # keep within trained range
    rounded = int(round(mean_c))

    # "likely range" = the two whole numbers bracketing the estimate
    lo = max(DEPTH_MIN, int(mean_c))
    hi = min(DEPTH_MAX, lo + 1)
    band = f"{lo}/32\"" if lo == hi else f"{lo}–{hi}/32\""

    # turn model agreement (std) into a friendly confidence word
    if std < 0.35:
        confidence = "High"
    elif std < 0.7:
        confidence = "Medium"
    else:
        confidence = "Low"

    return (
        f"## Estimated tread depth: **{rounded}/32\"**\n\n"
        f"- Raw model estimate: **{mean_c:.1f}/32\"**\n"
        f"- Likely range: **{band}**\n"
        f"- Confidence: **{confidence}** (model agreement ±{std:.2f})\n"
        f"- Tire-photo match: **{score:.0%}**\n\n"
        f"{safety_note(rounded)}\n\n"
        f"---\n"
        f"*Estimate from a 5-model ensemble (~0.43/32\" average error). This is an "
        f"AI estimate for reference only — not a legal safety inspection. For a "
        f"definitive reading, use a tread-depth gauge or see a professional.*"
    )


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def guide_image(prefix):
    """Return a do/don't guide image from guide/ if present (e.g. guide/good*.png)."""
    hits = sorted(glob.glob(os.path.join(APP_DIR, "guide", prefix + "*")))
    return hits[0] if hits else None

GOOD_IMG = guide_image("good")
BAD_IMG  = guide_image("bad")

DESCRIPTION = (
    "Upload a clear, close-up photo of a tire's tread (grooves facing the camera). "
    "The model estimates remaining tread depth in 32nds of an inch using an "
    "EfficientNet-B0 5-fold cross-validated ensemble trained on 730 labelled tires. "
    "**Read the tips below for an accurate reading.**"
)

TIPS_MD = """
## 📸 Tips for an accurate reading

The model learned from **close-ups of a tire's tread facing the camera**, so the
closer your photo matches that, the more accurate the estimate.

**Do**
- ✅ Get **close** so the tread fills most of the frame.
- ✅ Shoot **straight on** — lens square to the tread, not at a steep angle.
- ✅ Use **even lighting** (daylight is great); avoid deep shadow and glare.
- ✅ Brush off big stones / chunks of mud if it's easy.

**Avoid**
- ❌ The **sidewall** (the flat lettered side) — the model needs the *tread*.
- ❌ **Far-away** shots where the tire is small in the frame.
- ❌ **Blurry** or heavily angled photos.

## ⚠️ A note on accuracy
Best results come from a tire **off the car** (or a low, straight-on shot of the
tread). If the **wheel is still on the car**, you can still get a usable reading by
crouching and shooting the tread head-on — but expect **lower accuracy** than a
clean tread close-up. This is an **AI estimate for reference only**, not a legal
safety inspection — for a definitive reading use a tread-depth gauge or see a pro.
"""

with gr.Blocks(title="Tire Tread Depth Estimator") as demo:
    gr.Markdown("# 🛞 Tire Tread Depth Estimator")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Tire tread photo")
            with gr.Row():
                btn = gr.Button("Estimate tread depth", variant="primary")
                clear_btn = gr.ClearButton(value="Clear")
        out = gr.Markdown()
    clear_btn.add([inp, out])
    # Show an instant, bright "estimating" message, then run the model and replace it.
    LOADING_HTML = (
        "<div style='text-align:center; font-size:2em; font-weight:800; "
        "color:#34d399; padding:28px 0;'>⏳ Estimating tread depth…</div>"
    )
    btn.click(
        lambda: LOADING_HTML,
        outputs=out,
        show_progress="hidden",
    ).then(
        predict, inputs=inp, outputs=out,
        show_progress="hidden",
    )

    # Visual do/don't guide (shown only if the guide images are present)
    if GOOD_IMG or BAD_IMG:
        gr.Markdown("## 📸 Good vs. bad photos")
        with gr.Row():
            if GOOD_IMG:
                with gr.Column():
                    gr.Image(value=GOOD_IMG, interactive=False, show_label=False)
                    gr.Markdown("✅ **Good** — tread facing the camera, filling the frame.")
            if BAD_IMG:
                with gr.Column():
                    gr.Image(value=BAD_IMG, interactive=False, show_label=False)
                    gr.Markdown("❌ **Bad** — angled / sidewall view; the tread isn't facing the camera.")

    gr.Markdown(TIPS_MD)

if __name__ == "__main__":
    demo.launch()
