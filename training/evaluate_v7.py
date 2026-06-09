"""
Tire Tread Depth Regression - Honest Evaluation (v7)
-----------------------------------------------------
Same out-of-fold + TTA scoring as evaluate_v6.py, pointed at the v7 fold models.
Each image is scored by the ONE fold model that never trained on it, so the
per-class numbers are leakage-free. Compare Overall MAE against v6's 0.4933.

Run after train_v7.py has produced the fold checkpoints + v7_folds.json:
    python evaluate_v7.py
"""

import os
import json
import math

import torch
import torch.nn as nn
from torchvision import transforms, models
import torchvision.transforms.functional as TF
from PIL import Image

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE      = 320
N_FOLDS       = 5
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


def label_from_path(path):
    folder = os.path.basename(os.path.dirname(path))
    return int(float(folder.replace("-32", "").strip()))


def tta_predict(model, path):
    img = Image.open(path).convert("RGB")
    views = torch.stack([
        BASE_TF(img),
        BASE_TF(TF.hflip(img)),
        BASE_TF(TF.rotate(img,  10)),
        BASE_TF(TF.rotate(img, -10)),
    ]).to(DEVICE)
    with torch.no_grad():
        return model(views).squeeze(1).mean().item()


def main():
    folds_file = os.path.join(SCRIPT_DIR, "v7_folds.json")
    if not os.path.exists(folds_file):
        raise RuntimeError("v7_folds.json not found — run train_v7.py first.")
    with open(folds_file) as f:
        fold_record = json.load(f)

    class_err = {}; class_sq = {}; class_n = {}; class_hit = {}

    for i in range(N_FOLDS):
        ckpt = os.path.join(SCRIPT_DIR, f"tire_model_v7_fold{i}.pth")
        model = build_model()
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval().to(DEVICE)

        paths = fold_record[str(i)]
        print(f"Fold {i}: scoring {len(paths)} held-out images...")
        for path in paths:
            if not os.path.exists(path):
                continue
            actual = label_from_path(path)
            pred = tta_predict(model, path)
            err = abs(pred - actual)
            class_err[actual] = class_err.get(actual, 0.0) + err
            class_sq[actual]  = class_sq.get(actual, 0.0) + err ** 2
            class_n[actual]   = class_n.get(actual, 0) + 1
            class_hit[actual] = class_hit.get(actual, 0) + (round(pred) == actual)

    print(f"\n{'Depth':<10}{'Images':>8}{'Avg MAE':>10}{'RMSE':>9}{'Exact%':>9}")
    print("-" * 46)
    for d in sorted(class_n):
        n = class_n[d]
        mae = class_err[d] / n
        rmse = math.sqrt(class_sq[d] / n)
        pct = 100 * class_hit[d] / n
        print(f"{d}/32\"{n:>9}{mae:>10.4f}{rmse:>9.4f}{pct:>8.1f}%")

    N = sum(class_n.values())
    mae = sum(class_err.values()) / N
    rmse = math.sqrt(sum(class_sq.values()) / N)
    pct = 100 * sum(class_hit.values()) / N
    print("-" * 46)
    print(f"{'Overall':<10}{N:>8}{mae:>10.4f}{rmse:>9.4f}{pct:>8.1f}%")
    print("\n  Out-of-fold (leakage-free). Compare Overall MAE vs v6's 0.4933,")
    print("  and exact% vs v6's 63.7%.")


if __name__ == "__main__":
    main()
