"""
Tire Tread Depth Regression - Training Script (v7)
---------------------------------------------------
v6 gave us our first TRUSTWORTHY number: 0.488 +/- 0.051 /32" (5-fold CV).
But the v6 logs showed every fold was STILL IMPROVING at the final epoch 90 —
the model never plateaued. Cause: EMA_DECAY=0.999 has a ~20-epoch lag on this
tiny dataset (~49 steps/epoch), so a quarter of each run was just the weight
average crawling up from a bad start, and we hit the epoch wall mid-descent.
The v6 models were undertrained.

v7 changes ONE thing conceptually — let it converge — via two coupled knobs:
  - EMA_DECAY 0.999 -> 0.997  (catch-up ~7 epochs instead of ~20)
  - EPOCHS_FINE 90 -> 130     (room for the val curve to actually flatten)
Everything else (5-fold CV, 320px, weighted sampler, cosine warm restarts,
patience=25 early stop) is IDENTICAL to v6 on purpose, so the v7-vs-v6
comparison is clean: if the number moves, it's because of convergence.

Outputs:
  - tire_model_v7_fold0.pth ... fold4.pth
  - v7_folds.json
  - prints the honest cross-validated MAE; compare against v6's 0.488.

Run from the "Tire Tread Depth" folder (tire-tread conda env):
    python train_v7.py
"""

import os
import sys
import json
import random
from collections import Counter, defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH  = os.path.join(SCRIPT_DIR, "jpeg_images")

N_FOLDS       = 5
IMG_SIZE      = 320
BATCH_SIZE    = 12       # drop to 8 if you OOM
EPOCHS_HEAD   = 8        # Phase 1: warm up the regression head (backbone frozen)
EPOCHS_FINE   = 130      # v7: was 90 — give the val curve room to plateau
LR_HEAD       = 1e-3
LR_FINE       = 1e-4
WEIGHT_DECAY  = 1e-4
PATIENCE      = 25       # early-stop a fold once EMA val loss flattens
EMA_DECAY     = 0.997    # v7: was 0.999 — average catches up in ~7 epochs now
RESTART_T0    = 30       # cosine LR restarts at epochs 30, 60, 90, 120
SEED          = 42

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}  |  image size: {IMG_SIZE}  |  folds: {N_FOLDS}  |  ema: {EMA_DECAY}")

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

VALID_EXTS = {".jpg", ".jpeg", ".png"}

# ---------------------------------------------------------------------------
# Data loading  (identical to v6 — same SEED => same folds for fair comparison)
# ---------------------------------------------------------------------------
def load_samples(dataset_path):
    samples = []
    for folder in os.listdir(dataset_path):
        folder_path = os.path.join(dataset_path, folder)
        if not os.path.isdir(folder_path):
            continue
        try:
            label = float(folder.replace("-32", "").strip())
        except ValueError:
            continue
        for filename in os.listdir(folder_path):
            if os.path.splitext(filename)[1].lower() in VALID_EXTS:
                samples.append((os.path.join(folder_path, filename), label))
    return samples


def stratified_kfold(samples, n_folds=5, seed=42):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for s in samples:
        by_class[int(s[1])].append(s)
    folds = [[] for _ in range(n_folds)]
    for cls_list in by_class.values():
        rng.shuffle(cls_list)
        for i, item in enumerate(cls_list):
            folds[i % n_folds].append(item)
    return folds


class TireDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), torch.tensor(label, dtype=torch.float32)


train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ---------------------------------------------------------------------------
# EMA — slow running average of the weights
# ---------------------------------------------------------------------------
class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)


def build_model():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, 1))
    return m.to(DEVICE)


criterion = nn.MSELoss()


def run_epoch(model, loader, optimizer, scheduler, training, label, ema=None):
    model.train() if training else model.eval()
    total_loss = total_mae = 0.0
    n_batches = len(loader)
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for i, (images, labels) in enumerate(loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad()
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if ema is not None:
                    ema.update(model)
            total_loss += loss.item()
            total_mae += (outputs - labels).abs().mean().item()
            pct = (i + 1) / n_batches
            bar = "#" * int(pct * 30)
            phase = "train" if training else "val  "
            sys.stdout.write(f"\r  {label} {phase} [{bar:<30}] {i+1}/{n_batches} "
                             f"loss={total_loss/(i+1):.4f}")
            sys.stdout.flush()
    sys.stdout.write("\r" + " " * 78 + "\r")
    sys.stdout.flush()
    return total_loss / len(loader), total_mae / len(loader)


def train_one_fold(fold_idx, train_samples, val_samples):
    print("\n" + "=" * 60)
    print(f"FOLD {fold_idx}  |  train {len(train_samples)}  val {len(val_samples)}")
    print("=" * 60)

    train_ds = TireDataset(train_samples, train_tf)
    val_ds   = TireDataset(val_samples,   val_tf)

    freq = Counter(int(s[1]) for s in train_samples)
    wts  = [1.0 / freq[int(s[1])] for s in train_samples]
    sampler = WeightedRandomSampler(wts, num_samples=len(train_samples), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,  num_workers=0)

    model = build_model()
    save_path = os.path.join(SCRIPT_DIR, f"tire_model_v7_fold{fold_idx}.pth")

    # ---- Phase 1: head warm-up (backbone frozen) ----
    for p in model.features.parameters():
        p.requires_grad = False
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                 lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR_HEAD, steps_per_epoch=len(train_loader), epochs=EPOCHS_HEAD)
    for e in range(EPOCHS_HEAD):
        lbl = f"[F{fold_idx} P1 {e+1:2d}/{EPOCHS_HEAD}]"
        run_epoch(model, train_loader, optimizer, scheduler, True, lbl)
        scheduler.step()

    # ---- Phase 2: full fine-tune with EMA + cosine warm restarts ----
    for p in model.features.parameters():
        p.requires_grad = True
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_FINE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=RESTART_T0, T_mult=1, eta_min=LR_FINE / 20)
    ema = EMA(model, EMA_DECAY)

    best_val_loss = float("inf")
    best_val_mae  = float("inf")
    patience = 0
    eval_model = build_model()

    for e in range(EPOCHS_FINE):
        lbl = f"[F{fold_idx} P2 {e+1:2d}/{EPOCHS_FINE}]"
        tr_loss, _ = run_epoch(model, train_loader, optimizer, scheduler, True, lbl, ema=ema)
        scheduler.step()

        ema.copy_to(eval_model)
        val_loss, val_mae = run_epoch(eval_model, val_loader, None, None, False, lbl)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss, best_val_mae = val_loss, val_mae
            torch.save(eval_model.state_dict(), save_path)
            patience = 0
            marker = " <- saved"
        else:
            patience += 1
        print(f"[F{fold_idx} P2 {e+1:3d}/{EPOCHS_FINE}]  train {tr_loss:.4f}  "
              f"val {val_loss:.4f}  mae {val_mae:.3f}{marker}")
        if patience >= PATIENCE:
            print(f"  early stop (no val improvement for {PATIENCE} epochs)")
            break

    print(f"FOLD {fold_idx} best: val loss {best_val_loss:.4f}  val MAE {best_val_mae:.3f}")
    return best_val_mae


def main():
    if not os.path.isdir(DATASET_PATH):
        raise RuntimeError(f"JPEG folder not found: {DATASET_PATH}\nRun convert_heic.py first.")

    all_samples = load_samples(DATASET_PATH)
    print(f"\nImages found: {len(all_samples)}")
    counts = Counter(int(s[1]) for s in all_samples)
    for d in sorted(counts):
        print(f"  {d}/32\": {counts[d]} images")

    folds = stratified_kfold(all_samples, N_FOLDS, SEED)
    fold_record = {str(i): [p for p, _ in folds[i]] for i in range(N_FOLDS)}
    with open(os.path.join(SCRIPT_DIR, "v7_folds.json"), "w") as f:
        json.dump(fold_record, f, indent=2)

    fold_maes = []
    for i in range(N_FOLDS):
        val_samples = folds[i]
        train_samples = [s for j in range(N_FOLDS) if j != i for s in folds[j]]
        fold_maes.append(train_one_fold(i, train_samples, val_samples))

    mean_mae = sum(fold_maes) / len(fold_maes)
    std = (sum((m - mean_mae) ** 2 for m in fold_maes) / len(fold_maes)) ** 0.5

    print("\n" + "#" * 60)
    print("CROSS-VALIDATED RESULT (the honest number)")
    print("#" * 60)
    for i, m in enumerate(fold_maes):
        print(f"  fold {i}: val MAE {m:.3f}")
    print(f"\n  v7 MAE = {mean_mae:.3f} +/- {std:.3f} /32\"")
    print(f"  (v6 was 0.488 +/- 0.051 — same folds, so this is a clean comparison)")
    print("\nRun evaluate_v7.py for the full per-class out-of-fold breakdown.")


if __name__ == "__main__":
    main()
