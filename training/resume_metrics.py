"""
Resume metrics — honest, leakage-free numbers for the tire-tread project.

Baseline (v2): tire_model_v2.pth evaluated ONLY on its held-out validation set
               (the seed-42 80/20 split it never trained on) at 224px + TTA.
Final  (v7):   the 5 cross-validation fold models, each scoring the 20% it never
               saw (out-of-fold), at 320px + TTA.

Both numbers are leakage-free. Prints exact-match %, within-one-step %, MAE,
RMSE, and R^2 for each, plus the improvement.
"""
import os, math, json, random
from collections import defaultdict, Counter
import torch, torch.nn as nn
from torchvision import transforms, models
import torchvision.transforms.functional as TF
from PIL import Image

SD = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(SD, "jpeg_images")
MEAN, STD = [0.485,0.456,0.406], [0.229,0.224,0.225]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXTS = {".jpg",".jpeg",".png"}

def load_samples():
    s=[]
    for f in os.listdir(DATA):
        p=os.path.join(DATA,f)
        if not os.path.isdir(p): continue
        try: lbl=float(f.replace("-32","").strip())
        except ValueError: continue
        for fn in os.listdir(p):
            if os.path.splitext(fn)[1].lower() in EXTS:
                s.append((os.path.join(p,fn),lbl))
    return s

def v2_val_split(samples, val_ratio=0.2, seed=42):
    """Reproduce train_v2's stratified split to recover v2's held-out val set."""
    rng=random.Random(seed); by=defaultdict(list)
    for x in samples: by[int(x[1])].append(x)
    val=[]
    for cl in by.values():
        rng.shuffle(cl); n=max(1,int(len(cl)*val_ratio)); val+=cl[:n]
    return val

def build():
    m=models.efficientnet_b0(weights=None)
    inf=m.classifier[1].in_features
    m.classifier=nn.Sequential(nn.Dropout(0.3),nn.Linear(inf,1))
    return m

def tf_for(size):
    return transforms.Compose([transforms.Resize((size,size)),
        transforms.ToTensor(), transforms.Normalize(MEAN,STD)])

def tta_pred(modlist, path, size):
    t=tf_for(size); img=Image.open(path).convert("RGB")
    views=torch.stack([t(img),t(TF.hflip(img)),t(TF.rotate(img,10)),t(TF.rotate(img,-10))]).to(DEV)
    ps=[]
    with torch.no_grad():
        for m in modlist: ps.extend(m(views).squeeze(1).tolist())
    return sum(ps)/len(ps)

def metrics(preds, trues):
    n=len(trues)
    exact=sum(round(p)==t for p,t in zip(preds,trues))/n
    within=sum(abs(round(p)-t)<=1 for p,t in zip(preds,trues))/n
    mae=sum(abs(p-t) for p,t in zip(preds,trues))/n
    rmse=math.sqrt(sum((p-t)**2 for p,t in zip(preds,trues))/n)
    mt=sum(trues)/n
    ss_res=sum((t-p)**2 for p,t in zip(preds,trues))
    ss_tot=sum((t-mt)**2 for t in trues)
    r2=1-ss_res/ss_tot if ss_tot else float("nan")
    return dict(n=n,exact=exact,within=within,mae=mae,rmse=rmse,r2=r2)

def show(name, m):
    print(f"\n{name}  (n={m['n']})")
    print(f"  Exact-match accuracy : {m['exact']*100:5.1f}%")
    print(f"  Within one step (±1) : {m['within']*100:5.1f}%")
    print(f"  MAE  (1/32\")         : {m['mae']:.3f}")
    print(f"  RMSE (1/32\")         : {m['rmse']:.3f}")
    print(f"  R^2                  : {m['r2']:.3f}")

def main():
    samples=load_samples()
    print(f"Dataset: {len(samples)} images, {len(set(int(s[1]) for s in samples))} depth classes")

    # ---- Baseline v2 (held-out val only) ----
    v2p=os.path.join(SD,"tire_model_v2.pth")
    val=v2_val_split(samples)
    m=build(); m.load_state_dict(torch.load(v2p,map_location=DEV,weights_only=True)); m.eval().to(DEV)
    preds=[tta_pred([m],p,224) for p,_ in val]; trues=[t for _,t in val]
    v2m=metrics(preds,trues)

    # ---- Final v7 (out-of-fold ensemble) ----
    folds=json.load(open(os.path.join(SD,"v7_folds.json")))
    preds=[]; trues=[]
    for i in range(5):
        mm=build(); mm.load_state_dict(torch.load(os.path.join(SD,f"tire_model_v7_fold{i}.pth"),
                    map_location=DEV,weights_only=True)); mm.eval().to(DEV)
        for path in folds[str(i)]:
            if not os.path.exists(path): continue
            true=int(float(os.path.basename(os.path.dirname(path)).replace("-32","")))
            preds.append(tta_pred([mm],path,320)); trues.append(true)
    v7m=metrics(preds,trues)

    print("\n"+"="*50)
    show("BASELINE  (v2, held-out val, 224px)", v2m)
    show("FINAL     (v7, 5-fold out-of-fold, 320px ensemble)", v7m)
    print("\n"+"-"*50)
    print("IMPROVEMENT (final vs baseline):")
    print(f"  Exact-match : {v2m['exact']*100:.1f}% -> {v7m['exact']*100:.1f}%")
    print(f"  Within ±1   : {v2m['within']*100:.1f}% -> {v7m['within']*100:.1f}%")
    print(f"  MAE         : {v2m['mae']:.3f} -> {v7m['mae']:.3f}  ({(1-v7m['mae']/v2m['mae'])*100:.0f}% lower)")
    print(f"  R^2         : {v2m['r2']:.3f} -> {v7m['r2']:.3f}")

if __name__=="__main__":
    main()
