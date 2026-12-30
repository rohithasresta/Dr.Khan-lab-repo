"""TISSUE version of train.py: same U-Net and loss, trained on tissue_data/ (made by tissue_prep.py).
Holds out one WHOLE ANIMAL per group (not just one image), so fields from the same animal never sit in both sets.
Usage: python train_tissue.py   -> model_tissue.pt, results_tissue/
"""
import os, sys, random, csv, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from foci import *

EPOCHS = int(os.environ.get("EPOCHS", 60)); PATCH = 192; BATCH = 8; STEPS = 40  # steps per epoch
random.seed(0); np.random.seed(0); torch.manual_seed(0)
dev = device(); print("device:", dev)
items = load_dataset("tissue_data", "edits_tissue")
# hold out whole images (never crops of the same image), ~20% per group
groups = {}
for it in items: groups.setdefault(it["name"][:4], []).append(it)   # control / conv / flash
animal = lambda it: it["name"].split("_")[1].split("-")[0]
val = [it for g in groups.values() for it in g if animal(it) == sorted({animal(i) for i in g})[-1]]
val_names = {it["name"] for it in val}
train = [it for it in items if it["name"] not in val_names]
print(f"{len(train)} train images, {len(val)} held-out images")

def sample():
    it = random.choice(train)
    H, W = it["nuc"].shape
    y, x = random.randint(0, H - PATCH), random.randint(0, W - PATCH)
    xs = it["x"][:, y:y + PATCH, x:x + PATCH].copy()
    t = np.stack([it["nuc"][y:y + PATCH, x:x + PATCH], it["heat"][y:y + PATCH, x:x + PATCH]])
    k = random.randint(0, 3); xs, t = np.rot90(xs, k, (1, 2)), np.rot90(t, k, (1, 2))
    if random.random() < .5: xs, t = xs[:, :, ::-1], t[:, :, ::-1]
    xs = np.clip(xs * random.uniform(.8, 1.2) + random.uniform(-.05, .05), 0, 1)  # brightness jitter
    return np.ascontiguousarray(xs), np.ascontiguousarray(t)

def loss_fn(out, t):
    nuc = F.binary_cross_entropy_with_logits(out[:, 0], t[:, 0])
    p = torch.sigmoid(out[:, 0]); inter = (p * t[:, 0]).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + t[:, 0].sum() + 1)
    w = 1 + 20 * t[:, 1]                                   # foci are rare: up-weight the dots
    foc = (w * (torch.sigmoid(out[:, 1]) - t[:, 1]) ** 2).mean()
    return nuc + dice + 10 * foc

model = UNet().to(dev)
opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EPOCHS * STEPS)

def evaluate():
    tp = fp = fn = 0; rows = []
    for it in val:
        n, f = predict(model, it["x"], dev); pred = count_foci(n, f)
        a, b, c = match(pred, it["pts"]); tp += a; fp += b; fn += c
        rows.append((it["name"], len(it["pts"]), len(pred)))
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return P, R, 2 * P * R / max(P + R, 1e-9), rows

best = -1
for ep in range(EPOCHS):
    model.train(); tot = 0
    for _ in range(STEPS):
        b = [sample() for _ in range(BATCH)]
        x = torch.from_numpy(np.stack([i[0] for i in b])).to(dev); t = torch.from_numpy(np.stack([i[1] for i in b])).to(dev)
        opt.zero_grad(); l = loss_fn(model(x), t); l.backward(); opt.step(); sched.step(); tot += l.item()
    if ep % 5 == 4 or ep == EPOCHS - 1:
        P, R, F1, _ = evaluate(); print(f"epoch {ep+1:3d} loss {tot/STEPS:.4f}  held-out P {P:.2f} R {R:.2f} F1 {F1:.2f}")
        if F1 > best: best = F1; torch.save(model.state_dict(), "model_tissue.pt")

model.load_state_dict(torch.load("model_tissue.pt", map_location=dev))
P, R, F1, rows = evaluate()
os.makedirs("results_tissue", exist_ok=True)
with open("results_tissue/heldout_counts.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image", "label_count", "model_count"]); w.writerows(rows)
r = np.corrcoef([a[1] for a in rows], [a[2] for a in rows])[0, 1] if len(rows) > 2 else float("nan")
print(f"\nBEST held-out: precision {P:.2f} recall {R:.2f} F1 {F1:.2f}; per-image count correlation r={r:.2f}")
print("Note: 'labels' are the script's detections plus any edits you made, not ground truth.")
