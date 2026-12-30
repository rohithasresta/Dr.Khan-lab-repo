"""Fine-tune the U-Net on your hand counts (train-role images) and score it on the hand-counted test images.
Needs: handcounts/ with Fiji files, count_key.csv, model.pt (from train.py). Test-role images are never trained on.
Usage: python handcount_finetune.py          (EPOCHS=25 by default; writes model_hand.pt)
"""
import os, sys, random, csv, numpy as np, torch, torch.nn.functional as F
from foci import *
from handcount_eval import load_folder, match, prf, TOL
EPOCHS = int(os.environ.get("EPOCHS", 25)); PATCH = 192; BATCH = 8; STEPS = 40
random.seed(0); np.random.seed(0); torch.manual_seed(0)
dev = device(); key = {r["code"]: r for r in csv.DictReader(open("count_key.csv"))}
hand = {key[c]["name"]: p for c, p in load_folder("handcounts").items()}
items = load_dataset()
test_names = {r["name"] for r in key.values() if r["role"] == "test"}
for it in items:                                    # hand labels replace script labels where we have them
    if it["name"] in hand and it["name"] not in test_names:
        it["pts"] = hand[it["name"]]; it["heat"] = heatmap(it["nuc"].shape, it["pts"]); it["hand"] = True
heldout = [it for it in items if it["name"] in test_names and it["name"] in hand]
train = [it for it in items if it["name"] not in test_names]
hand_train = [it for it in train if it.get("hand")]
print(f"{len(train)} train images ({len(hand_train)} hand-labelled), {len(heldout)} hand-counted test images")
if not hand_train: sys.exit("No train-role hand counts found in handcounts/.")

def sample():
    it = random.choice(hand_train) if random.random() < 0.5 else random.choice(train)   # oversample hand labels
    H, W = it["nuc"].shape
    y, x = random.randint(0, H - PATCH), random.randint(0, W - PATCH)
    xs = it["x"][:, y:y + PATCH, x:x + PATCH].copy()
    t = np.stack([it["nuc"][y:y + PATCH, x:x + PATCH], it["heat"][y:y + PATCH, x:x + PATCH]])
    k = random.randint(0, 3); xs, t = np.rot90(xs, k, (1, 2)), np.rot90(t, k, (1, 2))
    if random.random() < .5: xs, t = xs[:, :, ::-1], t[:, :, ::-1]
    xs = np.clip(xs * random.uniform(.8, 1.2) + random.uniform(-.05, .05), 0, 1)
    return np.ascontiguousarray(xs), np.ascontiguousarray(t)

def loss_fn(out, t):
    nuc = F.binary_cross_entropy_with_logits(out[:, 0], t[:, 0])
    p = torch.sigmoid(out[:, 0]); inter = (p * t[:, 0]).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + t[:, 0].sum() + 1)
    w = 1 + 20 * t[:, 1]
    return nuc + dice + 10 * (w * (torch.sigmoid(out[:, 1]) - t[:, 1]) ** 2).mean()

def score(model):
    tp = fp = fn = 0
    for it in heldout:
        n, f = predict(model, it["x"], dev); a, b, c = match(count_foci(n, f), hand[it["name"]]); tp += a; fp += b; fn += c
    return prf(tp, fp, fn)

model = UNet().to(dev); model.load_state_dict(torch.load("model.pt", map_location=dev))
P, R, F1 = score(model); print(f"before fine-tuning, vs hand counts: P {P:.2f} R {R:.2f} F1 {F1:.2f}")
opt = torch.optim.AdamW(model.parameters(), 5e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=EPOCHS * STEPS)
for ep in range(EPOCHS):
    model.train(); tot = 0
    for _ in range(STEPS):
        b = [sample() for _ in range(BATCH)]
        x = torch.from_numpy(np.stack([i[0] for i in b])).to(dev); t = torch.from_numpy(np.stack([i[1] for i in b])).to(dev)
        opt.zero_grad(); l = loss_fn(model(x), t); l.backward(); opt.step(); sched.step(); tot += l.item()
    if ep % 5 == 4 or ep == EPOCHS - 1: print(f"epoch {ep+1:3d} loss {tot/STEPS:.4f}")
torch.save(model.state_dict(), "model_hand.pt")        # last epoch, no picking on the test images
P, R, F1 = score(model); print(f"after fine-tuning, vs hand counts (last epoch): P {P:.2f} R {R:.2f} F1 {F1:.2f}")
print("Only {} test images: treat this as a first estimate.".format(len(heldout)))
