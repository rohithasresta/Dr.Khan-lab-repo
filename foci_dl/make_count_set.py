"""Make a blind set of images to hand-count in Fiji.
Writes count_set/count_NN.png (random codes, no group names) and count_key.csv (code -> real name, role).
Role 'test'  = the 12 images the models never train on (used to measure accuracy).
Role 'train' = 12 extra images (4 per group, mixed image sets) used later to fine-tune.
Do NOT open count_key.csv until you have finished counting.
Usage: python make_count_set.py            (run inside foci_dl/, uses data/)
"""
import os, re, glob, csv, random, numpy as np
from PIL import Image
random.seed(7)
names = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob("data/*.npz"))
groups = {}
for n in names: groups.setdefault(n[:4], []).append(n)          # same grouping as train.py
test = [n for g in groups.values() for n in g[::5]]             # same held-out rule as train.py
batch = lambda n: re.search(r"(\d+)_", n).group(1)
extra = []
for g in groups.values():
    by = {}
    for n in g:
        if n not in test: by.setdefault(batch(n), []).append(n)
    for v in by.values(): random.shuffle(v)
    pick = []
    while len(pick) < 4 and any(by.values()):                   # alternate between image sets
        for v in by.values():
            if v and len(pick) < 4: pick.append(v.pop())
    extra += pick
allsel = [(n, "test") for n in test] + [(n, "train") for n in extra]
random.shuffle(allsel)
os.makedirs("count_set", exist_ok=True)
with open("count_key.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["code", "name", "role"])
    for i, (n, role) in enumerate(allsel, 1):
        code = f"count_{i:02d}"
        Image.fromarray(np.load(f"data/{n}.npz")["image"]).save(f"count_set/{code}.png")
        w.writerow([code, n, role])
print(f"{len(allsel)} images in count_set/ ({len(test)} test, {len(extra)} train). Key saved to count_key.csv - don't peek.")
