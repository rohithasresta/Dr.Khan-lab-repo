"""Count foci in tissue images with the trained tissue model.
Usage: python tissue_infer.py "<.../Tissue/IHC 3-4-25>" results_tissue
Nuclei come from tissue_seg.segment (optical-density segmentation); foci from the U-Net heat map inside those nuclei.
Only high-magnification (40x-like) fields are meaningful for foci; 10x fields are skipped.
"""
import sys, os, glob, csv, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
from skimage import io, measure
import sys; sys.path.insert(0, ".."); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from foci import *
from tissue_seg import segment, features
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
dev = device(); model = UNet().to(dev); model.load_state_dict(torch.load("model_tissue.pt", map_location=dev))
rows = []
for p in sorted(glob.glob(os.path.join(src, "*", "*.jpg"))):
    g = os.path.basename(os.path.dirname(p)); n = os.path.basename(p)[:-4]
    if g not in ("Control", "Conventional", "FLASH"): continue
    im = io.imread(p)[..., :3]; lab = segment(im); ft = features(im, lab)
    if np.median(ft[:, 1]) <= 200: continue
    _, f = predict(model, prep_image(im), dev)
    pts = count_foci((lab > 0).astype(np.float32), f)
    rows.append([g, n, n.split("-")[0], len(ft), len(pts), round(len(pts) / max(len(ft), 1), 3)])
with open(os.path.join(out, "tissue_model_counts.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["group", "image", "animal", "nuclei", "foci", "foci_per_nucleus"]); w.writerows(rows)
print("done:", len(rows), "high-magnification fields")
