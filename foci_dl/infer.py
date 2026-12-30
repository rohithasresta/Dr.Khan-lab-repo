"""Step 3: count foci with the trained model and save overlays.
Usage: python infer.py "<folder with .tif>" results
"""
import sys, os, glob, csv, numpy as np, torch
from PIL import Image, ImageDraw
from skimage import filters, morphology, measure
from foci import *
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
dev = device(); model = UNet().to(dev); model.load_state_dict(torch.load("model.pt", map_location=dev))
rows = []
for p in sorted(glob.glob(os.path.join(src, "*.tif"))):
    name = os.path.splitext(os.path.basename(p))[0]
    im = np.array(Image.open(p).convert("RGB")); _, f = predict(model, prep_image(im), dev)
    # nuclei: same Otsu rule as the counting script, so foci/nucleus is comparable across methods
    blue = im[..., 2].astype(float); nuc = blue > filters.threshold_otsu(blue)
    nuc = morphology.remove_small_holes(morphology.remove_small_objects(nuc, 60), 60)
    pts = count_foci(nuc.astype(np.float32), f)
    nn_ = measure.label(nuc).max()
    rows.append([name, nn_, len(pts), round(len(pts) / max(nn_, 1), 3)])
    o = Image.fromarray(im); d = ImageDraw.Draw(o)
    for y, x in pts: d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(0, 255, 0), width=2)
    o.save(os.path.join(out, name + "_overlay.png"))
with open(os.path.join(out, "model_counts.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["image", "nuclei", "foci", "foci_per_nucleus"]); w.writerows(rows)
print("done:", len(rows), "images")
