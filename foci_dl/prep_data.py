"""Step 1: build weak (pseudo) labels for every image with the classical pipeline.
Writes data/<name>.npz (image, nuclei mask, focus heatmap, focus points) + labels.csv + QC montage.
Usage: python prep_data.py "<folder with .tif>" data
"""
import sys, os, glob, csv, numpy as np
from PIL import Image
from skimage import filters, measure, morphology
from skimage.feature import blob_log

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

def group_of(n):
    return "control" if n.startswith("control") else "conventional" if n.startswith("conv") else "flash"

def heatmap(shape, pts, sigma=2.5):
    h = np.zeros(shape, np.float32)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for y, x in pts:
        y0, y1, x0, x1 = max(0,int(y)-10), int(y)+11, max(0,int(x)-10), int(x)+11
        h[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1],
            np.exp(-((yy[y0:y1,x0:x1]-y)**2 + (xx[y0:y1,x0:x1]-x)**2)/(2*sigma**2)))
    return h

rows = []
for p in sorted(glob.glob(os.path.join(src, "*.tif"))):
    name = os.path.splitext(os.path.basename(p))[0]
    im = np.array(Image.open(p).convert("RGB"))
    blue, red = im[..., 2].astype(float), im[..., 0].astype(float)
    nuc = blue > filters.threshold_otsu(blue)
    nuc = morphology.remove_small_objects(nuc, 60)
    nuc = morphology.remove_small_holes(nuc, 60)
    lab = measure.label(nuc)
    blobs = blob_log(red/255., min_sigma=1, max_sigma=4, num_sigma=5, threshold=0.2)
    pts = [(y, x, s) for y, x, s in blobs if lab[int(round(y)), int(round(x))] > 0]
    np.savez_compressed(os.path.join(out, name + ".npz"), image=im, nuclei=nuc.astype(np.uint8),
                        heat=heatmap(nuc.shape, [(y, x) for y, x, _ in pts]),
                        pts=np.array(pts, np.float32).reshape(-1, 3))
    rows.append(dict(name=name, group=group_of(name), nuclei=int(lab.max()), foci=len(pts)))
with open(os.path.join(out, "labels.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for g in ("control", "conventional", "flash"):
    r = [x for x in rows if x["group"] == g]
    n, fo = sum(x["nuclei"] for x in r), sum(x["foci"] for x in r)
    print(f"{g}: {len(r)} images, {n} nuclei, {fo} foci, {fo/max(n,1):.2f} foci/nucleus")
