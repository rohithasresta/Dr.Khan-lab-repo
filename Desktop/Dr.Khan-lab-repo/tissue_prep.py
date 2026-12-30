"""Tissue (mouse lung IHC, brightfield) pipeline: nuclei + dark 53BP1 foci -> weak labels.
Run from the foci_dl folder. Usage: python tissue_prep.py "<.../Tissue/IHC 3-4-25>" tissue_data
Writes tissue_data/<group>_<animal>-<field>.npz in the SAME format as ../prep_data.py, so ../train.py, ../infer.py
and ../foci.py work on it unchanged (copy tissue_data to ../data_tissue and run `python train.py` with DATA=data_tissue
if you set it, or just point load_dataset at it).  Also writes tissue_per_image.csv and overlays/.
Only high-magnification fields (median nucleus area > 200 px, '40x-like') are used for foci; 10x fields cannot resolve foci.
FOCI = peaks of a difference-of-Gaussians on total optical density inside nuclei, fixed cutoff 0.6 (picked by eye on two images,
never tuned on group differences).  There is NO ground truth: these are weak labels.
"""
import sys, os, glob, csv, warnings, numpy as np, scipy.ndimage as ndi
warnings.filterwarnings("ignore")
from skimage import io, feature, segmentation
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tissue_seg import segment, features, od

src, out = sys.argv[1], sys.argv[2]
THR, SIG, MIN_AREA_40X = 0.6, 1.6, 200
os.makedirs(out, exist_ok=True); os.makedirs("tissue_overlays", exist_ok=True)

def heatmap(shape, pts, sigma=2.5):
    h = np.zeros(shape, np.float32); yy, xx = np.mgrid[:shape[0], :shape[1]]
    for y, x in pts:
        y0, y1, x0, x1 = max(0, int(y)-10), int(y)+11, max(0, int(x)-10), int(x)+11
        h[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1], np.exp(-((yy[y0:y1, x0:x1]-y)**2 + (xx[y0:y1, x0:x1]-x)**2)/(2*sigma**2)))
    return h

def find_foci(im, lab):
    d = od(im).sum(2)
    dog = ndi.gaussian_filter(d, SIG) - ndi.gaussian_filter(d, 3.5*SIG)
    pk = feature.peak_local_max(dog, min_distance=3, threshold_abs=THR, exclude_border=False)
    return np.array([(y, x) for y, x in pk if lab[y, x] > 0], float).reshape(-1, 2)

short = {"Control": "control", "Conventional": "conv", "FLASH": "flash"}
rows = []
for f in sorted(glob.glob(os.path.join(src, "*", "*.jpg"))):
    g = os.path.basename(os.path.dirname(f)); n = os.path.basename(f)[:-4]
    if g not in short: continue
    im = io.imread(f)[..., :3]; lab = segment(im); ft = features(im, lab)
    med = float(np.median(ft[:, 1])); hi = med > MIN_AREA_40X
    pts = find_foci(im, lab) if hi else np.zeros((0, 2))
    name = f"{short[g]}_{n}"
    rows.append(dict(name=name, group=g, animal=n.split("-")[0], field=n.split("-")[1], nuclei=len(ft),
                     median_nucleus_area=round(med), mag="40x-like" if hi else "10x-like",
                     foci=len(pts) if hi else "", foci_per_nucleus=round(len(pts)/len(ft), 3) if hi else ""))
    if hi:
        np.savez_compressed(os.path.join(out, name + ".npz"), image=im, nuclei=(lab > 0).astype(np.uint8),
                            heat=heatmap(lab.shape, pts), pts=np.c_[pts, np.full(len(pts), 2.0)].astype(np.float32))
    fig, a = plt.subplots(figsize=(12, 6.75)); a.imshow(segmentation.mark_boundaries(im, lab, color=(0, .6, 0), mode="inner"))
    if len(pts): a.scatter(pts[:, 1], pts[:, 0], s=30, facecolors="none", edgecolors="red", linewidths=1)
    a.set_title(f"{name}  {len(ft)} nuclei" + (f", {len(pts)} foci" if hi else "  (10x: nuclei only)")); a.axis("off")
    fig.savefig(f"tissue_overlays/{name}.png", dpi=70, bbox_inches="tight"); plt.close(fig)
with open("tissue_per_image.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
print("wrote", len(rows), "images;", sum(r["mag"] == "40x-like" for r in rows), "40x-like fields with foci")
