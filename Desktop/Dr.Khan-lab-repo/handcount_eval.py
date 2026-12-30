"""Score the script and the U-Net against your Fiji hand counts (test-role images only).
Put Fiji files in handcounts/ (Cell Counter .xml, or Results .csv with X,Y columns), one per image, named count_NN.*
Optional: second counter's files in handcounts_B/ -> human-vs-human agreement.
Usage: python handcount_eval.py            (U-Net is scored too if torch + model.pt are available)
"""
import os, re, glob, csv, sys, numpy as np
import xml.etree.ElementTree as ET
TOL = 6.0   # px; hand clicks are less exact than script peaks

def read_points(path):
    """-> array of (y, x). Cell Counter XML uses marker type 1; CSV needs X and Y columns."""
    if path.lower().endswith(".xml"):
        root = ET.parse(path).getroot(); pts = []
        for mt in root.iter("Marker_Type"):
            if (mt.findtext("Type") or "").strip() != "1": continue
            for m in mt.iter("Marker"): pts.append((float(m.findtext("MarkerY")), float(m.findtext("MarkerX"))))
        return np.array(pts, np.float32).reshape(-1, 2)
    rows = list(csv.DictReader(open(path))); key = {k.strip().lower(): k for k in rows[0]} if rows else {}
    return np.array([(float(r[key["y"]]), float(r[key["x"]])) for r in rows], np.float32).reshape(-1, 2)

def load_folder(folder):
    out = {}
    for p in glob.glob(os.path.join(folder, "*")):
        m = re.search(r"count_\d+", os.path.basename(p))
        if m and p.lower().endswith((".xml", ".csv")): out[m.group(0)] = read_points(p)
    return out

def match(pred, true, tol=TOL):
    used, tp = set(), 0
    for p in pred:
        best, bi = tol, None
        for i, t in enumerate(true):
            if i in used: continue
            d = float(np.hypot(*(p - t)))
            if d < best: best, bi = d, i
        if bi is not None: used.add(bi); tp += 1
    return tp, len(pred) - tp, len(true) - tp

def prf(tp, fp, fn):
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); return P, R, 2 * P * R / max(P + R, 1e-9)

if __name__ == "__main__":
    key = {r["code"]: r for r in csv.DictReader(open("count_key.csv"))}
    A = load_folder("handcounts"); B = load_folder("handcounts_B") if os.path.isdir("handcounts_B") else {}
    codes = sorted(c for c in A if key[c]["role"] == "test")
    if not codes: sys.exit("No test-role hand counts found in handcounts/ yet.")
    model = None
    try:
        import torch; from foci import UNet, device, predict, count_foci, prep_image
        if os.path.exists("model.pt"):
            dev = device(); model = UNet().to(dev); model.load_state_dict(torch.load("model.pt", map_location=dev))
    except Exception as e: print("U-Net not scored:", e)
    tot = {"script": [0, 0, 0], "unet": [0, 0, 0]}; rows = []
    for c in codes:
        d = np.load(f"data/{key[c]['name']}.npz"); hand = A[c]; sp = d["pts"][:, :2]
        preds = {"script": sp}
        if model:
            nprob, fprob = predict(model, prep_image(d["image"]), dev); preds["unet"] = count_foci(nprob, fprob)
        for k, pr in preds.items():
            for i, v in enumerate(match(pr, hand)): tot[k][i] += v
        rows.append([c, key[c]["name"], len(hand), len(sp), len(preds["unet"]) if model else ""])
    print(f"\nScored on {len(codes)} test images (tolerance {TOL:.0f} px)")
    for k, v in tot.items():
        if sum(v): P, R, F = prf(*v); print(f"  {k:7s} vs hand counts: precision {P:.2f}  recall {R:.2f}  F1 {F:.2f}")
    h = np.array([r[2] for r in rows], float); s = np.array([r[3] for r in rows], float)
    if len(h) > 2: print(f"  per-image count correlation, script vs hand: r = {np.corrcoef(h, s)[0, 1]:.2f}; total hand {int(h.sum())} vs script {int(s.sum())}")
    both = [c for c in codes if c in B]
    if both:
        t = [0, 0, 0]
        for c in both:
            for i, v in enumerate(match(B[c], A[c])): t[i] += v
        P, R, F = prf(*t); print(f"  counter B vs counter A on {len(both)} images: F1 {F:.2f} (this is the human ceiling)")
    with open("hand_eval.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["code", "image", "hand", "script", "unet"]); w.writerows(rows)
    print("Per-image table: hand_eval.csv")
