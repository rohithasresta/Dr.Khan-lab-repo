"""Tiny fully-convolutional network in pure NumPy (hand-written backprop, Adam) -- trains with no deep-learning library.
Learns to turn an image into a focus heatmap from the script's labels. Held-out images are never used in training.
Usage: python numpy_cnn.py   -> numpy_cnn_weights.npz, results_numpy_cnn.txt
"""
import glob, os, sys, time, numpy as np
from skimage.feature import peak_local_max
from skimage import measure
rng = np.random.default_rng(0)

def heatmap(shape, pts, sigma=2.0):
    h = np.zeros(shape, np.float32); yy, xx = np.mgrid[:shape[0], :shape[1]]
    for y, x in pts:
        y0, y1, x0, x1 = max(0, int(y)-9), int(y)+10, max(0, int(x)-9), int(x)+10
        h[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1], np.exp(-((yy[y0:y1, x0:x1]-y)**2 + (xx[y0:y1, x0:x1]-x)**2)/(2*sigma**2)))
    return h

# ---- layers ---------------------------------------------------------------
def conv(x, w, b, d):               # x B,C,H,W ; w O,C,3,3 ; 'same' padding with dilation d
    B, C, H, W = x.shape; xp = np.pad(x, ((0,0),(0,0),(d,d),(d,d))); out = np.zeros((B, w.shape[0], H, W), np.float32)
    for i in range(3):
        for j in range(3):
            out += np.einsum('oc,bchw->bohw', w[:, :, i, j], xp[:, :, i*d:i*d+H, j*d:j*d+W], optimize=True)
    return out + b[None, :, None, None], xp
def conv_back(gout, xp, w, d, H, W):
    gw = np.zeros_like(w); gxp = np.zeros_like(xp)
    for i in range(3):
        for j in range(3):
            xs = xp[:, :, i*d:i*d+H, j*d:j*d+W]
            gw[:, :, i, j] = np.einsum('bohw,bchw->oc', gout, xs, optimize=True)
            gxp[:, :, i*d:i*d+H, j*d:j*d+W] += np.einsum('oc,bohw->bchw', w[:, :, i, j], gout, optimize=True)
    return gw, gout.sum((0, 2, 3)), gxp[:, :, d:d+H, d:d+W]

DIL = [1, 2, 1, 1]; CH = [3, 16, 16, 16, 1]       # 4 conv layers, receptive field 11x11 px
P = {}
for k in range(4):
    P[f'w{k}'] = (rng.standard_normal((CH[k+1], CH[k], 3, 3)) * np.sqrt(2 / (CH[k]*9))).astype(np.float32); P[f'b{k}'] = np.zeros(CH[k+1], np.float32)

def forward(x, keep=False):
    cache = []; a = x
    for k in range(4):
        z, xp = conv(a, P[f'w{k}'], P[f'b{k}'], DIL[k]); cache.append((xp, z, a.shape))
        a = np.maximum(z, 0) if k < 3 else 1 / (1 + np.exp(-z))
    return (a, cache) if keep else a

def backward(cache, a, target, weight):
    g = 2 * weight * (a - target) / a.size * a * (1 - a)            # weighted MSE through sigmoid
    grads = {}
    for k in range(3, -1, -1):
        xp, z, shp = cache[k]
        if k < 3: g = g * (z > 0)
        gw, gb, g = conv_back(g, xp, P[f'w{k}'], DIL[k], shp[2], shp[3]); grads[f'w{k}'], grads[f'b{k}'] = gw, gb
    return grads

# ---- gradient check (small) -------------------------------------------------
def grad_check():
    x = rng.random((2, 3, 14, 14)).astype(np.float32) * 2; t = (rng.random((2, 1, 14, 14)) > .9).astype(np.float32); wt = 1 + 30 * t
    def loss(): return float((wt * (forward(x) - t) ** 2).mean())
    a, c = forward(x, True); g = backward(c, a, t, wt); ok = tot = 0
    for k in ['w0', 'w1', 'w2', 'w3', 'b1', 'b3']:
        for idx in np.argwhere(np.abs(g[k]) > np.abs(g[k]).max() * 0.3)[:2]:
            idx = tuple(idx); e = 1e-2; w0 = P[k][idx]; P[k][idx] = w0 + e; l1 = loss(); P[k][idx] = w0 - e; l2 = loss(); P[k][idx] = w0
            tot += 1; ok += abs((l1 - l2) / (2 * e) - g[k][idx]) < 0.08 * abs(g[k][idx]) + 1e-7
    print(f"gradient check: {ok}/{tot} parameters match numerical gradients"); assert ok >= tot - 1

# ---- data -------------------------------------------------------------------
items = []
for p in sorted(glob.glob('data/*.npz')):
    d = np.load(p); n = os.path.basename(p)[:-4]
    items.append(dict(name=n, g=n[:4], x=(d['image'].astype(np.float32)/255).transpose(2, 0, 1), nuc=d['nuclei'],
                      pts=d['pts'][:, :2], heat=heatmap(d['nuclei'].shape, d['pts'][:, :2])))
groups = {}
for it in items: groups.setdefault(it['g'], []).append(it)
val = [it for g in groups.values() for it in g[::5]]; vn = {it['name'] for it in val}; train = [it for it in items if it['name'] not in vn]
print(len(train), 'train images,', len(val), 'held-out images')

def match(pred, true, tol=4.0):
    used, tp = set(), 0
    for p in pred:
        best, bi = tol, None
        for i, t in enumerate(true):
            if i in used: continue
            dd = np.hypot(*(p - t))
            if dd < best: best, bi = dd, i
        if bi is not None: used.add(bi); tp += 1
    return tp, len(pred) - tp, len(true) - tp

def detect(it, thr=0.75):
    pm = forward(it['x'][None])[0, 0]
    pk = peak_local_max(pm, min_distance=3, threshold_abs=thr)
    lab = measure.label(it['nuc']); return np.array([p for p in pk if lab[p[0], p[1]] > 0], np.float32).reshape(-1, 2), lab.max()

def evaluate():
    tp = fp = fn = 0; rows = []
    for it in val:
        pred, k = detect(it); a, b, c = match(pred, it['pts']); tp += a; fp += b; fn += c; rows.append((it['name'], len(it['pts']), len(pred), k))
    Pr, Re = tp/max(tp+fp, 1), tp/max(tp+fn, 1); return Pr, Re, 2*Pr*Re/max(Pr+Re, 1e-9), rows

if __name__ == '__main__':
    grad_check()
    STEPS = int(os.environ.get('STEPS', 400)); PS = 80; BS = 12; lr = 3e-3
    m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(v) for k, v in P.items()}; t0 = time.time(); log = []
    for step in range(1, STEPS+1):
        xs, ts = [], []
        for _ in range(BS):
            it = train[rng.integers(len(train))]
            # bias half the patches toward foci so the net sees positives
            if len(it['pts']) and rng.random() < .6:
                cy, cx = it['pts'][rng.integers(len(it['pts']))]; y = int(np.clip(cy - rng.integers(10, PS-10), 0, 512-PS)); x = int(np.clip(cx - rng.integers(10, PS-10), 0, 512-PS))
            else: y, x = rng.integers(0, 512-PS+1, 2)
            xp, tp_ = it['x'][:, y:y+PS, x:x+PS], it['heat'][None, y:y+PS, x:x+PS]; k = rng.integers(4)
            xp, tp_ = np.rot90(xp, k, (1, 2)), np.rot90(tp_, k, (1, 2))
            if rng.random() < .5: xp, tp_ = xp[:, :, ::-1], tp_[:, :, ::-1]
            xs.append(np.clip(xp * rng.uniform(.8, 1.2), 0, 1)); ts.append(tp_)
        x, t = np.ascontiguousarray(np.stack(xs)), np.ascontiguousarray(np.stack(ts)); wt = 1 + 30 * t
        a, c = forward(x, True); loss = float((wt * (a - t) ** 2).mean()); g = backward(c, a, t, wt)
        cur = lr * (0.5 * (1 + np.cos(np.pi * step / STEPS)))
        for k in P:
            m[k] = .9*m[k] + .1*g[k]; v2[k] = .999*v2[k] + .001*g[k]**2
            P[k] -= cur * (m[k]/(1-.9**step)) / (np.sqrt(v2[k]/(1-.999**step)) + 1e-8)
        if step % 50 == 0 or step == STEPS:
            Pr, Re, F1, _ = evaluate(); line = f"step {step:4d} loss {loss:.4f} held-out P {Pr:.2f} R {Re:.2f} F1 {F1:.2f}  ({time.time()-t0:.0f}s)"; print(line, flush=True); log.append(line)
    np.savez('numpy_cnn_weights.npz', **P)
    Pr, Re, F1, rows = evaluate(); r = np.corrcoef([a[1] for a in rows], [a[2] for a in rows])[0, 1]
    out = log + [f"FINAL held-out: precision {Pr:.2f} recall {Re:.2f} F1 {F1:.2f}; per-image count correlation r={r:.2f}", "per image (name, script count, network count): " + str([(a[0], a[1], a[2]) for a in rows])]
    open('results_numpy_cnn.txt', 'w').write("\n".join(out)); print("\n".join(out[-2:]))
