"""Shared code: data loading, small U-Net, peak extraction."""
import glob, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from skimage.feature import peak_local_max

def device():
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"

def prep_image(im):
    """uint8 HxWx3 -> float32 3xHxW in [0,1] (red=53BP1, blue=DAPI; green kept as is)."""
    return (im.astype(np.float32) / 255.0).transpose(2, 0, 1)

def apply_edits(pts_yx, edit_csv):
    """Manual corrections. CSV lines: add,y,x  or  remove,y,x (remove = nearest focus within 6 px)."""
    pts = [tuple(p) for p in pts_yx]
    if os.path.exists(edit_csv):
        for line in open(edit_csv):
            parts = line.strip().split(",")
            if len(parts) != 3 or parts[0] not in ("add", "remove"): continue
            y, x = float(parts[1]), float(parts[2])
            if parts[0] == "add": pts.append((y, x))
            elif pts:
                d = [np.hypot(py - y, px - x) for py, px in pts]
                if min(d) < 6: pts.pop(int(np.argmin(d)))
    return np.array(pts, np.float32).reshape(-1, 2)

def heatmap(shape, pts, sigma=2.5):
    h = np.zeros(shape, np.float32)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for y, x in pts:
        y0, y1, x0, x1 = max(0, int(y) - 10), int(y) + 11, max(0, int(x) - 10), int(x) + 11
        h[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1],
            np.exp(-((yy[y0:y1, x0:x1] - y) ** 2 + (xx[y0:y1, x0:x1] - x) ** 2) / (2 * sigma ** 2)))
    return h

def load_dataset(data_dir="data", edits_dir="edits"):
    items = []
    for p in sorted(glob.glob(os.path.join(data_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(p))[0]
        d = np.load(p)
        pts = apply_edits(d["pts"][:, :2], os.path.join(edits_dir, name + ".csv"))
        items.append(dict(name=name, x=prep_image(d["image"]), nuc=d["nuclei"].astype(np.float32),
                          heat=heatmap(d["nuclei"].shape, pts), pts=pts))
    return items

def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class UNet(nn.Module):
    """Small U-Net (~0.5M params). 3 input channels -> 2 outputs: [nuclei logit, focus-heatmap logit]."""
    def __init__(self, c=16):
        super().__init__()
        self.e1, self.e2, self.e3 = conv_block(3, c), conv_block(c, 2 * c), conv_block(2 * c, 4 * c)
        self.mid = conv_block(4 * c, 8 * c)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2), conv_block(8 * c, 4 * c)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), conv_block(4 * c, 2 * c)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), conv_block(2 * c, c)
        self.out = nn.Conv2d(c, 2, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        m = self.mid(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(m), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)

@torch.no_grad()
def predict(model, x_np, dev):
    """x_np: 3xHxW float32. Pads to a multiple of 8. Returns nuclei prob, focus prob (HxW each)."""
    model.eval()
    _, H, W = x_np.shape
    ph, pw = (-H) % 8, (-W) % 8
    x = torch.from_numpy(np.pad(x_np, ((0, 0), (0, ph), (0, pw)), mode="reflect"))[None].to(dev)
    p = torch.sigmoid(model(x))[0].cpu().numpy()[:, :H, :W]
    return p[0], p[1]

def count_foci(nuc_prob, foc_prob, thr=0.4, min_dist=3):
    """Peaks of the focus heatmap that sit inside predicted nuclei -> (N,2) y,x array."""
    pk = peak_local_max(foc_prob, min_distance=min_dist, threshold_abs=thr)
    keep = [p for p in pk if nuc_prob[p[0], p[1]] > 0.5]
    return np.array(keep, np.float32).reshape(-1, 2)

def match(pred, true, tol=4.0):
    """Greedy one-to-one matching within tol px -> (tp, fp, fn)."""
    used, tp = set(), 0
    for p in pred:
        best, bi = tol, None
        for i, t in enumerate(true):
            if i in used: continue
            d = np.hypot(*(p - t))
            if d < best: best, bi = d, i
        if bi is not None: used.add(bi); tp += 1
    return tp, len(pred) - tp, len(true) - tp
