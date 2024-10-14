"""Semantic editing demo: remove / recolour whole objects by selecting their feature cluster.

usage: python scripts/edit_objects.py <all_vars.pth> <labels.npy> <out_dir> --remove 4 --recolor 2 [--frames 72]
"""
import sys, os, argparse, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_orbit import Cam, rasterize, build_path, to_u8

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("labels"); ap.add_argument("out")
ap.add_argument("--remove", type=int, nargs="+", default=[])
ap.add_argument("--recolor", type=int, nargs="+", default=[])
ap.add_argument("--frames", type=int, default=72); ap.add_argument("--width", type=int, default=640)
a = ap.parse_args()
d = torch.load(a.model, map_location="cpu")
lab = torch.tensor(np.load(a.labels).astype(np.int64)).cuda()
G = dict(xyz=d["xyz"].cuda(), opacity=torch.sigmoid(d["opacity"]).cuda(), scaling=torch.exp(d["scaling"]).cuda(),
         rotation=torch.nn.functional.normalize(d["rotation"]).cuda())
rgb = torch.clamp_min(0.28209479177387814 * d["features_dc"].reshape(-1, 3) + 0.5, 0.0).cuda()
keep = torch.ones_like(lab, dtype=torch.bool)
for j in a.remove: keep &= lab != j
rec = rgb.clone()
for j in a.recolor:
    m = lab == j
    rec[m] = rgb[m][:, [2, 0, 1]]            # cyclic channel shift = 120 degree hue rotation
cams = d["cameras"]; c = cams[0]
W = a.width; H = int(round(W * c.image_height / c.image_width / 2) * 2)
path, _ = build_path(cams, d["xyz"].numpy(), torch.sigmoid(d["opacity"]).numpy().ravel(), a.frames)
for m in ("removed", "recolored"): os.makedirs(os.path.join(a.out, m), exist_ok=True)
with torch.no_grad():
    for i, (R, T) in enumerate(path):
        cam = Cam(R, T, c.FoVx, c.FoVy, W, H)
        Image.fromarray(to_u8(rasterize(cam, G, rgb, mask=keep))).save(os.path.join(a.out, "removed", f"{i:03d}.png"))
        Image.fromarray(to_u8(rasterize(cam, G, rec))).save(os.path.join(a.out, "recolored", f"{i:03d}.png"))
print("done")
