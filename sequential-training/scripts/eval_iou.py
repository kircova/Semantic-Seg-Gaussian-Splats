"""Post-hoc IoU of the K-Means segments against 3D-OVS style GT masks (segmentations/<view>/<class>.png).

usage: python scripts/eval_iou.py <all_vars.pth> <labels.npy> <segmentations_dir> <out.json> [figure.png]
Cluster -> class assignment is an oracle one-to-one Hungarian match on IoU accumulated over the annotated views
(the method itself is unsupervised and has no class names).
"""
import sys, os, json, math
import numpy as np, torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_orbit import Cam, rasterize, PALETTE

model, labels_p, seg_dir, out = sys.argv[1:5]
d = torch.load(model, map_location="cpu")
labels = torch.tensor(np.load(labels_p).astype(np.int64)).cuda()
K = int(labels.max()) + 1
G = dict(xyz=d["xyz"].cuda(), opacity=torch.sigmoid(d["opacity"]).cuda(), scaling=torch.exp(d["scaling"]).cuda(),
         rotation=torch.nn.functional.normalize(d["rotation"]).cuda())
onehot = torch.nn.functional.one_hot(labels, 9).float()          # pad to 9 channels = 3 raster passes
cams = {c.image_name: c for c in d["cameras"]}
views = sorted(v for v in os.listdir(seg_dir) if os.path.isdir(os.path.join(seg_dir, v)))
classes = sorted({f[:-4] for v in views for f in os.listdir(os.path.join(seg_dir, v)) if f.endswith(".png")})
C = len(classes)
inter = np.zeros((C, K)); area_c = np.zeros(C); area_k = np.zeros(K)
preds = {}; gts = {}
with torch.no_grad():
    for v in views:
        if v not in cams: print("no camera for view", v); continue
        cm = cams[v]
        cam = Cam(cm.R, cm.T, cm.FoVx, cm.FoVy, cm.image_width, cm.image_height)
        w = torch.cat([rasterize(cam, G, onehot[:, 3 * i:3 * i + 3]) for i in range(3)], 0)   # [9,H,W] blended weights
        pred = w[:K].argmax(0).cpu().numpy()
        H, W = pred.shape
        gt = np.full((H, W), -1)
        for ci, cname in enumerate(classes):
            p = os.path.join(seg_dir, v, cname + ".png")
            if not os.path.exists(p): continue
            m = np.array(Image.open(p).convert("L").resize((W, H), Image.NEAREST)) > 127
            gt[m] = ci
        preds[v] = pred; gts[v] = gt
        for ci in range(C):
            area_c[ci] += (gt == ci).sum()
            for k in range(K):
                inter[ci, k] += ((gt == ci) & (pred == k)).sum()
        for k in range(K):
            area_k[k] += ((pred == k) & (gt >= 0)).sum()
iou = inter / (area_c[:, None] + area_k[None, :] - inter + 1e-9)
r, c = linear_sum_assignment(-iou)
per_class = {classes[i]: float(iou[i, j]) for i, j in zip(r, c)}
for i in range(C):
    per_class.setdefault(classes[i], 0.0)
# many-to-one: every cluster votes for the class it overlaps most (over-segmentation is not penalised)
vote = inter.argmax(0)
merged = {}
for ci in range(C):
    ks = np.where(vote == ci)[0]
    I = inter[ci, ks].sum(); U = area_c[ci] + area_k[ks].sum() - I
    merged[classes[ci]] = float(I / (U + 1e-9))
# pixel accuracy under the voting assignment
acc = float(inter[vote, np.arange(K)].sum() / max(area_c.sum(), 1))
# binary foreground / background: the largest GT class is the supporting surface, everything else is foreground;
# each cluster is assigned to whichever side it overlaps more
bg = int(area_c.argmax())
fg_inter = inter.sum(0) - inter[bg]; is_fg = fg_inter > inter[bg]
fg_area = area_c.sum() - area_c[bg]
I_fg = fg_inter[is_fg].sum(); U_fg = fg_area + area_k[is_fg].sum() - I_fg
I_bg = inter[bg, ~is_fg].sum(); U_bg = area_c[bg] + area_k[~is_fg].sum() - I_bg
binary = dict(background_class=classes[bg], fg_iou=float(I_fg / U_fg), bg_iou=float(I_bg / U_bg),
              miou=float((I_fg / U_fg + I_bg / U_bg) / 2), n_fg_clusters=int(is_fg.sum()))
res = dict(binary=binary, views=views, classes=classes, k=K, one_to_one_iou=per_class, miou_one_to_one=float(np.mean(list(per_class.values()))),
           merged_iou=merged, miou_merged=float(np.mean(list(merged.values()))), pixel_acc_merged=acc,
           assignment={classes[i]: int(j) for i, j in zip(r, c)})
print(json.dumps(res, indent=1))
json.dump(res, open(out, "w"), indent=1)

if len(sys.argv) > 5 and preds:
    v = views[0]; cm = cams[v]
    img = (cm.original_image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    gcol = np.zeros_like(img); pcol = (PALETTE[preds[v] % len(PALETTE)] * 255).astype(np.uint8)
    for i, j in zip(r, c):
        gcol[gts[v] == i] = (PALETTE[j % len(PALETTE)] * 255).astype(np.uint8)
    Image.fromarray(np.concatenate([img, gcol, pcol], 1)).save(sys.argv[5])
