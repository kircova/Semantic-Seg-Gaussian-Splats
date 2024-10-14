"""Render orbit frames (RGB / feature field / segmentation / isolated objects) from a trained all_vars.pth.

usage: python scripts/render_orbit.py <all_vars.pth> <out_dir> <k> [--frames N] [--width W] [--still]
"""
import sys, os, math, json, argparse, time
import numpy as np
import torch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from sklearn.cluster import KMeans
from PIL import Image

PALETTE = np.array([
    [0.90, 0.29, 0.24], [0.20, 0.60, 0.86], [0.18, 0.80, 0.44], [0.95, 0.77, 0.06],
    [0.61, 0.35, 0.71], [0.10, 0.74, 0.61], [0.90, 0.49, 0.13], [0.93, 0.44, 0.62],
    [0.55, 0.63, 0.65], [0.45, 0.31, 0.22],
], dtype=np.float32)


class Cam:
    def __init__(self, R, T, fovx, fovy, w, h):
        self.FoVx, self.FoVy, self.image_width, self.image_height = fovx, fovy, w, h
        self.world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
        proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]


def norm(v):
    return v / (np.linalg.norm(v) + 1e-12)


def rasterize(cam, G, colors, mask=None, bg=(0, 0, 0)):
    settings = GaussianRasterizationSettings(
        image_height=cam.image_height, image_width=cam.image_width,
        tanfovx=math.tan(cam.FoVx * 0.5), tanfovy=math.tan(cam.FoVy * 0.5),
        bg=torch.tensor(bg, dtype=torch.float32, device="cuda"), scale_modifier=1.0,
        viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform,
        sh_degree=0, campos=cam.camera_center, prefiltered=False, debug=False)
    r = GaussianRasterizer(raster_settings=settings)
    xyz, op, sc, rot = G["xyz"], G["opacity"], G["scaling"], G["rotation"]
    if mask is not None:
        xyz, op, sc, rot, colors = xyz[mask], op[mask], sc[mask], rot[mask], colors[mask]
    means2D = torch.zeros_like(xyz)
    img, _ = r(means3D=xyz, means2D=means2D, shs=None, colors_precomp=colors,
               opacities=op, scales=sc, rotations=rot, cov3D_precomp=None)
    return img


def to_u8(img):
    return (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def build_path(cams, xyz, opac, n, amp=0.85):
    Rs = np.stack([c.R for c in cams]); Ts = np.stack([c.T for c in cams])
    centers = np.stack([-R @ T for R, T in zip(Rs, Ts)])
    c0 = centers.mean(0)
    z = norm(Rs[:, :, 2].mean(0)); ydown = norm(Rs[:, :, 1].mean(0))
    x = norm(np.cross(ydown, z)); y = np.cross(z, x)
    # focus: median depth of confident gaussians near the optical axis of the mean camera
    P = xyz[opac > 0.5] - c0
    d = P @ z; lx = P @ x; ly = P @ y
    sel = (d > 0) & (np.abs(lx) < 0.35 * d) & (np.abs(ly) < 0.35 * d)
    focus_d = float(np.median(d[sel])) if sel.sum() > 100 else float(np.median(d[d > 0]))
    focus = c0 + z * focus_d
    off = centers - c0
    rx = np.percentile(np.abs(off @ x), 85) * amp
    ry = np.percentile(np.abs(off @ y), 85) * amp
    path = []
    for i in range(n):
        t = 2 * math.pi * i / n
        p = c0 + x * rx * math.cos(t) + y * ry * math.sin(t)
        zc = norm(focus - p); xc = norm(np.cross(ydown, zc)); yc = np.cross(zc, xc)
        R = np.stack([xc, yc, zc], axis=1)          # c2w rotation (3DGS convention)
        T = -R.T @ p
        path.append((R, T))
    return path, dict(focus_depth=focus_d, rx=float(rx), ry=float(ry))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("k", type=int)
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--amp", type=float, default=0.85)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = torch.load(a.model, map_location="cpu")
    fkeys = [k for k in d if k.startswith("dino_feat") or k.startswith("feature_image")]
    fkeys.sort()
    feats = torch.cat([d[k] for k in fkeys], dim=1).reshape(len(d["xyz"]), -1)      # [N, 12]
    G = dict(xyz=d["xyz"].cuda(), opacity=torch.sigmoid(d["opacity"]).cuda(),
             scaling=torch.exp(d["scaling"]).cuda(),
             rotation=torch.nn.functional.normalize(d["rotation"]).cuda())
    rgb = torch.clamp_min(0.28209479177387814 * d["features_dc"].reshape(-1, 3) + 0.5, 0.0).cuda()
    cams = d["cameras"]
    N = len(d["xyz"])

    # --- clustering exactly as cluster.py: K-Means (seed 42) on the learned per-Gaussian features
    t0 = time.time()
    labels = KMeans(n_clusters=a.k, random_state=42).fit_predict(feats.numpy())
    # stable ordering: largest cluster first
    order = np.argsort(-np.bincount(labels, minlength=a.k)); remap = np.empty(a.k, int); remap[order] = np.arange(a.k)
    labels = remap[labels]
    np.save(os.path.join(a.out, "labels.npy"), labels.astype(np.uint8))
    print(f"kmeans k={a.k} on {N} gaussians x {feats.shape[1]} dims: {time.time()-t0:.1f}s", np.bincount(labels))
    lab_t = torch.tensor(labels).cuda()
    seg_col = torch.tensor(PALETTE[labels % len(PALETTE)]).cuda()
    seg_blend = 0.72 * seg_col + 0.28 * rgb

    # --- feature field colours: first three learned channels (highest-variance PCA group)
    f3 = feats[:, :3].cuda()
    lo = torch.quantile(f3[::7], 0.02, dim=0); hi = torch.quantile(f3[::7], 0.98, dim=0)
    feat_col = ((f3 - lo) / (hi - lo)).clamp(0, 1)

    c = cams[0]
    W = a.width; H = int(round(W * c.image_height / c.image_width / 2) * 2)
    fovx, fovy = c.FoVx, c.FoVy

    stats = dict(n_gaussians=N, n_views=len(cams), k=a.k, feature_dims=int(feats.shape[1]),
                 cluster_sizes=np.bincount(labels).tolist(), train_res=[c.image_width, c.image_height])

    # --- metrics on training views: RGB PSNR and feature L1 per 3-channel group
    with torch.no_grad():
        psnrs = []; fl1 = np.zeros(len(fkeys));
        for cm in cams:
            cam = Cam(cm.R, cm.T, cm.FoVx, cm.FoVy, cm.image_width, cm.image_height)
            img = rasterize(cam, G, rgb).clamp(0, 1)
            gt = cm.original_image.cuda().clamp(0, 1)
            psnrs.append(float(10 * torch.log10(1.0 / ((img - gt) ** 2).mean())))
            tgt = getattr(cm, "dino_image", None)
            if tgt is None: tgt = getattr(cm, "feature_image", None)
            for g in range(len(fkeys)):
                fr = rasterize(cam, G, feats[:, 3 * g:3 * g + 3].cuda())
                fl1[g] += float((fr - tgt[3 * g:3 * g + 3].cuda()).abs().mean()) / len(cams)
        stats["psnr_train"] = float(np.mean(psnrs)); stats["feat_l1_groups"] = fl1.tolist()
        tg = cams[0].dino_image if hasattr(cams[0], "dino_image") else cams[0].feature_image
        stats["target_feat_std_groups"] = [float(tg[3 * g:3 * g + 3].std()) for g in range(len(fkeys))]
    print(json.dumps(stats))
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)

    # --- reference still: training view 0 -> input | 2D DINO-PCA target | rendered feature field | segmentation
    with torch.no_grad():
        for vi in (0, len(cams) // 2):
            cm = cams[vi]
            cam = Cam(cm.R, cm.T, cm.FoVx, cm.FoVy, cm.image_width, cm.image_height)
            tgt = (cm.dino_image if hasattr(cm, "dino_image") else cm.feature_image)[:3].cuda()
            tgt = ((tgt - lo[:, None, None]) / (hi - lo)[:, None, None])
            tiles = [to_u8(cm.original_image), to_u8(rasterize(cam, G, rgb)), to_u8(tgt),
                     to_u8(rasterize(cam, G, feat_col)), to_u8(rasterize(cam, G, seg_blend))]
            for name, t in zip(["input", "rgb", "target", "featfield", "seg"], tiles):
                Image.fromarray(t).save(os.path.join(a.out, f"view{vi}_{name}.png"))
    if a.still:
        return

    path, pinfo = build_path(cams, d["xyz"].numpy(), torch.sigmoid(d["opacity"]).numpy().ravel(), a.frames, a.amp)
    print(pinfo)
    modes = ["rgb", "feat", "seg"] + [f"obj{i}" for i in range(a.k)]
    for m in modes: os.makedirs(os.path.join(a.out, m), exist_ok=True)
    with torch.no_grad():
        for i, (R, T) in enumerate(path):
            cam = Cam(R, T, fovx, fovy, W, H)
            Image.fromarray(to_u8(rasterize(cam, G, rgb))).save(os.path.join(a.out, "rgb", f"{i:03d}.png"))
            Image.fromarray(to_u8(rasterize(cam, G, feat_col))).save(os.path.join(a.out, "feat", f"{i:03d}.png"))
            Image.fromarray(to_u8(rasterize(cam, G, seg_blend))).save(os.path.join(a.out, "seg", f"{i:03d}.png"))
            for j in range(a.k):
                Image.fromarray(to_u8(rasterize(cam, G, rgb, mask=(lab_t == j)))).save(os.path.join(a.out, f"obj{j}", f"{i:03d}.png"))
    print("done", a.out)


if __name__ == "__main__":
    main()
