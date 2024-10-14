<div align="center">

# Semantic Segmentation of Gaussian Splatting

**Distilling self-supervised DINO features into 3D Gaussian splats, then segmenting the scene by clustering the Gaussians themselves.**

[Yusufhan Kırçova](https://github.com/kircova) · MSc Computer Graphics, Vision & Imaging · University College London · 2024<br>
Supervised by Prof. Lourdes Agapito

![Python](https://img.shields.io/badge/python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2011.8-EE4C2C?logo=pytorch&logoColor=white)
![Built on 3DGS](https://img.shields.io/badge/built%20on-3D%20Gaussian%20Splatting-6f42c1)
![Supervision](https://img.shields.io/badge/labels%20required-none-2ea44f)
![License](https://img.shields.io/badge/license-MIT%20%2B%20Inria%20%283DGS%29-lightgrey)

<img src="assets/teaser.gif" width="100%" alt="RGB splat, distilled DINO feature field and unsupervised 3D segments of the 3D-OVS snacks scene">

<sub>One trained model, three renders of the same Gaussians: their colour, the first three channels of their learned semantic feature, and the K-Means cluster each Gaussian falls into. No labels, masks or text prompts are used at any point.</sub>

</div>

---

## Overview

3D Gaussian Splatting (3DGS) reconstructs a scene as millions of coloured, semi-transparent ellipsoids. It renders in real time and looks photorealistic, but it has no notion of *what* it is rendering: the bottle, the table and the wall are one undifferentiated cloud.

This project gives every Gaussian a semantic descriptor. A frozen DINO vision transformer provides dense 2D features for each training photo; those features are rendered and optimised through the same differentiable rasteriser that 3DGS uses for colour, so that each Gaussian ends up carrying a feature vector that agrees with DINO from every viewpoint. Clustering those per-Gaussian vectors splits the scene into parts, and because each part is simply a subset of Gaussians, it can be exported, hidden or recoloured directly.

**What is in this repository**

- A complete pipeline: COLMAP preprocessing → DINO feature extraction and PCA → two-phase training → clustering → per-object `.ply` export.
- A way to train feature channels with the **unmodified** 3DGS CUDA rasteriser, by rendering them three at a time through the RGB path.
- The earlier attempt at joint training with a modified rasteriser, kept for reference in [`simultaneous-training/`](simultaneous-training).
- Input scenes, clustered results, and the scripts that produced every figure and number on this page.

## Results

### Scene decomposition

Each tile below is one K-Means cluster of the *snacks* scene rendered on its own. The clusters are sets of Gaussians, so the objects stay separated from any viewpoint.

<p align="center"><img src="assets/objects_snacks.gif" width="100%" alt="The eight clusters of the snacks scene rendered separately"></p>

### Editing by segment

Because a segment is a list of Gaussian indices, editing needs no inpainting network or retraining. Here one cluster is deleted and two others have their colour channels rotated.

<p align="center"><img src="assets/edit_snacks.gif" width="100%" alt="Original scene, scene with one object removed, scene with two objects recoloured"></p>

Deleting the dragon fruit leaves a few stray Gaussians behind and reveals an unobserved patch of table, which is the expected behaviour for a method that never saw behind the object.

### More scenes

Left: RGB render. Right: cluster colours blended over the render. All paths are novel views interpolated around the training cameras.

| | |
|:---:|:---:|
| <img src="assets/scene_room.gif" width="100%"><br><sub>**room** (3D-OVS) · k = 7</sub> | <img src="assets/scene_sofa.gif" width="100%"><br><sub>**sofa** (3D-OVS) · k = 7</sub> |
| <img src="assets/scene_bed.gif" width="100%"><br><sub>**bed** (3D-OVS) · k = 8</sub> | <img src="assets/scene_bench.gif" width="100%"><br><sub>**bench** (3D-OVS) · k = 8</sub> |
| <img src="assets/scene_lawn.gif" width="100%"><br><sub>**lawn** (3D-OVS) · k = 6</sub> | <img src="assets/scene_custom.gif" width="100%"><br><sub>**custom desk capture** (phone video) · k = 5</sub> |

<p align="center"><img src="assets/scene_bottle.gif" width="46%"><br><sub><b>bottle</b> (MVImgNet <code>25014d3f</code>) · k = 2. The label and neck separate from the floor, but part of the transparent glass is assigned to the background.</sub></p>

## Method

```mermaid
flowchart LR
    A["Multi-view photos"] --> B["COLMAP<br/>camera poses + sparse points"]
    A --> C["DINO ViT-B/8<br/>768-d patch features"]
    C --> D["PCA fitted on the whole scene<br/>768 → 64 channels"]
    B --> E["Phase 1 · iterations 0–10k<br/>standard 3DGS: geometry + colour"]
    E --> F["Phase 2 · iterations 10k–25k<br/>geometry frozen, features optimised<br/>three channels per stage"]
    D --> F
    F --> G["12-d feature on every Gaussian"]
    G --> H["K-Means or Mean-Shift<br/>in feature space"]
    H --> I["One .ply per segment<br/>view · remove · recolour"]
```

### 1. 2D feature extraction

[`dino-feature-extraction/extract.py`](sequential-training/dino-feature-extraction/extract.py) runs a frozen DINO ViT-B/8 (the extractor is adapted from [N3F](https://github.com/dichotomies/N3F)) over the 1/8-resolution copies of the training images and keeps the last-layer patch tokens, giving a 768-channel map with one vector per 8×8 pixel patch. All patch tokens from all views are stacked and a single PCA is fitted to them, reducing each to 64 channels.

Fitting the PCA once per scene matters: every view is projected onto the same basis, so channel *c* means the same thing in every image, which is what makes it possible to supervise a single 3D quantity with it. The components come out ordered by explained variance, and training consumes them in that order.

### 2. Rendering features with an unmodified rasteriser

3DGS computes a pixel colour by alpha-compositing the depth-sorted Gaussians that cover it:

```math
C(p) = \sum_{i} c_i \, \alpha_i \prod_{j \lt i} (1-\alpha_j)
```

The same sum is valid for any per-Gaussian quantity. Replacing the colour $c_i$ with a feature vector $f_i$ yields a rendered feature map

```math
F(p) = \sum_{i} f_i \, \alpha_i \prod_{j \lt i} (1-\alpha_j)
```

that can be compared with the DINO map of that view. The official CUDA rasteriser, however, is hard-wired to three output channels. Rather than rewrite it, this project stores the feature as four 3-channel groups per Gaussian and passes one group at a time through the rasteriser's `colors_precomp` input ([`gaussian_renderer/__init__.py`](sequential-training/gaussian_renderer/__init__.py)). The rasteriser believes it is rendering RGB; the gradients it returns are gradients of the feature loss.

### 3. Sequential training

Training is a fixed 25,000-iteration schedule ([`train.py`](sequential-training/train.py)):

| Iterations | Optimised | Supervision |
|---|---|---|
| 1 – 9,999 | position, scale, rotation, opacity, colour (densification until 5k) | training photo |
| 10,000 – 14,999 | feature group 1 | PCA channels 0–2 |
| 15,000 – 19,999 | feature group 2 | PCA channels 3–5 |
| 20,000 – 22,499 | feature group 3 | PCA channels 6–8 |
| 22,500 – 25,000 | feature group 4 | PCA channels 9–11 |

At iteration 10,000 every geometry and appearance parameter has `requires_grad` switched off, so the semantic phase cannot move, resize or recolour a Gaussian. It only writes into the feature slots. Both phases use the standard 3DGS objective, applied to whichever signal is being rendered:

```math
\mathcal{L} = (1-\lambda)\,\lVert \hat{I} - I \rVert_1 + \lambda\,\bigl(1-\mathrm{SSIM}(\hat{I}, I)\bigr), \qquad \lambda = 0.2
```

The low-resolution DINO maps are bilinearly upsampled to the training resolution to serve as targets.

<p align="center"><img src="assets/training_schedule.png" width="92%" alt="L1 training loss over 25,000 iterations with the five training stages marked"></p>

The loss curve makes the schedule visible. The colour loss settles by about 8k iterations (the spike near 3k is the periodic opacity reset of 3DGS). Each feature stage starts from zero-initialised features and is switched off while its loss is still falling, a point returned to in the [analysis](#analysis).

### 4. Segmentation by clustering

After training, the four groups are concatenated into one 12-dimensional vector per Gaussian and clustered ([`cluster.py`](sequential-training/cluster.py)):

- **K-Means** (`--k`), fast and deterministic, requires choosing the number of segments.
- **Mean-Shift** (`--mean_shift`), which estimates the number of segments from the density of the feature distribution at a higher computational cost.

Each cluster is written as a standard 3DGS `.ply` (`cluster_i.ply`), alongside a tinted copy and a combined file, all of which open in the SIBR viewer or any web splat viewer.

### What the distilled features look like

<p align="center"><img src="assets/distillation.png" width="100%" alt="For four scenes: input photo, 2D DINO PCA target, rendered 3D feature field, and resulting segments"></p>

The second column is the supervision for one view: three PCA channels shown as RGB, upsampled from DINO's patch grid, which is only about 60 patches across. The third column is the same three channels rendered from the trained Gaussians at the same camera. The 3D field is visibly sharper than any single target it was trained on. Every Gaussian is constrained by 30–40 blurry views at once, and the only solution consistent with all of them places feature boundaries on geometric boundaries.

## Design history: simultaneous vs. sequential training

The original plan, following [N3F](https://arxiv.org/abs/2209.03494), was to learn colour and features jointly under one loss. [`simultaneous-training/`](simultaneous-training) contains that attempt: the CUDA rasteriser (`forward.cu`, `rasterizer_impl.cu`, `rasterize_points.cu`) is extended to composite an extra semantic buffer, and `train.py` adds an MSE feature term to the photometric loss.

Getting the forward and backward passes of the modified rasteriser to stay consistent across both outputs proved to be the main obstacle within the project's time frame, so the final system decouples the two problems instead:

| | Simultaneous (first design) | Sequential (final design) |
|---|---|---|
| Rasteriser | modified CUDA kernels | stock 3DGS |
| Loss | photometric + feature, jointly | photometric, then feature |
| Geometry influenced by semantics | yes | no, frozen at 10k |
| Feature channels per pass | all | 3 |
| Status | experimental, kept for reference | working, used for all results |

Freezing geometry has one clear benefit, which is that reconstruction quality is exactly that of plain 3DGS, and one clear cost, which is that semantics cannot inform where Gaussians are placed or split. A Gaussian that straddles two objects stays that way.

## Analysis

All numbers in this section were measured from the released checkpoints with the scripts in [`sequential-training/scripts/`](sequential-training/scripts), unless stated otherwise.

### Reconstruction and feature fit

| Scene | Source | Views | Gaussians | PSNR (dB) | Feature residual, groups 1–4 |
|---|---|---:|---:|---:|---|
| snacks | 3D-OVS | 41 | 381k | 34.6 | 0.45 · 0.41 · 0.41 · 0.46 |
| room | 3D-OVS | 31 | 513k | 36.2 | 0.41 · 0.37 · 0.42 · 0.41 |
| sofa | 3D-OVS | 28 | 368k | 31.8 | 0.40 · 0.37 · 0.50 · 0.48 |
| bed | 3D-OVS | 37 | 800k | 30.8 | 0.41 · 0.35 · 0.48 · 0.42 |
| bench | 3D-OVS | 36 | 1.78M | 30.9 | 0.44 · 0.30 · 0.42 · 0.43 |
| lawn | 3D-OVS | 36 | 2.01M | 24.4 | 0.45 · 0.47 · 0.56 · 0.52 |
| custom desk | phone video | 68 | 105k | 36.0 | 0.60 · 0.51 · 0.56 · 0.55 |
| bottle | MVImgNet | 30 | 194k | 34.5 | 0.49 · 0.39 · 0.59 · 0.59 |

<sub>PSNR is on the training views at training resolution (no held-out split was used). Feature residual is the mean absolute error between rendered and target feature maps divided by the standard deviation of the target, so 0 is a perfect fit and about 0.8 is what predicting the mean would score.</sub>

Two observations follow. First, the feature fields explain a little over half of the target signal on every scene, with no systematic drop for the later groups even though groups 3 and 4 get half the iterations. Second, part of the residual cannot be removed and should not be: the targets are blocky 8-pixel patches upsampled bilinearly, and a field that respects object edges necessarily disagrees with them along every boundary. Combined with the loss curve above, the remaining gap is mostly under-training. The feature learning rate is that of the colour parameters and each stage ends before convergence.

### Segmentation accuracy

Four of the 3D-OVS scenes come with ground-truth masks for five views each, and the custom desk capture has hand-drawn masks for two views. The clusters carry no names, so they are matched to classes after the fact, in two ways:

- **Foreground / background.** The supporting surface is one class and every object is the other; each cluster is assigned to whichever side it overlaps most.
- **Multi-class.** Clusters are matched one-to-one to classes with the Hungarian algorithm on IoU.

| Scene | k | Foreground IoU | Background IoU | **FG/BG mIoU** | **Multi-class mIoU** |
|---|---:|---:|---:|---:|---:|
| room | 7 | 0.92 | 0.98 | **0.95** | 0.42 |
| sofa | 7 | 0.87 | 0.96 | **0.92** | 0.43 |
| lawn | 6 | 0.81 | 0.94 | **0.88** | 0.12 |
| bed | 8 | 0.76 | 0.88 | **0.82** | 0.34 |
| custom desk | 5 | 0.61 | 0.93 | **0.77** | 0.45 |
| *mean* | | 0.79 | 0.94 | **0.87** | **0.35** |

<p align="center"><img src="assets/evaluation.png" width="88%" alt="Input view, ground-truth masks and predicted clusters for four scenes"></p>

<sub>Each ground-truth class is drawn in the colour of the cluster it was matched to, so agreement shows as matching colours. Rows: room, sofa, bed, lawn.</sub>

Separating objects from their support works well on every scene. Telling the objects apart works for some and fails for others, and the per-class scores show the pattern:

| Segmented well | IoU | Missed | IoU |
|---|---:|---|---:|
| red bag (bed) | 0.91 | baseball (room) | 0.00 |
| Pikachu (sofa) | 0.90 | UNO cards (sofa) | 0.00 |
| rubber chicken (room) | 0.89 | red apple (lawn) | 0.00 |
| woven basket (room) | 0.71 | banana, camera (bed) | 0.00 |

Large objects with a distinctive appearance get a cluster of their own. Small objects are absorbed into a neighbour or into a generic "objects" cluster.

**Results reported in the thesis.** The thesis evaluated differently: the 12 feature channels were rendered to each view and the *pixels* were clustered into two groups, scored against hand-drawn masks ([`eval.ipynb`](sequential-training/eval.ipynb)).

| MVImgNet scene | Clustering | Binary mIoU |
|---|---|---:|
| `1a00dded` | K-Means | 0.587 |
| `1a00dded` | Mean-Shift | 0.761 |
| `1a010a38` | Mean-Shift | 0.727 |
| `140177ad` | Mean-Shift | 0.660 |
| `25014d3f` | Mean-Shift | 0.797 |
| *mean, Mean-Shift* | | **0.736** |

The thesis also reports about 0.30 multi-class mIoU on the custom desk scene. The post-hoc numbers above agree on both counts: strong binary separation, weak multi-class separation.

### Why multi-class segmentation falls short

<p align="center"><img src="assets/failure_modes.png" width="100%" alt="Segments of the bed, lawn and bench scenes showing background over-segmentation and merged objects"></p>

1. **Clusters are spent on background texture.** K-Means minimises variance, and the largest source of feature variance in these scenes is the background. The grid-patterned bed sheet and the lawn are each split into five clusters, leaving too few for the objects.
2. **Distinct objects share a descriptor.** In the leading PCA channels, "small manufactured object on a surface" is closer to itself than to anything else, so the bench toys and the lawn items collapse into one cluster even though they are far apart in space.
3. **Only 12 of 768 dimensions survive.** PCA to 64 and then truncation to 12 keeps the directions with the most variance, which are the ones that separate foreground from background, and discards the finer ones that separate object from object.
4. **Clustering ignores position.** Two Gaussians a metre apart with similar features are merged, and two halves of one object with different textures are split. Nothing in the objective asks segments to be spatially connected.
5. **Features are under-trained**, as discussed above.

Thin and reflective structures are a further, smaller issue: the transparent bottle and the glasses in the custom capture pick up features from whatever is seen through them.

## Getting started

### Requirements

- An NVIDIA GPU with CUDA 11.8 and a C++ compiler for the rasteriser extensions (developed on Windows 11 with an RTX 4090)
- [COLMAP](https://colmap.github.io/) and [ImageMagick](https://imagemagick.org/) on the `PATH`, for preprocessing
- Conda

### Installation

```sh
git clone https://github.com/kircova/Semantic-Seg-Gaussian-Splats.git
cd Semantic-Seg-Gaussian-Splats/sequential-training

conda env create -f environment.yml
conda activate gaussian_splatting
pip install scikit-learn open3d matplotlib
```

Download the DINO ViT-B/8 weights and place them where the extractor expects them:

```sh
mkdir -p dino-feature-extraction/ckpts
curl -L -o dino-feature-extraction/ckpts/dino_vitbase8_pretrain.pth \
  https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth
```

### Running the pipeline

All commands are run from `sequential-training/`. Five preprocessed 3D-OVS scenes are included under `input-scenes/`, so step 1 can be skipped for those.

**1. Structure from motion.** Put your photos in `<scene>/input/` and run:

```sh
python convert.py -s <scene> --resize
```

This produces undistorted images, the sparse COLMAP model and the downscaled copies `images_2`, `images_4`, `images_8`.

**2. DINO features.**

```sh
python dino-feature-extraction/extract.py \
  --dir_images <scene>/images_8 \
  --dir_dst    dino-feature-extraction/data
```

The result is written to `dino-feature-extraction/data/pca64/<scene name>.pt`.

**3. Point the data loader at the features.** The path is currently hard-coded. Edit line 75 of [`scene/dataset_readers.py`](sequential-training/scene/dataset_readers.py):

```python
dino_feats = torch.load("dino-feature-extraction/data/pca64/<scene name>.pt", weights_only=True)
```

**4. Train.**

```sh
python train.py -s <scene> -m output/<name>
```

Training runs the 25k schedule and saves `output/<name>/all_vars.pth`, which holds the Gaussians, their features and the training cameras.

**5. Cluster.**

```sh
python cluster.py --model_path output/<name>/all_vars.pth --save_path cluster-results/<name> --k 8
python cluster.py --model_path output/<name>/all_vars.pth --save_path cluster-results/<name> --mean_shift
```

### Reproducing the figures

```sh
# orbit renders (RGB, feature field, segments, one folder per cluster) + stats.json + labels.npy
python scripts/render_orbit.py output/<name>/all_vars.pth renders/<name> 8

# IoU against 3D-OVS style masks (segmentations/<view>/<class>.png)
python scripts/eval_iou.py output/<name>/all_vars.pth renders/<name>/labels.npy <scene>/segmentations iou.json

# remove cluster 6, recolour clusters 2 and 4
python scripts/edit_objects.py output/<name>/all_vars.pth renders/<name>/labels.npy renders/<name>_edit --remove 6 --recolor 2 4

# assemble labelled panels into a GIF (needs ffmpeg)
python scripts/make_gif.py out.gif 278 3 18 160 "renders/<name>/rgb:RGB" "renders/<name>/feat:Features" "renders/<name>/seg:Segments"
```

### Known rough edges

- The feature file path is hard-coded (step 3 above), and features are looked up as `<image name>.JPG`. For images with another extension, change the lookup a few lines below.
- The stage boundaries (10k / 15k / 20k / 22.5k) are fixed in `train.py`, so `--iterations` should be left at its default of 25,000.
- Training uses spherical-harmonics degree 0, so colour is view-independent, and renders at half the input resolution.
- `all_vars.pth` stores the training images and feature maps along with the model and is several gigabytes per scene. `*.pth` files are git-ignored.
- `cluster.py` opens an Open3D window when it finishes.

## Repository layout

```
├── sequential-training/            final system
│   ├── convert.py                  COLMAP + ImageMagick preprocessing
│   ├── dino-feature-extraction/    DINO ViT-B/8 extractor, PCA, feature visualisations
│   ├── train.py                    two-phase training schedule
│   ├── gaussian_renderer/          renderer with feature render modes
│   ├── scene/                      Gaussian model with per-Gaussian feature groups, data loading
│   ├── cluster.py                  K-Means / Mean-Shift and per-cluster .ply export
│   ├── eval.ipynb                  thesis evaluation notebook (binary mIoU)
│   ├── scripts/                    rendering, IoU, editing and GIF tools used for this page
│   ├── input-scenes/               preprocessed 3D-OVS scenes: bed, bench, lawn, room, snacks
│   ├── cluster-results/            exported segments for the scenes in the thesis
│   └── submodules/                 diff-gaussian-rasterization (stock), simple-knn
├── simultaneous-training/          first design: joint training with a modified CUDA rasteriser
└── assets/                         figures and animations
```

## Limitations and future work

- **Rasterise all feature channels at once.** An N-channel rasteriser would remove the three-at-a-time staging, allow all 64 PCA channels (or the raw 768) to be used, and make joint training of geometry and semantics practical.
- **Cluster with spatial context.** Adding position to the clustering distance, running connected components within a cluster, or using a graph cut over neighbouring Gaussians would address both the merged objects and the fragmented backgrounds.
- **Train features to convergence** with their own learning-rate schedule rather than a fixed iteration budget.
- **Language grounding.** Distilling CLIP or OpenSeg features alongside DINO would let segments be selected with text, as in LERF and 3D-OVS, instead of by cluster index.
- **Proper held-out evaluation**, with test views for PSNR and a comparison against the NeRF-based baselines (FFD, Semantic-NeRF, 3D-OVS) on their protocol.
- **Larger scenes.** ScanNet sequences were attempted for the thesis but produced impractically large models; they had to be subsampled to every tenth frame, and no ScanNet results are included here.

## Thesis

This repository accompanies the MSc thesis *Semantic Segmentation of Gaussian Splatting* (University College London, September 2024). The thesis describes a longer 32-channel schedule; the code released here trains 12 channels in 25k iterations, and it is this configuration that produced every result on this page.

```bibtex
@mastersthesis{kircova2024semanticgs,
  author = {K{\i}r{\c{c}}ova, Yusufhan},
  title  = {Semantic Segmentation of Gaussian Splatting},
  school = {University College London},
  year   = {2024},
  type   = {MSc thesis},
  note   = {Supervised by Lourdes Agapito}
}
```

## Acknowledgements and references

The code builds directly on the official [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) implementation. The training loop was informed by [Segmentation-In-Gaussian-Splatting](https://github.com/Harshavardhan-Pandurangan/Segmentation-In-Gaussian-Splatting) by Harshavardhan Pandurangan, and the feature extractor is adapted from [N3F](https://github.com/dichotomies/N3F).

1. Kerbl, Kopanas, Leimkühler, Drettakis. [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/). ACM TOG 42(4), 2023.
2. Caron et al. [Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294) (DINO). ICCV 2021.
3. Tschernezki, Laina, Larlus, Vedaldi. [Neural Feature Fusion Fields](https://arxiv.org/abs/2209.03494) (N3F). 3DV 2022.
4. Goel, Sirikonda, Saini, Narayanan. [Interactive Segmentation of Radiance Fields](https://arxiv.org/abs/2212.13545) (ISRF). CVPR 2023.
5. Kobayashi, Matsumoto, Sitzmann. [Decomposing NeRF for Editing via Feature Field Distillation](https://arxiv.org/abs/2205.15585). NeurIPS 2022.
6. Zhi, Laidlow, Leutenegger, Davison. [In-Place Scene Labelling and Understanding with Implicit Scene Representation](https://arxiv.org/abs/2103.15875) (Semantic-NeRF). ICCV 2021.
7. Liu et al. [Weakly Supervised 3D Open-vocabulary Segmentation](https://arxiv.org/abs/2305.14093) (3D-OVS dataset). NeurIPS 2023.
8. Yu et al. [MVImgNet: A Large-scale Dataset of Multi-view Images](https://arxiv.org/abs/2303.06042). CVPR 2023.
9. Dai et al. [ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes](https://arxiv.org/abs/1702.04405). CVPR 2017.
10. Schönberger, Frahm. [Structure-from-Motion Revisited](https://demuc.de/papers/schoenberger2016sfm.pdf) (COLMAP). CVPR 2016.

## License

Original code in this repository is released under the [MIT License](LICENSE). The 3D Gaussian Splatting code it builds on, including the rasteriser and viewer, remains under the [Inria / MPII non-commercial research licence](sequential-training/LICENSE.md). The included scenes belong to their respective datasets.
