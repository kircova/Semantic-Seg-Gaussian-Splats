# Sequential training

This folder holds the final system: two-phase training of 3D Gaussian splats (colour first, then DINO features with the geometry frozen), followed by clustering of the per-Gaussian features.

The method, results and full usage instructions are in the [main README](../readme.md). In short, from this folder:

```sh
python convert.py -s <scene> --resize                                    # COLMAP + resizing
python dino-feature-extraction/extract.py --dir_images <scene>/images_8  # DINO ViT-B/8 + PCA
# set the feature path on line 75 of scene/dataset_readers.py
python train.py -s <scene> -m output/<name>                              # 25k-iteration schedule
python cluster.py --model_path output/<name>/all_vars.pth --save_path cluster-results/<name> --k 8
```

`scripts/` contains the tools used to render the animations and compute the IoU numbers shown in the main README.

The original 3D Gaussian Splatting documentation is kept in [`GSREADME.md`](GSREADME.md).
