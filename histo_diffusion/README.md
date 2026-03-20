# Histo Diffusion (Interpolation Only)

This folder contains only the interpolation workflow for histological slice reconstruction.

## Active files

- `train_interpolation_diffusion.py`: stage-2 interpolation training and DID recursive inference.
- `infer_slerp.py`: pairwise Slerp interpolation inference between top/bottom slices.
- `model.py`: shared frozen diffusion backbone (VAE, UNet, text encoder, scheduler), frozen SwinIR prior loader, and trainable IRControlNet.

## 1) Requirements

- Python 3.10+
- PyTorch with CUDA (recommended)
- `lightning`, `diffusers`, `transformers`, `Pillow`, `numpy`
- KAIR SwinIR code available and checkpoint `.pth`

Example install:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install lightning diffusers transformers pillow numpy
```

## 2) Environment variable

`model.py` expects `KAIR_ROOT` to point to the folder that contains `models/network_swinir.py`.

PowerShell:

```powershell
$env:KAIR_ROOT = "C:/Users/Estudiante/Downloads/3D-Reconstruction-Histological-Imaging/KAIR"
```

## 3) Expected training data format (interpolation)

`train_interpolation_diffusion.py` reads a flat or recursive folder of images and parses numeric IDs from filenames.

Example:

```text
train_slices/
  slice_00001_HE_full.png
  slice_00002_HE_full.png
  ...
val_slices/
  slice_00001_HE_full.png
  slice_00002_HE_full.png
  ...
```

The script builds triplets `(top, mid, bottom)` with gaps defined by `--train_gaps` and `--val_gaps`.

## 4) Train interpolation model

From repository root:

```powershell
python histo_diffusion/train_interpolation_diffusion.py train \
  --train_root "C:/data/histo/train_slices" \
  --val_root "C:/data/histo/val_slices" \
  --swinir_ckpt "C:/data/checkpoints/70000_G.pth" \
  --model_id "sd2-community/stable-diffusion-2-1" \
  --train_gaps "1-15" \
  --val_gaps "1-15" \
  --batch_size 1 \
  --num_workers 4 \
  --train_crop_size 0 \
  --val_crop_size 0 \
  --max_steps 205000 \
  --lr 1e-4 \
  --precision 32 \
  --val_check_interval 2000 \
  --save_every_n_steps 10000 \
  --save_top_k 1 \
  --save_last
```

Notes:

- `--train_gaps` accepts ranges/lists, for example: `1-3,5,8`.
- Use lower `--batch_size` if VRAM is limited.

## 5) Recursive DID inference (fill all missing indices)

```powershell
python histo_diffusion/train_interpolation_diffusion.py infer_did \
  --checkpoint "C:/data/checkpoints/interp.ckpt" \
  --swinir_ckpt "C:/data/checkpoints/70000_G.pth" \
  --model_id "sd2-community/stable-diffusion-2-1" \
  --start_img "C:/data/endpoints/slice_00000_HE_full.png" \
  --end_img "C:/data/endpoints/slice_00020_HE_full.png" \
  --start_index 0 \
  --end_index 20 \
  --out_dir "C:/data/results_did" \
  --steps 50 \
  --alpha 0.5 \
  --seed 42 \
  --name_pad 5 \
  --name_suffix "_HE_full" \
  --ext "png"
```

This recursively generates midpoint slices (10, then 5/15, then 2/7/12/17, etc.) until all integer positions are filled.

## 6) Pairwise Slerp inference

```powershell
python histo_diffusion/infer_slerp.py \
  --img_top "C:/data/endpoints/slice_00100_HE_full.png" \
  --img_bottom "C:/data/endpoints/slice_00102_HE_full.png" \
  --checkpoint "C:/data/checkpoints/interp.ckpt" \
  --swinir_ckpt "C:/data/checkpoints/70000_G.pth" \
  --out "C:/data/results/mid_00101.png" \
  --alpha 0.5 \
  --steps 50 \
  --seed 42
```

## 7) Quick troubleshooting

- `Set KAIR_ROOT...` error: set `$env:KAIR_ROOT` correctly.
- OOM on GPU: reduce image size, use tiling options in `infer_slerp.py`, or lower batch size.
- Missing triplets: confirm filenames include numeric IDs and that selected gaps are valid for your index range.
