# Histo Diffusion (VAE + Slerp Baseline)

This folder is now dedicated exclusively to a single experiment:

1. Encode top and bottom histology slices with a VAE.
2. Interpolate both latents using Slerp.
3. Decode the interpolated latent to reconstruct the midpoint image.

The previous SwinIR/ControlNet/diffusion stack has been removed from this branch.

## Active files

- `model.py`
  - VAE-only interpolation core (`HistoVAEInterpolator`)
  - latent `slerp(...)`
  - `pad_to_multiple(...)` and `unpad(...)`
- `infer_slerp.py`
  - `single` mode: one pair (`top`, `bottom`) -> one midpoint
  - `batch` mode: adjacent-pair interpolation over a folder
- `eval_interpolation_metrics.py`
  - SSIM/MAE/MSE evaluation on top-mid-bottom triplets by gap

## Requirements

- Python 3.10+
- PyTorch
- diffusers
- Pillow
- numpy

Example:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers pillow numpy
```

## Single-pair inference

```powershell
python histo_diffusion/infer_slerp.py single \
  --img_top "C:/data/slice_00010.png" \
  --img_bottom "C:/data/slice_00012.png" \
  --out "C:/data/slice_00011_pred.png" \
  --vae_path "C:/checkpoints/vae_histo_best" \
  --alpha 0.5
```

If you do not provide `--vae_path`, the script loads `--model_id` (default: `stabilityai/sd-vae-ft-mse`).

## Batch inference (adjacent pairs)

```powershell
python histo_diffusion/infer_slerp.py batch \
  --input_dir "C:/data/zstack" \
  --out_dir "C:/data/out_mid" \
  --vae_path "C:/checkpoints/vae_histo_best" \
  --alpha 0.5
```

## Evaluation by gap

```powershell
python histo_diffusion/eval_interpolation_metrics.py \
  --data_root "C:/data/zstack" \
  --vae_path "C:/checkpoints/vae_histo_best" \
  --gaps "1,2,4,8" \
  --max_samples_per_gap 100 \
  --alpha 0.5 \
  --out_dir "./metrics_eval_vae_slerp"
```

## Notes

- Inputs are expected in RGB and converted to `[0,1]`.
- A reflect padding to multiples of 64 is applied before encoding.
- `alpha=0.5` gives the midpoint latent.
