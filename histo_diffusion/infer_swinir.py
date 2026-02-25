import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

from model import load_swinir


def psnr(img1, img2):
    """Calculate PSNR between two images in [0,1] range"""
    mse = F.mse_loss(img1, img2, reduction="none")
    mse = mse.mean(dim=(1, 2, 3))
    return 10.0 * torch.log10(1.0 / (mse + 1e-10))


def save_image(tensor, path):
    """Save tensor as image"""
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    img = (tensor * 255.0).round().to(torch.uint8)
    img = img.permute(1, 2, 0).numpy()
    Image.fromarray(img).save(path)


def load_image(path):
    """Load image as tensor"""
    img = Image.open(path).convert("RGB")
    return T.ToTensor()(img)


def main():
    parser = argparse.ArgumentParser(description="Inference using only SwinIR model")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory with LR images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save SR images")
    parser.add_argument("--swinir_ckpt", type=str, required=True, help="Path to SwinIR checkpoint")
    parser.add_argument("--gt_dir", type=str, default=None, help="Optional: GT HR images for metrics")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for processing")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load SwinIR model
    print(f"Loading SwinIR from {args.swinir_ckpt}")
    swinir = load_swinir(args.swinir_ckpt).to(device)
    swinir.eval()

    # Get list of images
    image_files = sorted([f for f in os.listdir(args.input_dir) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))])
    
    if len(image_files) == 0:
        print(f"No images found in {args.input_dir}")
        return

    print(f"Found {len(image_files)} images to process")

    total_psnr = []
    
    with torch.no_grad():
        for i in range(0, len(image_files), args.batch_size):
            batch_files = image_files[i:i + args.batch_size]
            
            # Load batch of LR images
            lr_images = []
            for fname in batch_files:
                lr_path = os.path.join(args.input_dir, fname)
                lr_img = load_image(lr_path)
                lr_images.append(lr_img)
            
            lr_batch = torch.stack(lr_images).to(device)
            
            # Process with SwinIR
            sr_batch = swinir(lr_batch).clamp(0.0, 1.0)
            
            # Calculate metrics if GT available
            if args.gt_dir:
                hr_images = []
                for fname in batch_files:
                    hr_path = os.path.join(args.gt_dir, fname)
                    if os.path.exists(hr_path):
                        hr_img = load_image(hr_path)
                        hr_images.append(hr_img)
                    else:
                        print(f"Warning: GT image {fname} not found")
                        hr_images.append(torch.zeros_like(sr_batch[0]))
                
                hr_batch = torch.stack(hr_images).to(device)
                batch_psnr = psnr(sr_batch, hr_batch).cpu()
                total_psnr.extend(batch_psnr.tolist())
            
            # Save images
            for j, fname in enumerate(batch_files):
                output_path = os.path.join(args.output_dir, fname)
                save_image(sr_batch[j], output_path)
            
            print(f"Processed {min(i + args.batch_size, len(image_files))}/{len(image_files)}")
    
    print(f"\nProcessing complete! Images saved to {args.output_dir}")
    
    if total_psnr:
        avg_psnr = sum(total_psnr) / len(total_psnr)
        print(f"Average PSNR: {avg_psnr:.4f} dB")


if __name__ == "__main__":
    main()
