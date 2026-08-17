import os
import numpy as np
import torch
import math
from PIL import Image
import lpips
from tqdm import tqdm

from src.model import NAFNet

def calculate_psnr(img1, img2):
    """Calculates Peak Signal-to-Noise Ratio (higher is better)."""
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(1.0 / math.sqrt(mse))

def calculate_ssim(img1, img2):
    """Calculates Structural Similarity Index (range 0 to 1, higher is better)."""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    mu1, mu2 = img1.mean(), img2.mean()
    sigma1_sq = ((img1 - mu1) ** 2).mean()
    sigma2_sq = ((img2 - mu2) ** 2).mean()
    sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
    
    ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
           ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim)

def load_image(path):
    if path.endswith('.npy'):
        img = np.load(path).astype(np.float32)
    else:
        img = np.array(Image.open(path), dtype=np.float32) / 255.0
    if img.ndim == 2:
        img = img[np.newaxis, :, :]  # [1, H, W]
    elif img.ndim == 3 and img.shape[-1] in [1, 3]:
        img = img.transpose(2, 0, 1)
    return img

def evaluate(val_lr_dir, val_gt_dir, weights_path="weights/best_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    
    model = NAFNet(in_channels=1, out_channels=1, width=32, 
                   enc_blk_nums=[2, 2, 4, 8], middle_blk_num=8, 
                   dec_blk_nums=[2, 2, 2, 2], scale=2).to(device)
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    # Load LPIPS metric (uses AlexNet feature backbone)
    loss_fn_vgg = lpips.LPIPS(net='alex').to(device)

    files = sorted([f for f in os.listdir(val_lr_dir) if f.endswith(('.npy', '.png'))])
    psnr_list, ssim_list, lpips_list = [], [], []

    print(f"Evaluating {len(files)} validation images...")
    with torch.no_grad():
        for fname in tqdm(files):
            lr_np = load_image(os.path.join(val_lr_dir, fname))
            gt_np = load_image(os.path.join(val_gt_dir, fname))

            lr_tensor = torch.from_numpy(lr_np).unsqueeze(0).to(device)
            gt_tensor = torch.from_numpy(gt_np).unsqueeze(0).to(device)

            pred_tensor = torch.clamp(model(lr_tensor), 0.0, 1.0)

            pred_np = pred_tensor.squeeze().cpu().numpy()
            gt_np_sq = gt_tensor.squeeze().cpu().numpy()

            # PSNR & SSIM
            psnr_list.append(calculate_psnr(pred_np, gt_np_sq))
            ssim_list.append(calculate_ssim(pred_np, gt_np_sq))

            # LPIPS (requires 3-channel input scaled [-1, 1])
            pred_3c = pred_tensor.repeat(1, 3, 1, 1) * 2.0 - 1.0
            gt_3c = gt_tensor.repeat(1, 3, 1, 1) * 2.0 - 1.0
            lp_score = loss_fn_vgg(pred_3c, gt_3c).item()
            lpips_list.append(lp_score)

    print("\n--- Validation Performance Summary ---")
    print(f"Mean PSNR:  {np.mean(psnr_list):.3f} dB  (Higher is better)")
    print(f"Mean SSIM:  {np.mean(ssim_list):.4f}     (Higher is better, max 1.0)")
    print(f"Mean LPIPS: {np.mean(lpips_list):.4f}     (Lower is better, min 0.0)")

if __name__ == "__main__":
    evaluate(
        val_lr_dir="C:/tata semicon/val/NoisyLR",
        val_gt_dir="C:/tata semicon/val/GT",
        weights_path="weights/best_model.pth"
    )