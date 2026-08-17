import argparse
import os
import time
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.dataset import SemiconductorRestorationDataset
from src.model import NAFNet

def run_inference():
    parser = argparse.ArgumentParser(description="KLA Hackathon 2026 Image Restoration Inference Pipeline")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing test NoisyLR images")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save restored images")
    parser.add_argument("--weights", type=str, default="weights/best_model.pth", help="Trained weights checkpoint")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Config file path")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Start End-to-End Timer (Including loading and I/O)
    start_total_time = time.perf_counter()

    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {"in_channels": 1, "out_channels": 1, "width": 32, "enc_blk_nums": [2, 2, 4, 8], "middle_blk_num": 8, "dec_blk_nums": [2, 2, 2, 2], "scale": 2}

    model = NAFNet(
        in_channels=cfg.get("in_channels", 1),
        out_channels=cfg.get("out_channels", 1),
        width=cfg.get("width", 32),
        enc_blk_nums=cfg.get("enc_blk_nums", [2, 2, 4, 8]),
        middle_blk_num=cfg.get("middle_blk_num", 8),
        dec_blk_nums=cfg.get("dec_blk_nums", [2, 2, 2, 2]),
        scale=cfg.get("scale", 2)
    ).to(device)

    checkpoint = torch.load(args.weights, map_location=device)
    if "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    test_dataset = SemiconductorRestorationDataset(lr_dir=args.input_dir, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    with torch.no_grad():
        for batch in test_loader:
            lr_tensors = batch["lr"].to(device)
            filenames = batch["filename"]

            # Forward pass & Output clipping
            restored = torch.clamp(model(lr_tensors), 0.0, 1.0)
            preds_np = restored.cpu().numpy()

            for i, fname in enumerate(filenames):
                out_path = os.path.join(args.output_dir, fname)
                pred_img = preds_np[i].squeeze(0)  # [H, W]

                if fname.endswith('.npy'):
                    np.save(out_path, pred_img)
                else:
                    from PIL import Image
                    save_img = (pred_img * 255.0).round().astype(np.uint8)
                    Image.fromarray(save_img).save(out_path)

    total_time = time.perf_counter() - start_total_time
    print("=" * 60)
    print(f"Restoration Complete. Total Images Processed: {len(test_dataset)}")
    print(f"End-to-End Elapsed Time: {total_time:.3f} s")
    print(f"Throughput: {total_time / max(len(test_dataset), 1):.4f} s/image")
    print("=" * 60)

if __name__ == "__main__":
    run_inference()