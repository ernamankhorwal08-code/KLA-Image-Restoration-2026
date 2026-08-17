import os
import yaml
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.dataset import SemiconductorRestorationDataset
from src.model import NAFNet
from src.losses import CompositeLoss
from src.utils import calculate_psnr

def main(config_path="configs/default_config.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg["save_dir"], exist_ok=True)

    # Data Loaders
    train_dataset = SemiconductorRestorationDataset(
        lr_dir=cfg["train_lr_dir"], 
        gt_dir=cfg["train_gt_dir"],
        patch_size=cfg["patch_size"], 
        scale=cfg["scale"], 
        is_train=True
    )
    val_dataset = SemiconductorRestorationDataset(
        lr_dir=cfg["val_lr_dir"], 
        gt_dir=cfg["val_gt_dir"],
        scale=cfg["scale"], 
        is_train=False
    )
    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    # Model, Optimizer, Loss
    model = NAFNet(
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        width=cfg["width"],
        enc_blk_nums=cfg["enc_blk_nums"],
        middle_blk_num=cfg["middle_blk_num"],
        dec_blk_nums=cfg["dec_blk_nums"],
        scale=cfg["scale"]
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=float(cfg["min_lr"]))
    criterion = CompositeLoss(w_char=cfg["w_charbonnier"], w_ssim=cfg["w_ssim"], w_edge=cfg["w_edge"], channels=cfg["in_channels"]).to(device)

    best_psnr = 0.0

    print(f"Starting Training for {cfg['epochs']} Epochs on {device}...")
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['epochs']}"):
            lr = batch["lr"].to(device)
            gt = batch["gt"].to(device)

            optimizer.zero_grad()
            pred = model(lr)
            loss = criterion(pred, gt)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()

        # Validation Step
        model.eval()
        val_psnr = 0.0
        with torch.no_grad():
            for batch in val_loader:
                lr = batch["lr"].to(device)
                gt = batch["gt"].to(device)
                pred = torch.clamp(model(lr), 0.0, 1.0)
                val_psnr += calculate_psnr(pred, gt)
        
           # Replace this:
        # avg_psnr = val_psnr / len(val_loader)
        
        # With this safe calculation:
        if len(val_loader) > 0:
            avg_psnr = val_psnr / len(val_loader)
        else:
            avg_psnr = 0.0
            print("Warning: Validation dataset is empty! Please check your val_lr_dir path.")

        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            save_path = os.path.join(cfg["save_dir"], "best_model.pth")
            torch.save({"state_dict": model.state_dict(), "psnr": best_psnr, "config": cfg}, save_path)
            print(f">> Saved Best Model Checkpoint with PSNR: {best_psnr:.2f} dB")

if __name__ == "__main__":
    main()