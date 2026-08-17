import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset

class SemiconductorRestorationDataset(Dataset):
    def __init__(self, lr_dir, gt_dir=None, patch_size=128, scale=2, is_train=True):
        self.lr_dir = lr_dir
        self.gt_dir = gt_dir
        self.patch_size = patch_size
        self.scale = scale
        self.is_train = is_train
        self.file_names = sorted([
            f for f in os.listdir(lr_dir) 
            if f.endswith(('.npy', '.png', '.jpg')) and not f.startswith('.')
        ])

    def __len__(self):
        return len(self.file_names)

    def _load_file(self, path):
        if path.endswith('.npy'):
            img = np.load(path).astype(np.float32)
        else:
            from PIL import Image
            img = np.array(Image.open(path), dtype=np.float32) / 255.0
        
        if img.ndim == 2:
            img = img[np.newaxis, :, :]  # [1, H, W]
        elif img.ndim == 3 and img.shape[-1] in [1, 3]:
            img = img.transpose(2, 0, 1) # [C, H, W]
        return img

    def __getitem__(self, idx):
        fname = self.file_names[idx]
        lr_img = self._load_file(os.path.join(self.lr_dir, fname))

        if self.gt_dir is not None:
            gt_img = self._load_file(os.path.join(self.gt_dir, fname))
            
            if self.is_train:
                _, h_lr, w_lr = lr_img.shape
                ph = min(self.patch_size, h_lr)
                pw = min(self.patch_size, w_lr)
                
                top = random.randint(0, h_lr - ph)
                left = random.randint(0, w_lr - pw)
                
                lr_img = lr_img[:, top:top+ph, left:left+pw]
                gt_img = gt_img[:, top*self.scale:(top+ph)*self.scale, left*self.scale:(left+pw)*self.scale]

                # Geometric Augmentation
                if random.random() < 0.5:
                    lr_img = np.flip(lr_img, axis=2).copy()
                    gt_img = np.flip(gt_img, axis=2).copy()
                if random.random() < 0.5:
                    lr_img = np.flip(lr_img, axis=1).copy()
                    gt_img = np.flip(gt_img, axis=1).copy()
                k = random.randint(0, 3)
                if k > 0:
                    lr_img = np.rot90(lr_img, k, (1, 2)).copy()
                    gt_img = np.rot90(gt_img, k, (1, 2)).copy()

            return {
                "lr": torch.from_numpy(lr_img).float(),
                "gt": torch.from_numpy(gt_img).float(),
                "filename": fname
            }
        
        return {
            "lr": torch.from_numpy(lr_img).float(),
            "filename": fname
        }