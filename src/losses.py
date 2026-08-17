import torch
import torch.nn as nn
import torch.nn.functional as F

class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps ** 2))

class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, channels=1):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        self.register_buffer("window", self._gaussian_window(window_size, channels))

    def _gaussian_window(self, size, channels, sigma=1.5):
        coords = torch.arange(size).float() - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = (g / g.sum()).unsqueeze(0)
        window_2d = g.t() @ g
        return window_2d.expand(channels, 1, size, size).contiguous()

    def forward(self, pred, target):
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        pad = self.window_size // 2
        mu_p = F.conv2d(pred, self.window, padding=pad, groups=self.channels)
        mu_t = F.conv2d(target, self.window, padding=pad, groups=self.channels)
        mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t
        sig_p2 = F.conv2d(pred * pred, self.window, padding=pad, groups=self.channels) - mu_p2
        sig_t2 = F.conv2d(target * target, self.window, padding=pad, groups=self.channels) - mu_t2
        sig_pt = F.conv2d(pred * target, self.window, padding=pad, groups=self.channels) - mu_pt
        ssim_map = ((2 * mu_pt + c1) * (2 * sig_pt + c2)) / ((mu_p2 + mu_t2 + c1) * (sig_p2 + sig_t2 + c2))
        return 1.0 - ssim_map.mean()

class EdgeLoss(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        kx = torch.tensor([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]])
        ky = kx.t()
        self.register_buffer("kx", kx.expand(channels, 1, 3, 3))
        self.register_buffer("ky", ky.expand(channels, 1, 3, 3))
        self.channels = channels

    def _sobel(self, x):
        gx = F.conv2d(x, self.kx, padding=1, groups=self.channels)
        gy = F.conv2d(x, self.ky, padding=1, groups=self.channels)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

    def forward(self, pred, target):
        return F.l1_loss(self._sobel(pred), self._sobel(target))

class CompositeLoss(nn.Module):
    def __init__(self, w_char=1.0, w_ssim=0.3, w_edge=0.1, channels=1):
        super().__init__()
        self.charbonnier = CharbonnierLoss()
        self.ssim = SSIMLoss(channels=channels)
        self.edge = EdgeLoss(channels=channels)
        self.w_char = w_char
        self.w_ssim = w_ssim
        self.w_edge = w_edge

    def forward(self, pred, target):
        l_char = self.charbonnier(pred, target)
        l_ssim = self.ssim(pred, target)
        l_edge = self.edge(pred, target)
        total = self.w_char * l_char + self.w_ssim * l_ssim + self.w_edge * l_edge
        return total