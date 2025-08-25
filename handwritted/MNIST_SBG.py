import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import warnings
import time


class SBG:
    def __init__(self, T, N, Xdata):
        self.T, self.N, self.Xdata = T, N, Xdata
        self.M_data, self.D = Xdata.shape
        self.dt = T / N
        self.tvec = np.linspace(0, T, N + 1)
        self.X_sq = np.sum(Xdata ** 2, axis=1) / (2.0 * T)

    def ftVE_batch(self, x_batch, t):
        diff = self.Xdata[None, :, :] - x_batch[:, None, :]  # (B, M_data, D)
        sq = np.sum(diff ** 2, axis=2)  # (B, M_data)
        Tm = max(self.T - t, 1e-8)
        p1 = sq / (2 * Tm)  # (B, M_data)
        p2 = self.X_sq[None, :]  # (1, M_data)
        logw = -p1 + p2
        logw -= np.max(logw, axis=1, keepdims=True)
        return np.exp(logw)[:, :, None]  # (B, M_data,1)

    def uVE_batch(self, x_batch, t):
        w = self.ftVE_batch(x_batch, t)  # (B, M_data,1)
        diff = self.Xdata[None, :, :] - x_batch[:, None, :]  # (B, M_data, D)
        num = np.sum(w * diff, axis=1) / self.M_data  # (B, D)
        denom = np.mean(w, axis=1) * (self.T - t)  # (B,1)
        denom = np.clip(denom, 1e-8, None)
        return num / denom  # (B, D)

    def sde_batch_with_snapshots(self, B, steps):
        x = np.random.randn(B, self.D)  # Initialize from standard normal distribution
        snapshots = {0: x.copy()}
        for i, t in enumerate(self.tvec[:-1], start=1):
            drift = self.uVE_batch(x, t) * self.dt
            noise = np.random.randn(B, self.D) * np.sqrt(self.dt)
            x = x + drift + noise
            if i in steps:
                snapshots[i] = x.copy()
        return snapshots


def main():
    start_time = time.time()

    warnings.filterwarnings('ignore')
    torch.manual_seed(123)

    # 1. Load MNIST and map to [-1,1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    ds = datasets.MNIST('./data', train=True, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(ds, batch_size=5000, shuffle=True)
    Xdata = next(iter(loader))[0].view(-1, 28 * 28).numpy()

    # 2. Initialize parallel SBG
    sbg = SBG(T=0.5, N=200, Xdata=Xdata)

    # 3. Batch generation with snapshots
    B = 16
    steps = [0, 25, 50, 75, 100, 125, 150, 200]  # 8 time points
    snaps = sbg.sde_batch_with_snapshots(B, steps)

    # 计算运行时间
    elapsed = time.time() - start_time
    print(f"Total runtime: {elapsed:.2f} seconds")

    # 4. Visualization in 2 rows × 4 columns
    plt.figure(figsize=(16, 8))  # Adjust figure size for 2×4 layout
    for i, step in enumerate(steps, 1):
        batch_img = (snaps[step] + 1) / 2  # Convert to [0,1]
        batch_img = np.clip(batch_img, 0, 1)
        tensor = torch.tensor(batch_img.reshape(-1, 1, 28, 28))
        grid = make_grid(tensor, nrow=4, normalize=False, padding=1)

        plt.subplot(2, 4, i)  # 2 rows, 4 columns
        plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap='gray')
        plt.title(f"Step {step}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    main()