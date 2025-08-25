import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import warnings
import time


class SBG:
    """Schrödinger Bridge Generator implementation using stochastic differential equations"""

    def __init__(self, T, N, Xdata, xs=0.0, gamma_p=1.0):
        """
        Initialize the SBG model

        Args:
            T: Total time duration
            N: Number of time steps
            Xdata: Training data matrix (M samples × D dimensions)
            xs: Starting point (default 0)
            gamma_p: Gamma parameter for the exponential decay
        """
        self.T, self.N, self.Xdata = T, N, Xdata
        self.M_data, self.D = Xdata.shape
        self.dt = T / N
        self.tvec = np.linspace(0, T, N + 1)
        self.xs = xs
        self.gamma_p = gamma_p
        # Numerical stability parameters
        self.eps = 1e-8

    def beta(self, t):
        """Time-dependent beta function"""
        return self.gamma_p * np.exp(-self.gamma_p * t)

    def gamma_ts(self, t, s):
        """Gamma transition function between times t and s"""
        exponent = -0.5 * (np.exp(-self.gamma_p * t) - np.exp(-self.gamma_p * s))
        return np.exp(np.clip(exponent, -50, 50))  # Prevent exponential overflow

    def F_weight(self, t, x):
        """Compute the importance weights for drift calculation"""
        γ0 = self.gamma_ts(0.0, self.T)
        γ = self.gamma_ts(t, self.T)

        # Numerical stability clipping
        one0 = np.clip(1 - γ0 ** 2, self.eps, 1 - self.eps)
        one1 = np.clip(1 - γ ** 2, self.eps, 1 - self.eps)

        term1 = np.sum((self.Xdata - self.xs * γ0) ** 2, axis=1) / (2 * one0)
        term2 = np.sum((self.Xdata - x[None, :] * γ) ** 2, axis=1) / (2 * one1)

        # Log-space computation for numerical stability
        log_weights = term1 - term2
        log_weights -= np.max(log_weights)  # Numerical stabilization
        weights = np.exp(log_weights)
        return weights / (np.sum(weights) + self.eps)  # Normalized weights

    def alpha_star(self, t, x):
        """Compute the optimal drift term"""
        βt = self.beta(t)
        γ = self.gamma_ts(t, self.T)
        one1 = np.clip(1 - γ ** 2, self.eps, 1 - self.eps)

        F = self.F_weight(t, x)
        num = np.sum((self.Xdata - x[None, :] * γ) * F[:, None], axis=0)
        den = np.sum(F) + self.eps
        return βt * γ * num / one1

    def sde_batch_with_snapshots(self, B, steps):
        """
        Run the batch SDE simulation with intermediate snapshots

        Args:
            B: Batch size
            steps: List of time steps to capture snapshots

        Returns:
            Dictionary of snapshots at specified time steps
        """
        # Initialize with clipped random values
        x = np.clip(np.random.randn(B, self.D), -3, 3)
        snapshots = {0: x.copy()}

        for i, t in enumerate(self.tvec[:-1], start=1):
            βt = self.beta(t)
            # Vectorized drift computation
            A = np.array([self.alpha_star(t, xi) for xi in x])

            drift = (-0.5 * βt * x + A) * self.dt
            noise = np.random.randn(B, self.D) * np.sqrt(βt * self.dt)

            x = np.clip(x + drift + noise, -5, 5)  # Maintain numerical stability
            if i in steps:
                snapshots[i] = x.copy()
        return snapshots


def main():
    """Main execution function for MNIST generation demo"""
    start_time = time.time()
    warnings.filterwarnings('ignore')
    torch.manual_seed(123)
    np.random.seed(123)

    # MNIST data loading and preprocessing
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    ds = datasets.MNIST('./data', train=True, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(ds, batch_size=5000, shuffle=True)
    Xdata = next(iter(loader))[0].view(-1, 28 * 28).numpy()

    # Initialize SBG with adjusted parameters
    sbg = SBG(T=1.0, N=200, Xdata=Xdata, xs=0.0, gamma_p=0.5)

    # Run batch generation
    B = 16
    steps = [0, 25, 50, 75, 100, 125, 150, 200]
    snaps = sbg.sde_batch_with_snapshots(B, steps)

    # Visualization
    plt.figure(figsize=(16, 8))
    for idx, step in enumerate(steps, 1):
        imgs = (snaps[step] + 1) / 2  # Normalize from [-1,1] to [0,1]
        imgs = np.clip(imgs, 0, 1)  # Ensure valid pixel range

        tensor = torch.tensor(imgs.reshape(-1, 1, 28, 28).astype(np.float32))
        grid = make_grid(
            tensor,
            nrow=4,
            normalize=True,
            scale_each=True,
            padding=1
        )

        plt.subplot(2, 4, idx)
        plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap='gray', vmin=0, vmax=1)
        plt.title(f"Step {step}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()
    print(f"Total runtime: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()