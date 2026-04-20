import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_test_loader(n_samples=2000):
    transform = transforms.ToTensor()
    test_data = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )
    return DataLoader(test_data, batch_size=n_samples, shuffle=True)


def encode_test_samples(model, n_samples=2000):
    """Returns (z_points, labels) for n_samples test images."""
    model.eval()
    loader = get_test_loader(n_samples)
    x, labels = next(iter(loader))
    with torch.no_grad():
        mu, _ = model.encode(x.view(-1, 784))
    return mu.numpy(), labels.numpy()


def make_scatter_plot(model, highlight_z=None):
    """
    Generates a 2D scatter plot of the latent space.
    Each point is a test image, colored by its digit class.
    Optionally marks a specific z point (from the sliders).
    """
    z_points, labels = encode_test_samples(model, n_samples=2000)

    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.cm.get_cmap("tab10", 10)

    scatter = ax.scatter(
        z_points[:, 0],
        z_points[:, 1],
        c=labels,
        cmap=cmap,
        alpha=0.6,
        s=10,
        linewidths=0,
    )

    # Colorbar legend
    cbar = fig.colorbar(scatter, ax=ax, ticks=range(10))
    cbar.set_label("Digit class", fontsize=10)
    cbar.ax.set_yticklabels([str(i) for i in range(10)])

    # Highlight the selected latent point from sliders
    if highlight_z is not None:
        ax.scatter(
            highlight_z[0],
            highlight_z[1],
            c="white",
            edgecolors="black",
            s=120,
            zorder=5,
            linewidths=1.5,
            label=f"z = ({highlight_z[0]:.1f}, {highlight_z[1]:.1f})",
        )
        ax.legend(fontsize=9, loc="upper right")

    ax.set_xlabel("z1", fontsize=11)
    ax.set_ylabel("z2", fontsize=11)
    ax.set_title("Latent space - MNIST test set", fontsize=12)
    ax.grid(True, alpha=0.2, linewidth=0.5)
    fig.tight_layout()
    return fig
