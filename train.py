import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import VAE


def elbo_loss(x_recon, x, mu, logvar):
    """
    ELBO = Reconstruction loss + KL Divergence
    KL(q(z|x) || p(z)) = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    """
    recon_loss = F.binary_cross_entropy(x_recon, x.view(-1, 784), reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Data
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

    # Model
    model = VAE(latent_dim=2).to(device)
    optimizer = Adam(model.parameters(), lr=1e-3)

    # Training loop
    epochs = 10
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            x_recon, mu, logvar = model(x)
            loss = elbo_loss(x_recon, x, mu, logvar)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader.dataset)
        print(f"Epoch {epoch:02d}/{epochs} - Loss: {avg_loss:.2f}")

    # Save weights
    torch.save(model.state_dict(), "vae_mnist.pth")
    print("Model saved to vae_mnist.pth")


if __name__ == "__main__":
    train()
