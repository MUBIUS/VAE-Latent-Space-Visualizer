import matplotlib.pyplot as plt
import streamlit as st
import torch

from model import VAE
from utils import make_scatter_plot

st.set_page_config(page_title="VAE Latent Space Explorer", layout="wide")


@st.cache_resource
def load_model():
    model = VAE(latent_dim=2)
    model.load_state_dict(torch.load("vae_mnist.pth", map_location="cpu"))
    model.eval()
    return model


model = load_model()

# Sidebar controls
st.sidebar.title("Latent Space Controls")
st.sidebar.markdown(
    "Move the sliders to navigate the 2D latent space and generate a digit."
)

z1 = st.sidebar.slider(
    "z1  (controls style)", min_value=-4.0, max_value=4.0, value=0.0, step=0.1
)
z2 = st.sidebar.slider(
    "z2  (controls shape)", min_value=-4.0, max_value=4.0, value=0.0, step=0.1
)

st.sidebar.markdown("---")
st.sidebar.markdown("**What you're seeing:**")
st.sidebar.markdown(
    "Each dot in the scatter plot is a test image encoded "
    "into 2D. The white circle shows your current z position. "
    "The decoder generates a new image from that exact point."
)

# Main layout
st.title("VAE Latent Space Explorer")
st.caption("CSC801 - Advanced Artificial Intelligence | Mini Project")

col1, col2 = st.columns([2, 1], gap="large")

with col1:
    st.subheader("Latent space")
    fig = make_scatter_plot(model, highlight_z=[z1, z2])
    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.subheader("Generated digit")
    st.caption(f"Decoded from z = ({z1:.1f}, {z2:.1f})")

    z_tensor = torch.tensor([[z1, z2]], dtype=torch.float32)
    with torch.no_grad():
        generated = model.decode(z_tensor).view(28, 28).numpy()

    fig2, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(generated, cmap="gray", vmin=0, vmax=1)
    ax.axis("off")
    fig2.tight_layout(pad=0)
    st.pyplot(fig2)
    plt.close(fig2)

    st.markdown("---")
    st.markdown("**ELBO Loss = Reconstruction + KL Divergence**")
    st.latex(r"\mathcal{L} = \mathbb{E}[\log p(x|z)] - D_{KL}(q(z|x) \| p(z))")
    st.caption("The KL term forces the latent space to stay smooth and continuous.")
