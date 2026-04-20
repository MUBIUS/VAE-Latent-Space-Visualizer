# VAE Latent Space Visualizer

This project trains a **Variational Autoencoder (VAE)** on the **MNIST** dataset and provides a **Streamlit web app** to explore a 2D latent space and generate digits in real time.

## What this project is

This is a deep learning project that demonstrates:

- Variational Autoencoder architecture (encoder + decoder)
- Reparameterization trick: `z = mu + sigma * epsilon`
- ELBO optimization: reconstruction loss + KL divergence
- 2D latent space visualization with MNIST digit clusters
- Interactive generation of digits by moving latent sliders

## Demo behavior

After running the app, you can:

- view a 2D scatter plot of encoded test digits
- move `z1` and `z2` sliders in the sidebar
- see the selected latent point highlighted on the plot
- generate the corresponding digit image instantly

## Project structure

```text
Mini-Project/
├── app.py               # Streamlit app
├── model.py             # VAE architecture
├── train.py             # Training loop and ELBO loss
├── utils.py             # Data loading and latent scatter plot
├── requirements.txt     # Python dependencies
├── vae_mnist.pth        # Trained weights (created after training)
└── README.md
```

## Requirements

- Python 3.9+
- Windows / Linux / macOS

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## How to run

### 1) Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2) Train the VAE model

```bash
python train.py
```

This creates `vae_mnist.pth`.

### 3) Start the Streamlit app

```bash
python -m streamlit run app.py
```

Open in browser:

- [http://localhost:8501](http://localhost:8501)

## Quick Windows note

If `streamlit run app.py` does not work, use:

```bash
python -m streamlit run app.py
```

## Model summary

- **Input:** `28x28` MNIST image (flattened to `784`)
- **Encoder:** FC + ReLU -> `mu`, `logvar`
- **Latent:** 2 dimensions (for visualization)
- **Decoder:** FC + ReLU + Sigmoid -> reconstructed image
- **Loss:** Binary Cross Entropy + KL Divergence

## Example use cases

- Classroom demonstration of VAEs and latent spaces
- Viva explanation for ELBO and reparameterization
- Basic generative modeling baseline for MNIST

## Troubleshooting

- `vae_mnist.pth not found`  
  Run `python train.py` first.

- Slow scatter plot rendering  
  Lower sample count in `utils.py` (`n_samples=2000` -> `500`).

- Output digits look blurry  
  Common for 2D latent VAEs; increase latent dimensions for quality (but 2D visualization is lost).

## License

For academic use (CSC801 mini-project).
