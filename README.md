# Generative Models: VAE and Latent Diffusion (DDPM)

Building generative models from scratch in PyTorch — a Variational Autoencoder (VAE) and a Denoising Diffusion Probabilistic Model (DDPM) operating in the latent space of a pretrained Stable Diffusion VAE.

## Overview

**Part 1 — Variational Autoencoder**
- Implemented encoder/decoder architecture with reparameterisation trick
- β-VAE loss (reconstruction log-likelihood + weighted KL divergence)
- Trained on MNIST (greyscale) and a hot dog image dataset (RGB)
- Latent space analysis: T-SNE visualisation of embeddings, linear interpolation between digits

**Part 2 — Latent Diffusion Model (DDPM)**
- Forward/reverse diffusion process with learnable noise schedules
- U-Net noise predictor operating in the latent space
- Uses Stable Diffusion 2's pretrained VAE (via HuggingFace) as the encoder/decoder backbone
- Generates novel hot dog images by denoising in the SD latent space

## Setup

Clone the repo and create a virtual environment:

```bash
git clone https://github.com/<your-username>/generative-models-vae-ddpm.git
cd generative-models-vae-ddpm
pip install -r requirements.txt
```

To register the environment as a Jupyter kernel:

```bash
pip install ipykernel
python -m ipykernel install --user --display-name "Python (dl_cw2)"
```

Then open `dl_cw2.ipynb` and select the `Python (dl_cw2)` kernel.

## Requirements

A CUDA-capable GPU is recommended for Part 2. The notebook will prompt for a HuggingFace access token to download the Stable Diffusion VAE weights.

## Not included

Model checkpoints and datasets are not tracked in this repo due to size. The notebook downloads or generates them at runtime.
