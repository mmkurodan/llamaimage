"""Decode the Java test's latents (latents.f32, [frames,4,64,64] UNet space) with the checkpoint's full VAE.

  python vae_sheet.py CHECKPOINT LATENTS OUT.png
"""
import sys

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

ck, lat, out = sys.argv[1:4]
x = torch.from_numpy(np.fromfile(lat, dtype="<f4").reshape(-1, 4, 64, 64))
vae = AutoencoderKL.from_single_file(ck, torch_dtype=torch.float32).eval()
frames = []
with torch.no_grad():
    for i in range(x.shape[0]):
        img = vae.decode(x[i:i + 1] / 0.18215).sample[0]
        frames.append(((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy())
sheet = np.concatenate(frames, axis=1)
Image.fromarray(sheet).save(out)
print("vae sheet", sheet.shape)
