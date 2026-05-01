import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Reload images to ensure availability
ir = Image.open('M3FD_20/ir/00922.png').convert('L')
vis = Image.open('M3FD_20/vi/00922.png').convert('L')

ir_np = np.array(ir, dtype=np.float32) / 255.0
vis_np = np.array(vis, dtype=np.float32) / 255.0

# --- Frequency Feature (FFT magnitude) ---
def fft_feature(x):
    f = np.fft.fft2(x)
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    mag = np.log1p(mag)  # log scale to improve visibility
    return mag

F_fre_ir = fft_feature(ir_np)
F_fre_vis = fft_feature(vis_np)
F_fre = np.maximum(F_fre_ir, F_fre_vis)
F_fre = (F_fre - F_fre.min()) / (F_fre.max() - F_fre.min())

# --- Spatial Feature (Sobel edge) ---
from scipy.ndimage import sobel
def spatial_feature(x):
    sx = sobel(x, axis=0)
    sy = sobel(x, axis=1)
    edge = np.hypot(sx, sy)
    return edge

F_spa_ir = spatial_feature(ir_np)
F_spa_vis = spatial_feature(vis_np)
F_spa = np.maximum(F_spa_ir, F_spa_vis)
F_spa = (F_spa - F_spa.min()) / (F_spa.max() - F_spa.min())

# Normalize visible & IR
vis_norm = (vis_np - vis_np.min()) / (vis_np.max() - vis_np.min())
ir_norm = (ir_np - ir_np.min()) / (ir_np.max() - ir_np.min())

# Plot Jet pseudo-color maps
fig, ax = plt.subplots(4, 1, figsize=(10, 20))

ax[0].imshow(vis_norm, cmap='jet')
ax[0].set_title("(a) Visible — Jet Pseudo-color")
ax[0].axis('off')

ax[1].imshow(ir_norm, cmap='jet')
ax[1].set_title("(b) Infrared — Jet Pseudo-color")
ax[1].axis('off')

ax[2].imshow(F_fre, cmap='jet')
ax[2].set_title("(c) Frequency Feature F_fre — Jet Pseudo-color")
ax[2].axis('off')

ax[3].imshow(F_spa, cmap='jet')
ax[3].set_title("(d) Spatial Feature F_spa — Jet Pseudo-color")
ax[3].axis('off')

plt.tight_layout()

