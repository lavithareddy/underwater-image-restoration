import numpy as np
import cv2
from skimage import color, exposure, img_as_float, img_as_ubyte
from skimage.restoration import denoise_tv_chambolle
from scipy import ndimage as ndi

def read_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def save_image(path, img):
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img_bgr)

def white_balance_gray_world(img):
    img = img_as_float(img)
    mean_rgb = img.mean(axis=(0,1))
    scale = mean_rgb.mean() / (mean_rgb + 1e-6)
    img_balanced = img * scale
    return np.clip(img_balanced, 0, 1)

def estimate_noise_sigma(gray):
    lap = ndi.laplace(gray)
    sigma = 1.4826 * np.median(np.abs(lap - np.median(lap)))
    return np.clip(sigma, 0.001, 0.2)

def variational_restore(img, sigma):
    base = 0.08
    weight = base + 8.0 * sigma
    restored = np.zeros_like(img)
    for i in range(3):
        restored[:,:,i] = denoise_tv_chambolle(img[:,:,i], weight=weight)
    return np.clip(restored, 0, 1)

def enhance_color_clahe(img):
    lab = color.rgb2lab(img)
    L = lab[:,:,0] / 100.0
    L_eq = exposure.equalize_adapthist(L, clip_limit=0.02)
    lab[:,:,0] = L_eq * 100
    enhanced = color.lab2rgb(lab)
    enhanced[:,:,0] = np.clip(enhanced[:,:,0] * 1.05, 0, 1) # red boost
    return np.clip(enhanced, 0, 1)

def unsharp_mask(img, radius=1.0, amount=0.6):
    blurred = ndi.gaussian_filter(img, sigma=(radius, radius, 0))
    mask = img - blurred
    sharpened = np.clip(img + amount * mask, 0, 1)
    return sharpened
