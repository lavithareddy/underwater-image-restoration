from skimage import io, img_as_float
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

ref = img_as_float(io.imread("testimages/input1.jpg"))
restored = img_as_float(io.imread("results/output1.jpg"))

print("PSNR:", psnr(ref, restored))
print("SSIM:", ssim(ref, restored, multichannel=True))
