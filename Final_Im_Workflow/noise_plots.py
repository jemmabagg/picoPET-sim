import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from skimage.transform import radon

from utils.noise_fcn import gaussian, scal_func

# Config
base = "/scratch/bggjem001/pet_datasets"
img_path = f"{base}/datasets/Unaugmented/images_test_sn.npy"   # <- your actual filename
n_angles = 180                                   # <- angles used in generation
theta = np.linspace(0., 180., n_angles, endpoint=False)
circle = True                                    # <- radon(circle=...) used in generation
img_index = 0
n_bins = 50
thresh_frac = 0.01      # bins below 1% of max excluded from the fit only

# Forward project one test image
imgs = np.load(img_path)
if imgs.ndim == 4:
    imgs = imgs[:, 0]
sino = radon(imgs[img_index], theta=theta, circle=circle)

# ----- Left plot: counts-per-bin distribution + Gaussian fit -----

counts_bin = sino.ravel()
populated = counts_bin[counts_bin > thresh_frac * counts_bin.max()]

bin_heights, bin_edges = np.histogram(populated, bins=n_bins)
bin_centres = bin_edges[:-1] + np.diff(bin_edges) / 2

mask = bin_heights > 0
x = bin_centres[mask]
y = bin_heights[mask]
sigma_w = np.sqrt(y)

A0 = y.max()
mu0 = np.average(x, weights=y)
sigma0 = np.sqrt(np.average((x - mu0) ** 2, weights=y))

popt, _ = curve_fit(
    gaussian, x, y,
    p0=[mu0, A0, sigma0],
    sigma=sigma_w,
    absolute_sigma=True,
    bounds=([x.min(), 0, 1e-9], [x.max(), np.inf, np.inf]),
    maxfev=20000,
)

mu_fit, A_fit, sigma_fit = popt
N = mu_fit

# Use the same bin width for the full histogram so the fit overlays correctly
width = np.diff(bin_edges)[0]
full_edges = np.arange(0, counts_bin.max() + width, width)

x_smooth = np.linspace(0, counts_bin.max(), 500)
gauss_curve = gaussian(x_smooth, *popt)

# ----- Right plot: relative noise (%) vs expected counts in representative bin -----

Nx = np.linspace((100.0 / 30.0) ** 2, 300, 500)   # 30% down to ~5.8%
rel_noise_pct = 100.0 / np.sqrt(Nx)

train_levels = np.array([10, 20, 30])
train_Nx = (100.0 / train_levels) ** 2             # 100, 25, 11.1

# ----- Plot -----

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Rescale left panel to expected counts at sigma_rel = 10%
ref_level = 10
x_ref = scal_func(ref_level, N)          # = 100 / N
counts_scaled = counts_bin * x_ref
edges_scaled = full_edges * x_ref
xs_scaled = x_smooth * x_ref
gauss_scaled = gaussian(xs_scaled, mu_fit * x_ref, A_fit, sigma_fit * x_ref)

axes[0].hist(counts_scaled, bins=edges_scaled, edgecolor="none")
axes[0].plot(xs_scaled, gauss_scaled, color="orange", linewidth=2,
             label=rf"Gaussian fit, $Nx$ = {mu_fit * x_ref:.0f}")
axes[0].set_xlabel(rf"Expected counts per bin at $\sigma_{{\mathrm{{rel}}}}$ = {ref_level}%")
axes[0].set_ylabel("Number of bins")
axes[0].legend()

# Right
axes[1].plot(Nx, rel_noise_pct, color="tab:blue", linewidth=1.5,
             label=r"$100/\sqrt{Nx}$")
axes[1].scatter(train_Nx, train_levels, color="red", s=40, zorder=3,
                label="Training noise levels")
axes[1].set_xlabel(r"Expected counts in representative bin, $Nx$")
axes[1].set_ylabel("Relative Noise (%)")
axes[1].set_ylim(0, 32)
axes[1].set_xlim(0, 300)
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{base}/Plots/fig_6_5_regenerated.png", dpi=200)
plt.show()

'''#Getting comparison plot

im_index = 33
theta = np.linspace(0., 180., max(182, 180), endpoint=False)

gt_images = np.load(f"{base}/datasets/images_train.npy")
gt_image = gt_images[im_index]

sino = radon(gt_image, theta=theta, circle=True)

mlem_image = mlem_reco(sino, theta, 100)

global_dr = float(gt_image.max() - gt_image.min())

nmse_val = mean_squared_error(gt_image, mlem_image) / np.var(gt_image)

ssim_val = ssim(gt_image, mlem_image, data_range=global_dr)

psnr_val = psnr(gt_image, mlem_image, data_range=global_dr)

plt.figure(figsize=(4,4))
plt.imshow(gt_image, cmap='hot')
plt.axis('off')
plt.title("Ground Truth Image")
plt.tight_layout()
plt.savefig(f"{base}/Plots/gt_image_{im_index}.png", dpi=200, bbox_inches="tight")
plt.show()

plt.figure(figsize=(4,4))
plt.imshow(mlem_image, cmap='hot')
plt.axis('off')
plt.title(f"MLEM (100 Iterations)\nNMSE: {nmse_val:.4f}  PSNR: {psnr_val:.4f}  SSIM: {ssim_val:.4f}")
plt.tight_layout()
plt.savefig(f"{base}/Plots/mlem_image_{im_index}.png", dpi=200, bbox_inches="tight")
plt.show()

angles = [30, 60, 90, 120, 180]
ssim_vals, nmse_vals, psnr_vals = [], [], []

for angle in angles:

    theta = np.linspace(0., 180., angle, endpoint=False)

    sino = radon(gt_image, theta=theta, circle=True)

    mlem_image = mlem_reco(sino, theta, 100)

    global_dr = float(gt_image.max() - gt_image.min())

    nmse_vals.append(mean_squared_error(gt_image, mlem_image) / np.var(gt_image))

    ssim_vals.append(ssim(gt_image, mlem_image, data_range=global_dr))

    psnr_vals.append(psnr(gt_image, mlem_image, data_range=global_dr))


#NMSE

plt.figure()
plt.scatter(angles, nmse_vals, color='red')
plt.xlabel("Number of Projection Angles")
plt.ylabel("NMSE Score")
plt.savefig(f"{base}/Plots/nmse_proj_angles.png", dpi=200, bbox_inches="tight")
plt.show()

#PSNR

plt.figure()
plt.scatter(angles, psnr_vals, color='green',)
plt.xlabel("Number of Projection Angles")
plt.ylabel("PSNR Score")
plt.savefig(f"{base}/Plots/psnr_proj_angles.png", dpi=200, bbox_inches="tight")
plt.show()

#SSIM

plt.figure()
plt.scatter(angles, ssim_vals)
plt.xlabel("Number of Projection Angles")
plt.ylabel("SSIM Score")
plt.savefig(f"{base}/Plots/ssim_proj_angles.png", dpi=200, bbox_inches="tight")
plt.show()'''