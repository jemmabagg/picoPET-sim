'''import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from skimage.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from models.extramlem import extraCNN
from utils.image_ops import normalise, sum_normalise

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

base = "/scratch/bggjem001/pet_datasets"

#Loading test images (min-max normalised for CNN input compatibility)
#test_ims_sn = np.load(f"{base}/datasets/images_test_sn.npy")
test_ims_sn = np.load(f"{base}/Ryan_Data/truth_blurred_4_182.npy")

if test_ims_sn.ndim == 2:
    test_ims_sn = test_ims_sn[None, ...]  

test_ims_mm = np.array([normalise(im) for im in test_ims_raw])  # for CNN-related ops if needed

#Sum-normalised ground truth for metric comparison
test_ims_sn = np.array([sum_normalise(im) for im in test_ims_mm])

scale = 182*182

n_ims = test_ims_sn.shape[0]

#Getting the MLEM iterations

it = 9
noise_levels = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

global_dr = float(test_ims_sn.max() - test_ims_sn.min())

idx = 0              # the single slice from Ryan
display_noise = 0    # which trained model's output to visualise (0 = clean)

ssim_mlem, ssim_extra = [], []
psnr_mlem, psnr_extra = [], []
nmse_mlem, nmse_extra = [], []

for noise in noise_levels:

    prefix = "clean" if noise == 0 else f"noisy{noise}"
    mlem_prefix = '' if noise == 0 else f"noisy{noise}_"

    #Loading MLEM test images
    mlem_test_raw = np.load(f"{base}/Ryan_Data/reco_4_182.npy")

    if mlem_test_raw.ndim == 2:
        mlem_test_raw = mlem_test_raw[None, ...] 
    #mlem_test_mm = np.array([normalise(im) for im in mlem_test_raw])

    #Sum-normalised version of MLEM reconstructions for metric comparison
    mlem_test_sn = np.array([sum_normalise(im) for im in mlem_test_raw])

    mlem_test_scaled = mlem_test_sn * scale

    #Loading the trained extra-CNN model
    model = extraCNN().to(device)
    model.load_state_dict(torch.load(f"/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/model_weights/{prefix}_extra{it}_sn1.pth", map_location=device))
    model.eval()

    with torch.no_grad():
        enhanced = []
        for im in mlem_test_scaled:
            x = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).float().to(device)
            out = model(x)
            enhanced.append(out.squeeze().cpu().numpy())

    enhanced = np.array(enhanced) / scale

    # Capture GT / input / output for the comparison plot
    if noise == display_noise:
        gt_disp    = test_ims_sn[idx].copy()
        input_disp = mlem_test_sn[idx].copy()
        out_disp   = enhanced[idx].copy()

    #NMSE
    nmse_vals = []
    for i in range(n_ims):
        nmse_vals.append(mean_squared_error(test_ims_sn[i], mlem_test_sn[i]) / np.var(test_ims_sn[i]))
    nmse_mlem.append(np.mean(nmse_vals))

    #Getting SSIM vals for normal MLEM
    ssim_vals = []
    for i in range(n_ims):
        ssim_vals.append(ssim(test_ims_sn[i], mlem_test_sn[i], data_range=global_dr))

    ssim_mlem.append(np.mean(ssim_vals))

    #Getting PSNR vals for normal MLEM
    psnr_vals = []
    for i in range(n_ims):
        psnr_vals.append(psnr(test_ims_sn[i], mlem_test_sn[i], data_range=global_dr))

    psnr_mlem.append(np.mean(psnr_vals))

    #NMSE
    nmse_vals = []
    for i in range(n_ims):
        nmse_vals.append(mean_squared_error(test_ims_sn[i], enhanced[i]) / np.var(test_ims_sn[i]))
    nmse_extra.append(np.mean(nmse_vals))

    #SSIM for extra-CNN
    ssim_vals = []
    for i in range(n_ims):
        ssim_vals.append(ssim(test_ims_sn[i], enhanced[i], data_range=global_dr))

    ssim_extra.append(np.mean(ssim_vals))

    #PSNR for extra-CNN
    psnr_vals = []
    for i in range(n_ims):
        psnr_vals.append(psnr(test_ims_sn[i], enhanced[i], data_range=global_dr))

    psnr_extra.append(np.mean(psnr_vals))

    #Sanity check: confirm outliers no longer dominate the comparison
    print(f"noise={noise} | "
          f"GT sum mean: {test_ims_sn.sum(axis=(1,2)).mean():.4f} | "
          f"MLEM sum mean: {mlem_test_sn.sum(axis=(1,2)).mean():.4f} | "
          f"MLEM max: {mlem_test_sn.max():.6f} | "
          f"MLEM 99th pct: {np.percentile(mlem_test_sn, 99):.6f}")

    del  mlem_test_raw, mlem_test_sn, mlem_test_scaled, enhanced, model
    torch.cuda.empty_cache()

noise_levels = np.array(noise_levels)


fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].plot(noise_levels*10, ssim_mlem, 'bo', label="MLEM")
axes[0].plot(noise_levels*10, ssim_extra, 'ro', label="extra-CNN")
axes[0].set_xlabel("Relative Noise Level (%)")
axes[0].set_ylabel("SSIM")
axes[0].legend()

axes[1].plot(noise_levels*10, nmse_mlem, 'bo', label="MLEM")
axes[1].plot(noise_levels*10, nmse_extra, 'ro', label="extra-CNN")
axes[1].set_xlabel("Relative Noise Level (%)")
axes[1].set_ylabel("NMSE")
axes[1].legend()

axes[2].plot(noise_levels*10, psnr_mlem, 'bo', label="MLEM")
axes[2].plot(noise_levels*10, psnr_extra, 'ro', label="extra-CNN")
axes[2].set_xlabel("Relative Noise Level (%)")
axes[2].set_ylabel("PSNR")
axes[2].legend()

plt.tight_layout()
plt.savefig(f"/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/Plots/metrics_vs_noise_ryan.png", dpi=300, bbox_inches='tight')
plt.show()

# ---- GT / input / output comparison for Ryan's slice ----
vmax = max(gt_disp.max(), input_disp.max(), out_disp.max())

fig2, ax2 = plt.subplots(1, 3, figsize=(15, 5))
panels = [
    (gt_disp,    "Ground truth"),
    (input_disp, "MLEM input"),
    (out_disp,   f"extra-CNN output (noise={display_noise})"),
]
for a, (img, title) in zip(ax2, panels):
    m = a.imshow(img, cmap="magma", vmin=0, vmax=vmax)
    a.set_title(title)
    a.axis("off")
    fig2.colorbar(m, ax=a, fraction=0.046, pad=0.04)

fig2.suptitle("Ryan slice: extra-CNN reconstruction")
plt.tight_layout()
plt.savefig(f"/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/Plots/ryan_slice_gt_input_output.png", dpi=300, bbox_inches="tight")
plt.show()'''

"""
Diagnostic: does using a global data_range (over the whole stack) inflate SSIM/PSNR
compared with a per-slice data_range?

Memory-light: arrays are memory-mapped and slices are normalised one at a time,
so nothing larger than a single 182x182 slice is held in normalised form.

Run from the Final_Im_Workflow directory (so `utils` is importable):
    python ssim_dr_check.py
"""
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from utils.image_ops import sum_normalise

BASE = "/scratch/bggjem001/pet_datasets/datasets"
GT_PATH = f"{BASE}/brainweb_data.npy"
MLEM_PATH = f"{BASE}/mlem18_bw.npy"
SLICE = 45

gt_all = np.load(GT_PATH, mmap_mode="r")
mlem_all = np.load(MLEM_PATH, mmap_mode="r")
print(f"GT stack {gt_all.shape} {gt_all.dtype} | MLEM stack {mlem_all.shape} {mlem_all.dtype}")
assert gt_all.shape == mlem_all.shape, "GT and MLEM stacks differ in shape"

n = gt_all.shape[0]


def norm(im):
    """Per-slice sum-normalisation, float64 copy; returns None for empty slices."""
    im = np.asarray(im, dtype=np.float64)
    s = im.sum()
    if not np.isfinite(s) or s == 0:
        return None
    return sum_normalise(im)


# ---------- Pass 1: per-slice data ranges and the global range ----------
drs = np.full(n, np.nan)
brain_px = np.zeros(n, dtype=int)
empty = []
gmin, gmax = np.inf, -np.inf
for i in range(n):
    g = norm(gt_all[i])
    if g is None:
        empty.append(i)
        continue
    if not np.all(np.isfinite(g)):
        print(f"  WARNING: non-finite values in normalised GT slice {i}")
    drs[i] = g.max() - g.min()
    brain_px[i] = int((gt_all[i] > 0).sum())
    gmin, gmax = min(gmin, g.min()), max(gmax, g.max())

global_dr = gmax - gmin
valid = np.where(np.isfinite(drs))[0]
amax = int(np.nanargmax(drs))

print(f"\nEmpty GT slices (skipped): {len(empty)} {empty[:20]}{' ...' if len(empty) > 20 else ''}")
print(f"global_dr      = {global_dr:.4e}")
print(f"dr[{SLICE}]        = {drs[SLICE]:.4e}   (global/slice ratio = {global_dr / drs[SLICE]:.1f}x)")
print(f"median dr      = {np.nanmedian(drs):.4e}   (global/median ratio = {global_dr / np.nanmedian(drs):.1f}x)")
print(f"max-dr slice   = {amax}  with {brain_px[amax]} nonzero GT pixels "
      f"(slice {SLICE} has {brain_px[SLICE]})")

# ---------- Pass 2: SSIM / PSNR with both conventions ----------
ssim_g, ssim_p, psnr_g, psnr_p = [], [], [], []
for i in valid:
    g = norm(gt_all[i])
    m = norm(mlem_all[i])
    if m is None:
        continue
    ssim_g.append(ssim(g, m, data_range=global_dr))
    ssim_p.append(ssim(g, m, data_range=drs[i]))
    psnr_g.append(psnr(g, m, data_range=global_dr))
    psnr_p.append(psnr(g, m, data_range=drs[i]))
    if i == SLICE:
        print(f"\nSlice {SLICE}: SSIM global-dr = {ssim_g[-1]:.4f} | per-slice-dr = {ssim_p[-1]:.4f}")
        print(f"Slice {SLICE}: PSNR global-dr = {psnr_g[-1]:.2f} | per-slice-dr = {psnr_p[-1]:.2f}")

ssim_g, ssim_p = np.array(ssim_g), np.array(ssim_p)
psnr_g, psnr_p = np.array(psnr_g), np.array(psnr_p)

print(f"\nOver {len(ssim_p)} slices:")
print(f"  SSIM global-dr   : mean {ssim_g.mean():.4f}  median {np.median(ssim_g):.4f}")
print(f"  SSIM per-slice-dr: mean {ssim_p.mean():.4f}  median {np.median(ssim_p):.4f}")
print(f"  PSNR global-dr   : mean {psnr_g.mean():.2f}  median {np.median(psnr_g):.2f}")
print(f"  PSNR per-slice-dr: mean {psnr_p.mean():.2f}  median {np.median(psnr_p):.2f}")

# Effect of excluding slices with little brain (bottom quartile of brain pixel count)
bp = brain_px[valid][: len(ssim_p)]
thr = np.percentile(bp[bp > 0], 25)
keep = bp > thr
print(f"\nExcluding slices with <= {thr:.0f} brain pixels ({(~keep).sum()} slices dropped):")
print(f"  SSIM per-slice-dr: mean {ssim_p[keep].mean():.4f}  median {np.median(ssim_p[keep]):.4f}")