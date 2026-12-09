'''import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from skimage.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from models.extramlem import extraCNN
from utils.image_ops import normalise, sum_normalise
from utils.mlem import mlem_reco

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

base = "/scratch/bggjem001/pet_datasets"

#Loading test images (min-max normalised for CNN input compatibility)
test_ims_mm = np.load(f"{base}/datasets/brainweb_data.npy")
#test_ims_mm = np.array([normalise(im) for im in test_ims_raw])  # for CNN-related ops if needed

#Sum-normalised ground truth for metric comparison
test_ims_sn = np.array([sum_normalise(im) for im in test_ims_mm])

scale = 182*182

for i in range(19):

    test_ims = np.load(f"{base}/Ryan_Data/reco_{i}_182.npy")

    test_ims = test_ims[None, ...]  
    test_ims = np.rot90(test_ims, k=3, axes=(-2, -1)).copy()


    #Sum-normalised version of MLEM reconstructions for metric comparison
    test_ims = sum_normalise(test_ims)
    test_ims = test_ims * scale

    nxd = 182
    theta = np.linspace(0., 180., max(nxd, 180), endpoint=False)

    sinos.append(radon(test_ims[0], theta=theta, circle=True))
    test_ims_sn.append(test_ims)

sinos = np.array(sinos)
test_ims_sm = np.array(test_ims_sn)

n_ims = test_ims_sn.shape[0]

#Getting the MLEM iterations

it = 18

theta = np.linspace(0., 180., max(182, 180), endpoint=False)

mlem_test_raw = []

for sino in sinos:

    mlem_test_raws = mlem_reco(sino, theta, 12)
    #mlem_test_raw = np.load("/scratch/bggjem001/pet_datasets/Ryan_Data/reco_4_182.npy")
    mlem_test_raws = mlem_test_raws[None, ...] 
    #mlem_test_raw = np.rot90(mlem_test_raw, k=3, axes=(-2, -1)).copy()
    mlem_test_raw.append(mlem_test_raws)

mlem_test_raw = np.array(mlem_test_raw)

noise_levels = [0, 1.0, 2.0, 3.0] 

gt_dr = test_ims_sn.max(axis=(1, 2)) - test_ims_sn.min(axis=(1, 2))

ssim_mlem, ssim_extra = [], []
psnr_mlem, psnr_extra = [], []
nmse_mlem, nmse_extra = [], []

for noise in noise_levels:

    prefix = "clean" if noise == 0 else f"noisy{noise}"
    mlem_prefix = '' if noise == 0 else f"noisy{noise}_"
    #suffix = "_aug" if noise == 0 else ""

    #Loading MLEM test images
    mlem_test_raw = np.load(f"{base}/datasets/{mlem_prefix}mlem{it}_bw.npy")
    mlem_test_mm = np.array([normalise(im) for im in mlem_test_raw])

    #Sum-normalised version of MLEM reconstructions for metric comparison
    mlem_test_sn = np.array([sum_normalise(im) for im in mlem_test_raw])

    mlem_test_scaled = mlem_test_sn * scale

    #Loading the trained extra-CNN model
    model = extraCNN().to(device)
    model.load_state_dict(torch.load(f"/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/model_weights/{prefix}_extra{it}_unaug.pth", map_location=device))
    model.eval()

    with torch.no_grad():
        enhanced = []
        for im in mlem_test_scaled:
            x = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).float().to(device)
            out = model(x)
            enhanced.append(out.squeeze().cpu().numpy())

    enhanced = np.array([sum_normalise(im) for im in enhanced])

    #NMSE
    nmse_vals = []
    for i in range(n_ims):
        nmse_vals.append(mean_squared_error(test_ims_sn[i], mlem_test_sn[i]) / np.var(test_ims_sn[i]))
    nmse_mlem.append(np.mean(nmse_vals))

    #Getting SSIM vals for normal MLEM
    ssim_vals = []
    for i in range(n_ims):
        ssim_vals.append(ssim(test_ims_sn[i], mlem_test_sn[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))
    
    ssim_mlem.append(np.mean(ssim_vals))

    #Getting PSNR vals for normal MLEM
    psnr_vals = []
    for i in range(n_ims):
        psnr_vals.append(psnr(test_ims_sn[i], mlem_test_sn[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))
    
    psnr_mlem.append(np.mean(psnr_vals))

    #NMSE
    nmse_vals = []
    for i in range(n_ims):
        nmse_vals.append(mean_squared_error(test_ims_sn[i], enhanced[i]) / np.var(test_ims_sn[i]))
    nmse_extra.append(np.mean(nmse_vals))

    #SSIM for extra-CNN
    ssim_vals = []
    for i in range(n_ims):
        ssim_vals.append(ssim(test_ims_sn[i], enhanced[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))
    
    ssim_extra.append(np.mean(ssim_vals))

    #PSNR for extra-CNN
    psnr_vals = []
    for i in range(n_ims):
        psnr_vals.append(psnr(test_ims_sn[i], enhanced[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))
    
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
plt.savefig(f"{base}/Plots/metrics_vs_noise_testing_unaug_bw.png", dpi=300, bbox_inches='tight')
plt.show()'''

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from skimage.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from models.extramlem import extraCNN
from utils.image_ops import normalise, sum_normalise
from utils.mlem import mlem_reco

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

base = "/scratch/bggjem001/pet_datasets"

#Loading test images (min-max normalised for CNN input compatibility)
test_ims_sn = np.load(f"{base}/datasets/images_test_aug10.npy")
#test_ims_mm = np.array([normalise(im) for im in test_ims_raw])  # for CNN-related ops if needed

#Sum-normalised ground truth for metric comparison
#test_ims_sn = np.array([sum_normalise(im) for im in test_ims_mm])

scale = 182*182

'''for i in range(19):

    test_ims = np.load(f"{base}/Ryan_Data/reco_{i}_182.npy")

    test_ims = test_ims[None, ...]
    test_ims = np.rot90(test_ims, k=3, axes=(-2, -1)).copy()


    #Sum-normalised version of MLEM reconstructions for metric comparison
    test_ims = sum_normalise(test_ims)
    test_ims = test_ims * scale

    nxd = 182
    theta = np.linspace(0., 180., max(nxd, 180), endpoint=False)

    sinos.append(radon(test_ims[0], theta=theta, circle=True))
    test_ims_sn.append(test_ims)

sinos = np.array(sinos)
test_ims_sm = np.array(test_ims_sn)'''

n_ims = test_ims_sn.shape[0]

#Getting the MLEM iterations

it = 18

theta = np.linspace(0., 180., max(182, 180), endpoint=False)

'''mlem_test_raw = []

for sino in sinos:

    mlem_test_raws = mlem_reco(sino, theta, 12)
    #mlem_test_raw = np.load("/scratch/bggjem001/pet_datasets/Ryan_Data/reco_4_182.npy")
    mlem_test_raws = mlem_test_raws[None, ...]
    #mlem_test_raw = np.rot90(mlem_test_raw, k=3, axes=(-2, -1)).copy()
    mlem_test_raw.append(mlem_test_raws)

mlem_test_raw = np.array(mlem_test_raw)'''

noise_levels = [0, 1.0, 2.0, 3.0]

gt_dr = test_ims_sn.max(axis=(1, 2)) - test_ims_sn.min(axis=(1, 2))

ssim_mlem, ssim_extra, ssim_extra_aug = [], [], []  
psnr_mlem, psnr_extra, psnr_extra_aug = [], [], []
nmse_mlem, nmse_extra, nmse_extra_aug = [], [], []

for noise in noise_levels:

    prefix = "clean" if noise == 0 else f"noisy{noise}"
    mlem_prefix = '' if noise == 0 else f"noisy{noise}_"
    #suffix = "_aug" if noise == 0 else ""

    #Loading MLEM test images
    mlem_test_raw = np.load(f"{base}/datasets/{mlem_prefix}mlem{it}_test.npy")
    mlem_test_mm = np.array([normalise(im) for im in mlem_test_raw])

    #Sum-normalised version of MLEM reconstructions for metric comparison
    mlem_test_sn = np.array([sum_normalise(im) for im in mlem_test_raw])

    mlem_test_scaled = mlem_test_sn * scale

    #Loading the trained extra-CNN model
    model = extraCNN().to(device)
    model.load_state_dict(torch.load(f"/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/model_weights/{prefix}_extra{it}_unaug.pth", map_location=device))
    model.eval()

    with torch.no_grad():
        enhanced = []
        for im in mlem_test_scaled:
            x = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).float().to(device)
            out = model(x)
            enhanced.append(out.squeeze().cpu().numpy())

    enhanced = np.array([sum_normalise(im) for im in enhanced])

    #Loading the augmented extra-CNN model 
    model_aug = extraCNN().to(device)
    model_aug.load_state_dict(torch.load(f"/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/model_weights/{prefix}_extra{it}_aug10.pth", map_location=device))
    model_aug.eval()

    with torch.no_grad():
        enhanced_aug = []
        for im in mlem_test_scaled:
            x = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).float().to(device)
            out = model_aug(x)
            enhanced_aug.append(out.squeeze().cpu().numpy())

    enhanced_aug = np.array([sum_normalise(im) for im in enhanced_aug])

    #NMSE
    nmse_vals = []
    for i in range(n_ims):
        nmse_vals.append(mean_squared_error(test_ims_sn[i], mlem_test_sn[i]) / np.var(test_ims_sn[i]))
    nmse_mlem.append(nmse_vals)

    #Getting SSIM vals for normal MLEM
    ssim_vals = []
    for i in range(n_ims):
        ssim_vals.append(ssim(test_ims_sn[i], mlem_test_sn[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))

    ssim_mlem.append(ssim_vals)

    #Getting PSNR vals for normal MLEM
    psnr_vals = []
    for i in range(n_ims):
        psnr_vals.append(psnr(test_ims_sn[i], mlem_test_sn[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))

    psnr_mlem.append(psnr_vals)

    #NMSE
    nmse_vals = []
    for i in range(n_ims):
        nmse_vals.append(mean_squared_error(test_ims_sn[i], enhanced[i]) / np.var(test_ims_sn[i]))
    nmse_extra.append(nmse_vals)

    #SSIM for extra-CNN
    ssim_vals = []
    for i in range(n_ims):
        ssim_vals.append(ssim(test_ims_sn[i], enhanced[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))

    ssim_extra.append(ssim_vals)

    #PSNR for extra-CNN
    psnr_vals = []
    for i in range(n_ims):
        psnr_vals.append(psnr(test_ims_sn[i], enhanced[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))

    psnr_extra.append(psnr_vals)

    #NMSE for augmented extra-CNN
    nmse_vals = []
    for i in range(n_ims):
        nmse_vals.append(mean_squared_error(test_ims_sn[i], enhanced_aug[i]) / np.var(test_ims_sn[i]))
    nmse_extra_aug.append(nmse_vals)

    #SSIM for augmented extra-CNN
    ssim_vals = []
    for i in range(n_ims):
        ssim_vals.append(ssim(test_ims_sn[i], enhanced_aug[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))

    ssim_extra_aug.append(ssim_vals)

    #PSNR for augmented extra-CNN
    psnr_vals = []
    for i in range(n_ims):
        psnr_vals.append(psnr(test_ims_sn[i], enhanced_aug[i], data_range=test_ims_sn[i].max() - test_ims_sn[i].min()))

    psnr_extra_aug.append(psnr_vals)

    del  mlem_test_raw, mlem_test_sn, mlem_test_scaled, enhanced, model
    torch.cuda.empty_cache()

noise_levels = np.array(noise_levels)

#Save per-image metrics, shape (n_noise_levels, n_ims), so the plot can be redone without rerunning
np.savez(f"{base}/Plots/metrics_vs_noise_it{it}_nrm_aug_v_unaug.npz", noise_levels=noise_levels,
         ssim_mlem=ssim_mlem, ssim_extra=ssim_extra, ssim_extra_aug=ssim_extra_aug,
         psnr_mlem=psnr_mlem, psnr_extra=psnr_extra, psnr_extra_aug=psnr_extra_aug,
         nmse_mlem=nmse_mlem, nmse_extra=nmse_extra, nmse_extra_aug=nmse_extra_aug)


#Mean +/- std across test images, joined by lines, slightly offset in x so markers don't overlap
def plot_metric(ax, mlem, extra, ylabel):
    x = noise_levels*10
    for vals, dx, fmt, colour, mfc, label in [
            (mlem,      -0.6, 'o-', 'blue',      'white',     "MLEM"),
            (extra,      0.0, 's-', 'red',       'red',       "extra-CNN")]:
        vals = np.array(vals)
        ax.plot(x + dx, vals.mean(axis=1), f'{fmt}', color=colour,
                    mfc=mfc, markersize=5, lw=1, label=label)
    ax.set_xlabel("Relative Noise Level (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)


fig, axes = plt.subplots(1, 3, figsize=(15, 5))

plot_metric(axes[0], ssim_mlem, ssim_extra,  "SSIM")
plot_metric(axes[1], nmse_mlem, nmse_extra, "NMSE")
plot_metric(axes[2], psnr_mlem, psnr_extra, "PSNR")

axes[0].legend()   #CHANGED: one legend instead of three

for ax, tag in zip(axes, "abc"):   #NEW: panel labels
    ax.set_title(f"({tag})", loc="left", fontweight="bold")

plt.tight_layout()
plt.savefig(f"{base}/Plots/metrics_vs_noise_testing_nrm_aug_v_unaug.png", dpi=300, bbox_inches='tight')   #CHANGED: filename
plt.show()


