'''import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from models.mlem_dataset import MLEMDataset
from models.extramlem import extraCNN
from utils.image_ops import normalise, sum_normalise

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

base = "/scratch/bggjem001/pet_datasets"

#Loading test images
test_ims_mm = np.load(f"{base}/datasets/brainweb_data.npy")
#test_ims_mm = np.array([normalise(im) for im in test_ims_raw])  # for CNN-related ops if needed

#Sum-normalised ground truth for metric comparison
test_ims_sn = np.array([sum_normalise(im) for im in test_ims_mm])

n_ims = test_ims_sn.shape[0]
scale = 182*182

#Getting the MLEM iterations

save_every = 6
iterations = list(range(save_every, 31, save_every))
noise_levels = [0, 1.0, 2.0, 3.0]
noise_levels = np.array(noise_levels)

global_dr = float(test_ims_sn.max() - test_ims_sn.min())

for noise in noise_levels:

    prefix = "clean" if noise == 0 else f"noisy{noise}"
    mlem_prefix = '' if noise == 0 else f"noisy{noise}_"

    ssim_mlem, ssim_extra = [], []
    psnr_mlem, psnr_extra = [], []
    nmse_mlem, nmse_extra = [], []

    for it in iterations:
        print(f"Evaluating iteration {it}")

        #Loading MLEM test images
        mlem_test_raw = np.load(f"{base}/datasets/{mlem_prefix}mlem{it}_bw.npy")
        #mlem_test_mm = np.array([normalise(im) for im in mlem_test_raw])

        #Sum-normalised ground truth for metric comparison
        mlem_test_sn = np.array([sum_normalise(im) for im in mlem_test_raw])

        mlem_test_scaled = mlem_test_sn * scale

        #Loading the trained extra-CNN model
        model = extraCNN().to(device)
        model.load_state_dict(torch.load(f"/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/model_weights/{prefix}_extra{it}_aug10.pth", map_location=device))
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
        
        del mlem_test_raw, mlem_test_sn, enhanced, mlem_test_scaled, model
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].plot(iterations, ssim_mlem, 'bo', label="MLEM")
    axes[0].plot(iterations, ssim_extra, 'ro', label="extra-CNN")
    axes[0].set_xlabel("MLEM Iterations")
    axes[0].set_ylabel("SSIM")
    axes[0].legend()

    axes[1].plot(iterations, nmse_mlem, 'bo', label="MLEM")
    axes[1].plot(iterations, nmse_extra, 'ro', label="extra-CNN")
    axes[1].set_xlabel("MLEM Iterations")
    axes[1].set_ylabel("NMSE")
    axes[1].legend()

    axes[2].plot(iterations, psnr_mlem, 'bo', label="MLEM")
    axes[2].plot(iterations, psnr_extra, 'ro', label="extra-CNN")
    axes[2].set_xlabel("MLEM Iterations")
    axes[2].set_ylabel("PSNR")
    axes[2].legend()

    plt.suptitle(f"Performance Metrics vs MLEM Iteration (rel noise = {noise*10}%)")

    plt.tight_layout()
    plt.savefig(f"{base}/Plots/metrics_vs_iterations_{noise*10}_aug10_bw_new.png", dpi=300, bbox_inches='tight')
    plt.show()'''

import numpy as np
import torch
import torch.nn as nn
import pickle
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from models.mlem_dataset import MLEMDataset
from models.extramlem import extraCNN
from utils.image_ops import normalise, sum_normalise
 
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
 
base = "/scratch/bggjem001/pet_datasets"
weights_dir = "/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/model_weights"
 
#Loading test images
test_ims_mm = np.load(f"{base}/datasets/brainweb_data.npy")
 
#Sum-normalised ground truth for metric comparison
test_ims_sn = np.array([sum_normalise(im) for im in test_ims_mm])
 
n_ims = test_ims_sn.shape[0]
scale = 182*182
 
#Getting the MLEM iterations
 
save_every = 6
iterations = list(range(save_every, 31, save_every))
noise_levels = [0, 1.0, 2.0, 3.0]
noise_levels = np.array(noise_levels)
 
methods = ["mlem", "unaug", "aug"]
metrics = ["ssim", "psnr", "nmse"]
 
#Per-image metric values: results[noise][method][metric] has shape (n_iterations, n_ims)
results = {}
 
for noise in noise_levels:
 
    prefix = "clean" if noise == 0 else f"noisy{noise}"
    mlem_prefix = '' if noise == 0 else f"noisy{noise}_"
 
    results[noise] = {}
    for method in methods:
        results[noise][method] = {}
        for metric in metrics:
            results[noise][method][metric] = np.zeros((len(iterations), n_ims))
 
    for j, it in enumerate(iterations):
        print(f"Evaluating noise {noise*10:.0f}%, iteration {it}")
 
        #Loading MLEM test images
        mlem_test_raw = np.load(f"{base}/datasets/{mlem_prefix}mlem{it}_bw.npy")
 
        #Sum-normalised MLEM for metric comparison
        mlem_test_sn = np.array([sum_normalise(im) for im in mlem_test_raw])
 
        mlem_test_scaled = mlem_test_sn * scale
 
        #Loading the trained extra-CNN model (unaugmented)
        model = extraCNN().to(device)
        model.load_state_dict(torch.load(f"{weights_dir}/{prefix}_extra{it}_unaug.pth", map_location=device))
        model.eval()
 
        with torch.no_grad():
            enhanced_unaug = []
            for im in mlem_test_scaled:
                x = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).float().to(device)
                out = model(x)
                enhanced_unaug.append(out.squeeze().cpu().numpy())
 
        enhanced_unaug = np.array([sum_normalise(im) for im in enhanced_unaug])
 
        del model
        torch.cuda.empty_cache()
 
        #Loading the trained extra-CNN model (augmented)
        model = extraCNN().to(device)
        model.load_state_dict(torch.load(f"{weights_dir}/{prefix}_extra{it}_aug10.pth", map_location=device))
        model.eval()
 
        with torch.no_grad():
            enhanced_aug = []
            for im in mlem_test_scaled:
                x = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).float().to(device)
                out = model(x)
                enhanced_aug.append(out.squeeze().cpu().numpy())
 
        enhanced_aug = np.array([sum_normalise(im) for im in enhanced_aug])
 
        recons = {"mlem": mlem_test_sn, "unaug": enhanced_unaug, "aug": enhanced_aug}
 
        #Getting SSIM, PSNR and NMSE for each image and method
        for method in methods:
            for i in range(n_ims):
                gt = test_ims_sn[i]
                dr = gt.max() - gt.min()
 
                results[noise][method]["ssim"][j, i] = ssim(gt, recons[method][i], data_range=dr)
                results[noise][method]["psnr"][j, i] = psnr(gt, recons[method][i], data_range=dr)
                results[noise][method]["nmse"][j, i] = mean_squared_error(gt, recons[method][i]) / np.var(gt)
 
        del mlem_test_raw, mlem_test_sn, mlem_test_scaled, enhanced_unaug, enhanced_aug, recons, model
        torch.cuda.empty_cache()
 
#Saving per-image results so plots can be redone without rerunning the models
with open(f"{base}/Plots/metrics_unaug_vs_aug_bw.pkl", "wb") as f:
    pickle.dump(results, f)
 
#To replot only, comment out the evaluation above and use:
#with open(f"{base}/Plots/metrics_unaug_vs_aug_bw.pkl", "rb") as f:
#    results = pickle.load(f)
 
#Plot styling: marker, face colour, edge colour, x-offset
style = {
    "mlem":  ("o", "white",   "#0072B2", -0.6),
    "unaug": ("s", "#E69F00", "#E69F00",  0.0),
    "aug":   ("^", "#009E73", "#009E73",  0.6),
}
labels = {"mlem": "MLEM", "unaug": "extra-CNN (unaugmented)", "aug": "extra-CNN (augmented)"}
names = {"ssim": "SSIM", "psnr": "PSNR (dB)", "nmse": "NMSE"}
arrows = {"ssim": "↑", "psnr": "↑", "nmse": "↓"}
 
its = np.array(iterations)
 
#Figure A: metrics vs iteration, one column per noise level
 
fig, axes = plt.subplots(3, len(noise_levels), figsize=(3.2*len(noise_levels), 8), sharex=True, sharey="row", constrained_layout=True)
 
for c, noise in enumerate(noise_levels):
    for r, metric in enumerate(metrics):
        ax = axes[r, c]
 
        for method in methods:
            marker, fc, ec, dx = style[method]
            vals = results[noise][method][metric]
            ax.errorbar(its + dx, vals.mean(axis=1), yerr=vals.std(axis=1), marker=marker, mfc=fc, mec=ec, color=ec, lw=1, ms=5, capsize=2, label=labels[method])
 
        if r == 0:
            ax.set_title(f"{noise*10:.0f}% noise")
        if c == 0:
            ax.set_ylabel(f"{names[metric]} {arrows[metric]}")
        if r == 2:
            ax.set_xlabel("MLEM Iterations")
            ax.set_xticks(its)
        ax.grid(alpha=0.3)
 
handles, legend_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="outside upper center", ncol=3, frameon=False)
 
plt.savefig(f"{base}/Plots/A_metrics_vs_iterations_unaug_vs_aug_bw.png", dpi=300, bbox_inches='tight')
plt.show()
 
#Figure B: lowest and highest iteration, noise on x-axis
 
x = noise_levels * 10
 
fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
 
for ax, metric in zip(axes, metrics):
    for idx, ls, shift in [(0, "--", -0.15), (-1, "-", 0.15)]:
        for method in methods:
            marker, fc, ec, dx = style[method]
            vals = np.array([results[noise][method][metric][idx] for noise in noise_levels])
            ax.errorbar(x + dx + shift, vals.mean(axis=1), yerr=vals.std(axis=1), marker=marker, mfc=fc, mec=ec, color=ec, ls=ls, lw=1, ms=5, capsize=2, label=f"{labels[method]}, {iterations[idx]} it.")
 
    ax.set_xticks(x)
    ax.set_xlabel("Relative noise (%)")
    ax.set_ylabel(f"{names[metric]} {arrows[metric]}")
    ax.grid(alpha=0.3)
 
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="outside upper center", ncol=3, frameon=False, fontsize=8)
 
plt.savefig(f"{base}/Plots/B_metrics_vs_noise_unaug_vs_aug_bw.png", dpi=300, bbox_inches='tight')
plt.show()
 
#Figure C: paired differences
#Top row: gain over MLEM (dashed = unaugmented, solid = augmented)
#Bottom row: augmented - unaugmented, mean +/- std across images
 
colours = plt.cm.viridis(np.linspace(0, 0.85, len(noise_levels)))
 
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, constrained_layout=True)
 
for c, metric in enumerate(metrics):
    for noise, col in zip(noise_levels, colours):
 
        diff_unaug = results[noise]["unaug"][metric] - results[noise]["mlem"][metric]
        diff_aug = results[noise]["aug"][metric] - results[noise]["mlem"][metric]
        axes[0, c].plot(its, diff_unaug.mean(axis=1), ls="--", marker="o", ms=3, color=col)
        axes[0, c].plot(its, diff_aug.mean(axis=1), ls="-", marker="o", ms=3, color=col)
 
        diff = results[noise]["aug"][metric] - results[noise]["unaug"][metric]
        mu, sd = diff.mean(axis=1), diff.std(axis=1)
        axes[1, c].plot(its, mu, "-o", ms=3, color=col, label=f"{noise*10:.0f}%")
        axes[1, c].fill_between(its, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
 
    axes[0, c].set_ylabel(f"Δ{names[metric]} (CNN − MLEM) {arrows[metric]}")
    axes[1, c].set_ylabel(f"Δ{names[metric]} (aug − unaug) {arrows[metric]}")
    axes[1, c].set_xlabel("MLEM Iterations")
    axes[1, c].set_xticks(its)
 
    for ax in axes[:, c]:
        ax.axhline(0, color="k", lw=0.8)
        ax.grid(alpha=0.3)
 
axes[1, 0].legend(title="Noise", frameon=False)
axes[0, 0].legend(handles=[Line2D([], [], color="k", ls="--", label="unaugmented"), Line2D([], [], color="k", ls="-", label="augmented")], frameon=False)
 
plt.savefig(f"{base}/Plots/C_paired_differences_unaug_vs_aug_bw.png", dpi=300, bbox_inches='tight')
plt.show()

