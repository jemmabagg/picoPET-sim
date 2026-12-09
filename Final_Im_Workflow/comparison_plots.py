import os
import pickle
import numpy as np
import os
import pickle
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from skimage.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from models.extramlem import extraCNN
from utils.image_ops import sum_normalise

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

base = "/scratch/bggjem001/pet_datasets"
weights_dir = "/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/model_weights"
plot_dir = f"{base}/Plots/Chapter7"
os.makedirs(plot_dir, exist_ok=True)

#Set to False to redo the numbers and plots from the saved pickle without rerunning the models
run_evaluation = True

save_every = 6
iterations = list(range(save_every, 31, save_every))   
its = np.array(iterations)
noise_levels = np.array([0, 1.0, 2.0, 3.0])          
scale = 182 * 182

metrics = ("ssim", "nmse", "psnr")
methods = ("mlem", "extra")

#Plot style
plt.rcParams.update({"font.size": 12})
mlem_col = "blue"
peak_col = "cornflowerblue"
extra_col = "#E8302A"
ylabels = {"ssim": "SSIM", "nmse": "NMSE", "psnr": "PSNR (dB)"}
names = {"ssim": "SSIM", "nmse": "NMSE", "psnr": "PSNR"}
better = {"ssim": "higher", "nmse": "lower", "psnr": "higher"}
panel_labels = ["(a)", "(b)", "(c)"]
im_cmap = "gray"

#Loading the ground truth test images
test_ims_sn = np.load(f"{base}/datasets/images_test_sn.npy")
#test_ims_sn = np.array([sum_normalise(im) for im in test_ims])
n_ims = test_ims_sn.shape[0]
print(f"Test set size: {n_ims} images")

#Per-image data range and variance of the ground truth (the same at every noise level and iteration)
data_range = test_ims_sn.max(axis=(1, 2)) - test_ims_sn.min(axis=(1, 2))
gt_var = test_ims_sn.var(axis=(1, 2))


# Per-image metrics for every (noise, iteration) unaugmented

if run_evaluation:

    #results[noise][method][metric] has shape (n_iterations, n_ims)
    results = {noise: {m: {k: np.zeros((len(iterations), n_ims)) for k in metrics} for m in methods} for noise in noise_levels}

    for noise in noise_levels:

        prefix = "clean" if noise == 0 else f"noisy{noise}"
        mlem_prefix = '' if noise == 0 else f"noisy{noise}_"

        for j, it in enumerate(iterations):

            print(f"Noise {noise*10:.0f}%, iteration {it}")

            #Loading MLEM test images
            mlem_test = np.load(f"{base}/datasets/Unaugmented/{mlem_prefix}mlem{it}_test_unaug.npy")
            mlem_test_sn = np.array([sum_normalise(im) for im in mlem_test])

            #Loading the trained extra-CNN model
            model = extraCNN().to(device)
            model.load_state_dict(torch.load(f"{weights_dir}/{prefix}_extra{it}_unaug.pth", map_location=device))
            model.eval()

            with torch.no_grad():
                enhanced = []
                for im in mlem_test_sn * scale:
                    x = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).float().to(device)
                    out = model(x)
                    enhanced.append(out.squeeze().cpu().numpy())

            #Sum-normalise the CNN output so it is on the same scale as MLEM and the ground truth
            enhanced = np.array([sum_normalise(im) for im in enhanced])

            #Per-image metrics, using the per-image ground-truth data range
            for i in range(n_ims):
                gt = test_ims_sn[i]
                for m, rec in (("mlem", mlem_test_sn[i]), ("extra", enhanced[i])):
                    results[noise][m]["ssim"][j, i] = ssim(gt, rec, data_range=data_range[i])
                    results[noise][m]["nmse"][j, i] = np.sum((gt - rec) ** 2) / np.sum(gt ** 2)
                    results[noise][m]["psnr"][j, i] = psnr(gt, rec, data_range=data_range[i])

            del model

    with open(f"{plot_dir}/ch8_per_image_metrics.pkl", "wb") as f:
        pickle.dump({"results": results, "iterations": iterations, "noise_levels": noise_levels}, f)

else:

    with open(f"{plot_dir}/ch8_per_image_metrics.pkl", "rb") as f:
        saved = pickle.load(f)
    results = saved["results"]


#Finding the iteration that maximises the mean SSIM/PSNR or minimises the mean NMSE.
#Found using the ground truth
peak_idx = {}
for noise in noise_levels:
    peak_idx[noise] = {
        "ssim": results[noise]["mlem"]["ssim"].mean(axis=1).argmax(),
        "nmse": results[noise]["mlem"]["nmse"].mean(axis=1).argmin(),
        "psnr": results[noise]["mlem"]["psnr"].mean(axis=1).argmax(),
    }

#Per-image values for the three cases used throughout the chapter
mlem_peak = {noise: {k: results[noise]["mlem"][k][peak_idx[noise][k]] for k in metrics} for noise in noise_levels}
mlem30 = {noise: {k: results[noise]["mlem"][k][-1] for k in metrics} for noise in noise_levels}
extra30 = {noise: {k: results[noise]["extra"][k][-1] for k in metrics} for noise in noise_levels}


# Performance across noise levels

print("\n=== 7.3 Quantitative performance across noise levels ===")
print("Values are mean +/- std across test images. Differences are paired (extra-CNN30 - reference), mean +/- std.")

for noise in noise_levels:

    print(f"\n--- {noise*10:.0f}% noise ---")

    for k in metrics:

        o, m, e = mlem_peak[noise][k], mlem30[noise][k], extra30[noise][k]
        print(f"{names[k]}: MLEM_peak {o.mean():.4f} +/- {o.std():.4f} (it {its[peak_idx[noise][k]]}) | "
              f"MLEM30 {m.mean():.4f} +/- {m.std():.4f} | extra-CNN30 {e.mean():.4f} +/- {e.std():.4f}")

        for ref_name, ref in (("MLEM30", m), ("MLEM_peak", o)):
            d = e - ref
            line = f"    vs {ref_name}: diff {d.mean():+.4f} +/- {d.std():.4f}"
            if k == "nmse":
                line += f", ratio of means {e.mean() / ref.mean():.3f}"
            print(line)


# Metrics against noise (MLEM_peak, MLEM30, extra-CNN30)

x = noise_levels * 10

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

for ax, k, lab in zip(axes, metrics, panel_labels):

    peak_vals = [mlem_peak[n][k].mean() for n in noise_levels]
    mlem30_vals = [mlem30[n][k].mean() for n in noise_levels]
    extra30_vals = [extra30[n][k].mean() for n in noise_levels]

    #Small horizontal offsets so overlapping points (MLEM_peak = MLEM30 at 0-10 %) stay visible
    ax.plot(x - 0.6, peak_vals, "^--", color=peak_col, mfc="white", label=r"MLEM$_{\mathrm{peak}}$")
    ax.plot(x - 0.3, mlem30_vals, "o-", color=mlem_col, mfc="white", label=r"MLEM$_{30}$")
    ax.plot(x, extra30_vals, "s-", color=extra_col, label=r"extra-CNN$_{30}$")

    ax.set_title(lab, loc="left", fontweight="bold")
    ax.set_xlabel("Relative Noise Level (%)")
    ax.set_ylabel(ylabels[k])
    ax.set_xticks(x)

axes[0].legend()

plt.tight_layout()
plt.savefig(f"{plot_dir}/metrics_vs_noise.png", dpi=300, bbox_inches='tight')
plt.show()


# Metrics against iteration, one column per noise level

fig, axes = plt.subplots(3, len(noise_levels), figsize=(4.2 * len(noise_levels), 11), sharex=True, sharey="row")

for c, noise in enumerate(noise_levels):
    for r, k in enumerate(metrics):

        ax = axes[r, c]
        ax.plot(its, results[noise]["mlem"][k].mean(axis=1), "o-", color=mlem_col, mfc="white", label="MLEM")
        ax.plot(its, results[noise]["extra"][k].mean(axis=1), "s-", color=extra_col, label="extra-CNN")
        ax.axvline(its[peak_idx[noise][k]], color="grey", ls=":", lw=1, label="MLEM peak")

        if r == 0:
            ax.set_title(f"{noise*10:.0f}% noise")
        if c == 0:
            ax.set_ylabel(ylabels[k])
        if r == len(metrics) - 1:
            ax.set_xlabel("MLEM Iterations")
            ax.set_xticks(its)

axes[0, 0].legend()

plt.tight_layout()
plt.savefig(f"{plot_dir}/metrics_vs_iteration.png", dpi=300, bbox_inches='tight')
plt.show()