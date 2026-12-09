'''import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
from skimage.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from models.extramlem import extraCNN
from utils.image_ops import normalise, sum_normalise

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

base = "/scratch/bggjem001/pet_datasets"

#Loading test images (sum-normalised ground truth)
test_ims_sn = np.load(f"{base}/datasets/Unaugmented/images_test_sn.npy")
n_ims = test_ims_sn.shape[0]
scale = 182 * 182

#Getting the MLEM iterations
save_every = 6
iterations = list(range(save_every, 31, save_every))
noise_levels = np.array([0, 1.0, 2.0, 3.0])

#Noise levels at which to save qualitative comparison figures
qualitative_noise_levels = [1.0, 3.0]  # 10% and 30%

#Indices of test images to show in qualitative figure
qualitative_example_idx = [0, 1]

#Storage for summary table
summary_rows = []

#Storage for per-iteration curves (saved so the table/plots can be redone without the GPU)
curves = {}

#Storage for qualitative figure data
qualitative_data = {}


def compute_metrics(target, recon):
    """Return per-image arrays of SSIM, NMSE, PSNR (per-image ground-truth data range)."""
    n = target.shape[0]
    ssim_v = np.zeros(n)
    nmse_v = np.zeros(n)
    psnr_v = np.zeros(n)
    for i in range(n):
        dr = target[i].max() - target[i].min()
        ssim_v[i] = ssim(target[i], recon[i], data_range=dr)
        nmse_v[i] = mean_squared_error(target[i], recon[i]) / np.var(target[i])
        psnr_v[i] = psnr(target[i], recon[i], data_range=dr)
    return ssim_v, nmse_v, psnr_v


for noise in noise_levels:

    prefix = "clean" if noise == 0 else f"noisy{noise}"
    mlem_prefix = '' if noise == 0 else f"noisy{noise}_"

    #Per-iteration means
    ssim_mlem_mean, ssim_extra_mean = [], []
    psnr_mlem_mean, psnr_extra_mean = [], []
    nmse_mlem_mean, nmse_extra_mean = [], []

    #Per-iteration stds (across test set)
    ssim_mlem_std, ssim_extra_std = [], []
    psnr_mlem_std, psnr_extra_std = [], []
    nmse_mlem_std, nmse_extra_std = [], []

    #Keep MLEM and extra-CNN reconstructions for qualitative figure
    save_qualitative = (noise in qualitative_noise_levels)
    per_iteration_mlem = {} if save_qualitative else None
    per_iteration_extra = {} if save_qualitative else None

    for it in iterations:
        print(f"Noise {noise}, iteration {it}")

        #Loading MLEM test images
        mlem_test_raw = np.load(f"{base}/datasets/Unaugmented/{mlem_prefix}mlem{it}_test_unaug.npy")
        mlem_test_sn = np.array([sum_normalise(im) for im in mlem_test_raw])
        mlem_test_scaled = mlem_test_sn * scale

        #Loading the trained extra-CNN model
        model = extraCNN().to(device)
        model.load_state_dict(torch.load(
            f"/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/model_weights/{prefix}_extra{it}_unaug.pth",
            map_location=device
        ))
        model.eval()

        with torch.no_grad():
            enhanced = []
            for im in mlem_test_scaled:
                x = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).float().to(device)
                out = model(x)
                enhanced.append(out.squeeze().cpu().numpy())

        #Sum-normalised extra-CNN output (same as metrics_vs_noise script)
        enhanced = np.array([sum_normalise(im) for im in enhanced])

        #Metrics
        s_m, n_m, p_m = compute_metrics(test_ims_sn, mlem_test_sn)
        s_e, n_e, p_e = compute_metrics(test_ims_sn, enhanced)

        ssim_mlem_mean.append(s_m.mean()); ssim_mlem_std.append(s_m.std())
        nmse_mlem_mean.append(n_m.mean()); nmse_mlem_std.append(n_m.std())
        psnr_mlem_mean.append(p_m.mean()); psnr_mlem_std.append(p_m.std())

        ssim_extra_mean.append(s_e.mean()); ssim_extra_std.append(s_e.std())
        nmse_extra_mean.append(n_e.mean()); nmse_extra_std.append(n_e.std())
        psnr_extra_mean.append(p_e.mean()); psnr_extra_std.append(p_e.std())

        if save_qualitative:
            per_iteration_mlem[it] = mlem_test_sn[qualitative_example_idx].copy()
            per_iteration_extra[it] = enhanced[qualitative_example_idx].copy()

        del mlem_test_raw, mlem_test_sn, enhanced, mlem_test_scaled, model
        torch.cuda.empty_cache()

    #Convert to arrays
    ssim_mlem_mean = np.array(ssim_mlem_mean); ssim_extra_mean = np.array(ssim_extra_mean)
    nmse_mlem_mean = np.array(nmse_mlem_mean); nmse_extra_mean = np.array(nmse_extra_mean)
    psnr_mlem_mean = np.array(psnr_mlem_mean); psnr_extra_mean = np.array(psnr_extra_mean)
    ssim_mlem_std = np.array(ssim_mlem_std); ssim_extra_std = np.array(ssim_extra_std)
    nmse_mlem_std = np.array(nmse_mlem_std); nmse_extra_std = np.array(nmse_extra_std)
    psnr_mlem_std = np.array(psnr_mlem_std); psnr_extra_std = np.array(psnr_extra_std)
    iters_arr = np.array(iterations)

    curves[noise] = dict(ssim_mlem=ssim_mlem_mean, ssim_extra=ssim_extra_mean,
                         psnr_mlem=psnr_mlem_mean, psnr_extra=psnr_extra_mean,
                         nmse_mlem=nmse_mlem_mean, nmse_extra=nmse_extra_mean,
                         ssim_mlem_std=ssim_mlem_std, ssim_extra_std=ssim_extra_std,
                         psnr_mlem_std=psnr_mlem_std, psnr_extra_std=psnr_extra_std,
                         nmse_mlem_std=nmse_mlem_std, nmse_extra_std=nmse_extra_std)

    # ---- Summary table values ----

    #MLEM peak SSIM / PSNR and min NMSE (oracle stopping, uses ground truth)
    mlem_ssim_peak_idx = ssim_mlem_mean.argmax()
    mlem_ssim_peak_it = iters_arr[mlem_ssim_peak_idx]
    mlem_ssim_peak = ssim_mlem_mean[mlem_ssim_peak_idx]
    mlem_ssim_peak_std = ssim_mlem_std[mlem_ssim_peak_idx]

    mlem_psnr_peak_idx = psnr_mlem_mean.argmax()
    mlem_psnr_peak_it = iters_arr[mlem_psnr_peak_idx]
    mlem_psnr_peak = psnr_mlem_mean[mlem_psnr_peak_idx]

    mlem_nmse_min_idx = nmse_mlem_mean.argmin()
    mlem_nmse_min_it = iters_arr[mlem_nmse_min_idx]
    mlem_nmse_min = nmse_mlem_mean[mlem_nmse_min_idx]

    #Final-iteration values (no early stopping)
    final_idx = len(iters_arr) - 1
    final_it = int(iters_arr[final_idx])

    summary_rows.append({
        'noise_pct': noise * 10,
        'final_it': final_it,

        'mlem_ssim_peak': mlem_ssim_peak,
        'mlem_ssim_peak_std': mlem_ssim_peak_std,
        'mlem_ssim_peak_it': int(mlem_ssim_peak_it),
        'mlem_psnr_peak': mlem_psnr_peak,
        'mlem_psnr_peak_it': int(mlem_psnr_peak_it),
        'mlem_nmse_min': mlem_nmse_min,
        'mlem_nmse_min_it': int(mlem_nmse_min_it),

        'mlem_ssim_final': ssim_mlem_mean[final_idx],
        'mlem_ssim_final_std': ssim_mlem_std[final_idx],
        'mlem_psnr_final': psnr_mlem_mean[final_idx],
        'mlem_nmse_final': nmse_mlem_mean[final_idx],

        'extra_ssim_final': ssim_extra_mean[final_idx],
        'extra_ssim_final_std': ssim_extra_std[final_idx],
        'extra_psnr_final': psnr_extra_mean[final_idx],
        'extra_nmse_final': nmse_extra_mean[final_idx],

        #Spread of extra-CNN over all iterations (how sensitive it is to the stopping point)
        'extra_ssim_range': ssim_extra_mean.max() - ssim_extra_mean.min(),
        'mlem_ssim_range': ssim_mlem_mean.max() - ssim_mlem_mean.min(),
    })

    #Save qualitative data:
    #  - MLEM and extra-CNN at the same (final) iteration count
    #  - MLEM at its peak-SSIM iteration as a separate reference
    if save_qualitative:
        qualitative_data[noise] = {
            'comp_it': final_it,
            'mlem_comp_images': per_iteration_mlem[final_it],
            'extra_comp_images': per_iteration_extra[final_it],
            'mlem_peak_it': int(mlem_ssim_peak_it),
            'mlem_peak_images': per_iteration_mlem[int(mlem_ssim_peak_it)],
        }

    # ---- Per-noise iteration plot ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].errorbar(iters_arr, ssim_mlem_mean, yerr=ssim_mlem_std, fmt='bo', label="MLEM", capsize=3)
    axes[0].errorbar(iters_arr, ssim_extra_mean, yerr=ssim_extra_std, fmt='ro', label="extra-CNN", capsize=3)
    axes[0].set_xlabel("MLEM Iterations"); axes[0].set_ylabel("SSIM"); axes[0].legend()

    axes[1].errorbar(iters_arr, nmse_mlem_mean, yerr=nmse_mlem_std, fmt='bo', label="MLEM", capsize=3)
    axes[1].errorbar(iters_arr, nmse_extra_mean, yerr=nmse_extra_std, fmt='ro', label="extra-CNN", capsize=3)
    axes[1].set_xlabel("MLEM Iterations"); axes[1].set_ylabel("NMSE"); axes[1].legend()

    axes[2].errorbar(iters_arr, psnr_mlem_mean, yerr=psnr_mlem_std, fmt='bo', label="MLEM", capsize=3)
    axes[2].errorbar(iters_arr, psnr_extra_mean, yerr=psnr_extra_std, fmt='ro', label="extra-CNN", capsize=3)
    axes[2].set_xlabel("MLEM Iterations"); axes[2].set_ylabel("PSNR (dB)"); axes[2].legend()

    plt.suptitle(f"Performance Metrics vs MLEM Iteration (rel noise = {noise*10:.0f}%)")
    plt.tight_layout()
    plt.savefig(f"{base}/Plots/metrics_vs_iterations_{noise*10:.0f}_sn1.png", dpi=300, bbox_inches='tight')
    plt.close()


#Save per-iteration curves, keys like ssim_mlem_n20, so nothing has to be rerun on the GPU
np.savez(f"{base}/Plots/metric_curves_vs_iteration.npz",
         noise_levels=noise_levels, iterations=np.array(iterations),
         **{f"{k}_n{int(n*10)}": v for n, d in curves.items() for k, v in d.items()})


# ---- Build and save summary table (CSV) ----

df = pd.DataFrame(summary_rows)
print("\n=== Summary table ===")
print(df.to_string(index=False))

df.to_csv(f"{base}/Plots/summary_table_B.csv", index=False)


# ---- LaTeX table B: MLEM peak vs MLEM at final iteration vs extra-CNN at final iteration ----

header = r"""\begin{table}[h!]
\centering
\footnotesize
\caption{Effect of the MLEM stopping iteration. ``Peak'' is MLEM at its best iteration for each metric (shown in brackets), chosen using the ground truth and therefore not available in practice. MLEM$_{30}$ and extra-CNN$_{30}$ are evaluated after 30 MLEM iterations, without early stopping. Values are means over the test set; SSIM and PSNR use the per-image ground-truth dynamic range.}
\label{tab:stopping-robustness}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{r ccc ccc ccc}
\toprule
 & \multicolumn{3}{c}{SSIM} & \multicolumn{3}{c}{PSNR (dB)} & \multicolumn{3}{c}{NMSE} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}
Noise (\%) & Peak & MLEM$_{30}$ & extra-CNN$_{30}$
           & Peak & MLEM$_{30}$ & extra-CNN$_{30}$
           & Peak & MLEM$_{30}$ & extra-CNN$_{30}$ \\
\midrule
"""

body = ""
for r in summary_rows:
    body += (
        f"{r['noise_pct']:.0f} & "
        f"{r['mlem_ssim_peak']:.3f} ({r['mlem_ssim_peak_it']}) & {r['mlem_ssim_final']:.3f} & {r['extra_ssim_final']:.3f} & "
        f"{r['mlem_psnr_peak']:.2f} ({r['mlem_psnr_peak_it']}) & {r['mlem_psnr_final']:.2f} & {r['extra_psnr_final']:.2f} & "
        f"{r['mlem_nmse_min']:.3f} ({r['mlem_nmse_min_it']}) & {r['mlem_nmse_final']:.3f} & {r['extra_nmse_final']:.3f} \\\\\n"
    )

footer = r"""\bottomrule
\end{tabular}
\end{table}
"""

with open(f"{base}/Plots/summary_table_B.tex", "w") as f:
    f.write(header + body + footer)


# ---- Qualitative comparison figure ----
#Columns: Ground truth | MLEM (final it) | extra-CNN (final it) | MLEM @ max SSIM
#Metrics in each panel title use the same definitions as the summary table (compute_metrics)

for noise, data in qualitative_data.items():
    n_examples = len(qualitative_example_idx)
    fig, axes = plt.subplots(n_examples, 4, figsize=(16, 4.5 * n_examples))
    if n_examples == 1:
        axes = axes[np.newaxis, :]

    comp_it = data['comp_it']
    peak_it = data['mlem_peak_it']

    for row, im_idx in enumerate(qualitative_example_idx):
        gt = test_ims_sn[im_idx]
        mlem_comp = data['mlem_comp_images'][row]
        extra_comp = data['extra_comp_images'][row]
        mlem_peak = data['mlem_peak_images'][row]

        #Per-image metrics (single-element batch reuses compute_metrics exactly)
        s_mc, n_mc, p_mc = (v[0] for v in compute_metrics(gt[None], mlem_comp[None]))
        s_ec, n_ec, p_ec = (v[0] for v in compute_metrics(gt[None], extra_comp[None]))
        s_mp, n_mp, p_mp = (v[0] for v in compute_metrics(gt[None], mlem_peak[None]))

        #Shared intensity scale across all panels
        vmax_recon = max(gt.max(), mlem_comp.max(), extra_comp.max(), mlem_peak.max())

        axes[row, 0].imshow(gt, cmap='hot', vmin=0, vmax=vmax_recon)
        axes[row, 0].set_title("Ground Truth")
        axes[row, 0].axis('off')

        axes[row, 1].imshow(mlem_comp, cmap='hot', vmin=0, vmax=vmax_recon)
        axes[row, 1].set_title(
            f"MLEM ({comp_it} its)\n"
            f"SSIM {s_mc:.3f}  NMSE {n_mc:.3f}  PSNR {p_mc:.1f}")
        axes[row, 1].axis('off')

        axes[row, 2].imshow(extra_comp, cmap='hot', vmin=0, vmax=vmax_recon)
        axes[row, 2].set_title(
            f"extra-CNN ({comp_it} its)\n"
            f"SSIM {s_ec:.3f}  NMSE {n_ec:.3f}  PSNR {p_ec:.1f}")
        axes[row, 2].axis('off')

        axes[row, 3].imshow(mlem_peak, cmap='hot', vmin=0, vmax=vmax_recon)
        axes[row, 3].set_title(
            f"MLEM @ max SSIM ({peak_it} its)\n"
            f"SSIM {s_mp:.3f}  NMSE {n_mp:.3f}  PSNR {p_mp:.1f}")
        axes[row, 3].axis('off')

    plt.suptitle(f"Reconstruction comparison (rel noise = {noise*10:.0f}%)", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{base}/Plots/qualitative_comparison_{noise*10:.0f}.png",
                dpi=300, bbox_inches='tight')
    plt.close()

print("\nDone. Summary table saved to summary_table_B.csv and summary_table_B.tex")
print("Per-iteration curves saved to metric_curves_vs_iteration.npz")
print("Qualitative figures saved for noise levels:", list(qualitative_data.keys()))'''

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
iterations = list(range(save_every, 31, save_every))   #6, 12, 18, 24, 30
its = np.array(iterations)
noise_levels = np.array([0, 1.0, 2.0, 3.0])            #0, 10, 20, 30 %
scale = 182 * 182

metrics = ("ssim", "nmse", "psnr")
methods = ("mlem", "extra")

#Noise levels and slices for the qualitative figure (Figure 7.1)
#Fix: the old list was [0.5, 3.0], and 0.5 is no longer in noise_levels, so 5 % never matched
qualitative_noise_levels = [1.0, 3.0]
#Slices are picked at this noise level (see the Figure 7.1 section)
selection_noise = 3.0

#Plot style (matches the metrics-vs-noise figure)
plt.rcParams.update({"font.size": 12})
mlem_col = "blue"
oracle_col = "cornflowerblue"
extra_col = "#E8302A"
ylabels = {"ssim": "SSIM", "nmse": "NMSE", "psnr": "PSNR (dB)"}
names = {"ssim": "SSIM", "nmse": "NMSE", "psnr": "PSNR"}
better = {"ssim": "higher", "nmse": "lower", "psnr": "higher"}
panel_labels = ["(a)", "(b)", "(c)"]
im_cmap = "gray"

#Loading the ground truth test images
test_ims = np.load(f"{base}/datasets/brainweb_data.npy")
test_ims_sn = np.array([sum_normalise(im) for im in test_ims])
n_ims = test_ims_sn.shape[0]
print(f"Test set size: {n_ims} images")

#Per-image data range and variance of the ground truth (the same at every noise level and iteration)
data_range = test_ims_sn.max(axis=(1, 2)) - test_ims_sn.min(axis=(1, 2))
gt_var = test_ims_sn.var(axis=(1, 2))


# ============================================================
# Evaluation: per-image metrics for every (noise, iteration) unaugmented
# ============================================================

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
                    results[noise][m]["nmse"][j, i] = mean_squared_error(gt, rec) / gt_var[i]
                    results[noise][m]["psnr"][j, i] = psnr(gt, rec, data_range=data_range[i])

            del model

    with open(f"{plot_dir}/ch8_per_image_metrics.pkl", "wb") as f:
        pickle.dump({"results": results, "iterations": iterations, "noise_levels": noise_levels}, f)

else:

    with open(f"{plot_dir}/ch8_per_image_metrics.pkl", "rb") as f:
        saved = pickle.load(f)
    results = saved["results"]


#Oracle stopping: the iteration that maximises the mean SSIM/PSNR or minimises the mean NMSE.
#It is found using the ground truth, so it is an upper bound on MLEM, not something achievable in practice.
peak_idx = {}
for noise in noise_levels:
    peak_idx[noise] = {
        "ssim": results[noise]["mlem"]["ssim"].mean(axis=1).argmax(),
        "nmse": results[noise]["mlem"]["nmse"].mean(axis=1).argmin(),
        "psnr": results[noise]["mlem"]["psnr"].mean(axis=1).argmax(),
    }

#Per-image values for the three cases used throughout the chapter
oracle = {noise: {k: results[noise]["mlem"][k][peak_idx[noise][k]] for k in metrics} for noise in noise_levels}
mlem30 = {noise: {k: results[noise]["mlem"][k][-1] for k in metrics} for noise in noise_levels}
extra30 = {noise: {k: results[noise]["extra"][k][-1] for k in metrics} for noise in noise_levels}


# ============================================================
# Section 7.3: performance across noise levels
# ============================================================

print("\n=== 7.3 Quantitative performance across noise levels ===")
print("Values are mean +/- std across test images. Differences are paired (extra-CNN30 - reference), mean +/- std.")

for noise in noise_levels:

    print(f"\n--- {noise*10:.0f}% noise ---")

    for k in metrics:

        o, m, e = oracle[noise][k], mlem30[noise][k], extra30[noise][k]
        print(f"{names[k]}: oracle {o.mean():.4f} +/- {o.std():.4f} (it {its[peak_idx[noise][k]]}) | "
              f"MLEM30 {m.mean():.4f} +/- {m.std():.4f} | extra-CNN30 {e.mean():.4f} +/- {e.std():.4f}")

        for ref_name, ref in (("MLEM30", m), ("oracle", o)):
            d = e - ref
            line = f"    vs {ref_name}: diff {d.mean():+.4f} +/- {d.std():.4f}"
            if k == "nmse":
                line += f", ratio of means {e.mean() / ref.mean():.3f}"
            print(line)


# ============================================================
# Section 7.4.1: MLEM semi-convergence
# ============================================================

print("\n=== 7.4.1 MLEM semi-convergence ===")

print("\nOracle (peak) iteration per metric:")
for noise in noise_levels:
    print(f"{noise*10:3.0f}%: SSIM {its[peak_idx[noise]['ssim']]}, PSNR {its[peak_idx[noise]['psnr']]}, NMSE {its[peak_idx[noise]['nmse']]}")

print("\nCost of not stopping early (MLEM30 against MLEM at its peak):")
for noise in noise_levels:
    nmse_ratio = mlem30[noise]["nmse"].mean() / oracle[noise]["nmse"].mean()
    dpsnr = mlem30[noise]["psnr"].mean() - oracle[noise]["psnr"].mean()
    dssim = mlem30[noise]["ssim"].mean() - oracle[noise]["ssim"].mean()
    print(f"{noise*10:3.0f}%: NMSE x{nmse_ratio:.2f} ({(nmse_ratio - 1)*100:+.0f}%), PSNR {dpsnr:+.2f} dB, SSIM {dssim:+.4f}")


# ============================================================
# Section 7.4.2: extra-CNN across iterations
# ============================================================

print("\n=== 7.4.2 Spread and shape across iterations ===")
print("Range = max - min of the mean curve over iterations 6-30. 'excl. 6' drops the 6-iteration input.")

for noise in noise_levels:

    print(f"\n--- {noise*10:.0f}% noise ---")

    for k in metrics:
        for m in methods:

            curve = results[noise][m][k].mean(axis=1)
            full_range = curve.max() - curve.min()
            range_excl6 = curve[1:].max() - curve[1:].min()

            #Monotonic in the 'better' direction?
            steps = np.diff(curve) if better[k] == "higher" else -np.diff(curve)
            monotonic = np.all(steps >= 0)
            best_it = its[curve.argmax()] if better[k] == "higher" else its[curve.argmin()]

            print(f"{names[k]:4s} {m:5s}: range {full_range:.4f} (excl. 6: {range_excl6:.4f}), "
                  f"best at it {best_it}, monotonic improvement: {monotonic}, "
                  f"steps: {np.array2string(np.diff(curve), precision=4)}")


# ============================================================
# Section 7.4.3: Table 7.1
# ============================================================

rows = []
for noise in noise_levels:
    r = {"noise_pct": noise * 10}
    for k in metrics:
        r[f"{k}_peak"] = oracle[noise][k].mean()
        r[f"{k}_peak_it"] = its[peak_idx[noise][k]]
        r[f"{k}_mlem30"] = mlem30[noise][k].mean()
        r[f"{k}_extra30"] = extra30[noise][k].mean()
        r[f"{k}_peak_std"] = oracle[noise][k].std()
        r[f"{k}_mlem30_std"] = mlem30[noise][k].std()
        r[f"{k}_extra30_std"] = extra30[noise][k].std()
    rows.append(r)

df = pd.DataFrame(rows)
print("\n=== 7.4.3 Table 7.1 ===")
print(df.to_string(index=False))
df.to_csv(f"{plot_dir}/table7_1.csv", index=False)

#LaTeX version: peak iteration in brackets after the oracle value
fmt = {"ssim": "{:.3f}", "nmse": "{:.3f}", "psnr": "{:.2f}"}

with open(f"{plot_dir}/table7_1.tex", "w") as f:
    f.write("\\begin{table}[h!]\n\\centering\n\\footnotesize\n")
    f.write("\\caption{Mean SSIM, PSNR and NMSE over the test set for MLEM at its oracle peak (iteration in brackets), MLEM after 30 iterations (MLEM$_{30}$) and extra-CNN after 30 iterations (extra-CNN$_{30}$).}\n")
    f.write("\\label{tab:ch7-summary}\n")
    f.write("\\setlength{\\tabcolsep}{4pt}\n")
    f.write("\\begin{tabular}{r ccc ccc ccc}\n\\toprule\n")
    f.write(" & \\multicolumn{3}{c}{SSIM} & \\multicolumn{3}{c}{PSNR (dB)} & \\multicolumn{3}{c}{NMSE} \\\\\n")
    f.write("\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}\n")
    f.write("Noise (\\%) & Peak & MLEM$_{30}$ & extra-CNN$_{30}$ & Peak & MLEM$_{30}$ & extra-CNN$_{30}$ & Peak & MLEM$_{30}$ & extra-CNN$_{30}$ \\\\\n")
    f.write("\\midrule\n")
    for r in rows:
        cells = [f"{r['noise_pct']:.0f}"]
        for k in ("ssim", "psnr", "nmse"):
            cells.append(f"{fmt[k].format(r[f'{k}_peak'])} ({r[f'{k}_peak_it']})")
            cells.append(fmt[k].format(r[f"{k}_mlem30"]))
            cells.append(fmt[k].format(r[f"{k}_extra30"]))
        f.write(" & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


#Images where extra-CNN is worse than MLEM30 on SSIM (for the failure-mode paragraph)
print("\nImages where extra-CNN30 SSIM < MLEM30 SSIM:")
for noise in noise_levels:
    d = extra30[noise]["ssim"] - mlem30[noise]["ssim"]
    worst = np.argsort(d)[:5]
    print(f"{noise*10:3.0f}%: {np.sum(d < 0)} of {n_ims}; five worst slices {worst.tolist()} with dSSIM {np.round(d[worst], 4).tolist()}")


# ============================================================
# Figure 7.2: metrics against noise (oracle, MLEM30, extra-CNN30)
# ============================================================

x = noise_levels * 10

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

for ax, k, lab in zip(axes, metrics, panel_labels):

    peak_vals = [oracle[n][k].mean() for n in noise_levels]
    mlem30_vals = [mlem30[n][k].mean() for n in noise_levels]
    extra30_vals = [extra30[n][k].mean() for n in noise_levels]

    #Small horizontal offsets so overlapping points (oracle = MLEM30 at 0-10 %) stay visible
    ax.plot(x - 0.6, peak_vals, "^--", color=oracle_col, mfc="white", label="MLEM (oracle stopping)")
    ax.plot(x - 0.3, mlem30_vals, "o-", color=mlem_col, mfc="white", label=r"MLEM$_{30}$")
    ax.plot(x, extra30_vals, "s-", color=extra_col, label=r"extra-CNN$_{30}$")

    ax.set_title(lab, loc="left", fontweight="bold")
    ax.set_xlabel("Relative Noise Level (%)")
    ax.set_ylabel(ylabels[k])
    ax.set_xticks(x)

axes[0].legend()

plt.tight_layout()
plt.savefig(f"{plot_dir}/fig7_2_metrics_vs_noise.png", dpi=300, bbox_inches='tight')
plt.show()


# ============================================================
# Figure 7.3: metrics against iteration, one column per noise level
# ============================================================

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
plt.savefig(f"{plot_dir}/fig7_3_metrics_vs_iteration.png", dpi=300, bbox_inches='tight')
plt.show()


# ============================================================
# Figure 7.1: qualitative comparison
# ============================================================

#Slice selection, made from the data rather than by eye:
#  typical = the slice with the median SSIM gain (extra-CNN30 - MLEM30) at selection_noise
#  worst   = the slice with the smallest SSIM gain at selection_noise (the failure case)
#The same two slices are shown at every qualitative noise level
dssim = extra30[selection_noise]["ssim"] - mlem30[selection_noise]["ssim"]
order = np.argsort(dssim)
typical_idx = order[n_ims // 2]
worst_idx = order[0]
qualitative_slices = [typical_idx, worst_idx]
slice_labels = ["typical", "worst"]
print(f"\nFigure 7.1 slices: typical = {typical_idx} (dSSIM {dssim[typical_idx]:+.4f}), worst = {worst_idx} (dSSIM {dssim[worst_idx]:+.4f}) at {selection_noise*10:.0f}% noise")

n_rows = len(qualitative_noise_levels) * len(qualitative_slices)
fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.6 * n_rows))

row = 0
for noise in qualitative_noise_levels:

    prefix = "clean" if noise == 0 else f"noisy{noise}"
    mlem_prefix = '' if noise == 0 else f"noisy{noise}_"
    j30 = len(iterations) - 1
    jpeak = peak_idx[noise]["ssim"]
    it_peak = iterations[jpeak]

    #Only the selected slices are needed, so reload them rather than storing every image during evaluation
    mlem_30_raw = np.load(f"{base}/datasets/Unaugmented/{mlem_prefix}mlem30_test_unaug.npy")[qualitative_slices]
    mlem_peak_raw = np.load(f"{base}/datasets/Unaugmented/{mlem_prefix}mlem{it_peak}_test_unaug.npy")[qualitative_slices]
    mlem_30_sn = np.array([sum_normalise(im) for im in mlem_30_raw])
    mlem_peak_sn = np.array([sum_normalise(im) for im in mlem_peak_raw])

    model = extraCNN().to(device)
    model.load_state_dict(torch.load(f"{weights_dir}/{prefix}_extra30_unaug.pth", map_location=device))
    model.eval()

    with torch.no_grad():
        extra_30_sn = []
        for im in mlem_30_sn * scale:
            x_in = torch.from_numpy(im).unsqueeze(0).unsqueeze(0).float().to(device)
            extra_30_sn.append(sum_normalise(model(x_in).squeeze().cpu().numpy()))

    del model

    for s, (idx, slab) in enumerate(zip(qualitative_slices, slice_labels)):

        panels = [test_ims_sn[idx], mlem_30_sn[s], extra_30_sn[s], mlem_peak_sn[s]]

        #Metric values come from the stored results, so they match Table 7.1 exactly
        titles = [
            "Ground truth",
            f"MLEM$_{{30}}$\nSSIM {results[noise]['mlem']['ssim'][j30, idx]:.3f}, PSNR {results[noise]['mlem']['psnr'][j30, idx]:.2f} dB",
            f"extra-CNN$_{{30}}$\nSSIM {results[noise]['extra']['ssim'][j30, idx]:.3f}, PSNR {results[noise]['extra']['psnr'][j30, idx]:.2f} dB",
            f"MLEM at peak SSIM ({it_peak} it.)\nSSIM {results[noise]['mlem']['ssim'][jpeak, idx]:.3f}, PSNR {results[noise]['mlem']['psnr'][jpeak, idx]:.2f} dB",
        ]

        #Shared intensity scale across the row
        vmax = max(p.max() for p in panels)

        for c in range(4):
            axes[row, c].imshow(panels[c], cmap="hot", vmin=0, vmax=vmax)
            axes[row, c].set_title(titles[c], fontsize=10)
            axes[row, c].set_xticks([])
            axes[row, c].set_yticks([])

        axes[row, 0].set_ylabel(f"{noise*10:.0f}% noise\nslice {idx} ({slab})", fontsize=11)
        row += 1

plt.tight_layout()
plt.savefig(f"{plot_dir}/fig7_1_qualitative.png", dpi=300, bbox_inches='tight')
plt.show()
