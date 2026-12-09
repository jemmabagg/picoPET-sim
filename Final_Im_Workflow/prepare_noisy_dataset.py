import numpy as np
from scipy.optimize import curve_fit
from utils.noise_fcn import scal_func, add_poisson
from skimage.transform import resize, radon, iradon
from utils.image_ops import normalise, sum_normalise

def gaussian(x, amplitude, mean, standard_deviation):
    return amplitude * np.exp(-(x - mean)**2 / (2 * standard_deviation**2))

#base = "/scratch/bggjem001/pet_datasets/datasets"
base = "/scratch/bggjem001/pet_datasets"
sets = ['bw']
rel_noises = [1.0, 2.0, 3.0, 4.0]
 
test_ims_sn, sinos = [], []
scale = 182*182
theta = np.linspace(0., 180., max(182, 180), endpoint=False)

'''for i in range(19):

    test_ims = np.load(f"{base}/Ryan_Data/reco_{i}_182.npy")

    test_ims = test_ims[None, ...]  
    test_ims = np.rot90(test_ims, k=3, axes=(-2, -1)).copy()

    sinos.append(radon(test_ims[0], theta=theta, circle=True))

sinos = np.array(sinos)

np.random.seed(42)'''

clean = {end: np.load(f"{base}/datasets/sinograms_{end}.npy", mmap_mode='r') for end in sets}

for noise in rel_noises:

    for end in sets:
        src = clean[end]
        out = np.empty(src.shape, dtype=np.float32)

        for i, sino in enumerate(src):
            bin_heights, bin_edges = np.histogram(sino.ravel(), bins=50)
            bin_centres = bin_edges[:-1] + np.diff(bin_edges) / 2

            mask = np.isfinite(bin_heights) & np.isfinite(bin_centres) & (bin_heights > 0)
            x, y = bin_centres[mask], bin_heights[mask]
            sigma_w = np.sqrt(y)
            sigma_w[sigma_w == 0] = 1.0

            mu0 = np.average(x, weights=y)
            sigma0 = np.sqrt(np.average((x - mu0)**2, weights=y))
            if not np.isfinite(sigma0) or sigma0 <= 0:
                sigma0 = (x.max() - x.min()) / 6.0

            popt, _ = curve_fit(
                gaussian, x, y,
                p0=[y.max(), mu0, sigma0],
                sigma=sigma_w, absolute_sigma=True,
                bounds=([0, x.min(), 1e-9], [np.inf, x.max(), np.inf]),
                maxfev=20000,
            )

            av_counts = popt[0]                      
            scale = scal_func(noise * 10, av_counts)
            out[i] = add_poisson(sino, scale)         # float32 on assignment

        np.save(f"{base}/datasets/noisy_sinograms_{end}{noise}.npy", out)
        print(f"saved {end} noise={noise}")

'''for noise in rel_noises:

    out = np.empty(sinos.shape, dtype=np.float32)

    for i, sino in enumerate(sinos):

        bin_heights, bin_edges = np.histogram(sino.ravel(), bins=50)
        bin_centres = bin_edges[:-1] + np.diff(bin_edges) / 2

        mask = np.isfinite(bin_heights) & np.isfinite(bin_centres) & (bin_heights > 0)
        x, y = bin_centres[mask], bin_heights[mask]
        sigma_w = np.sqrt(y)
        sigma_w[sigma_w == 0] = 1.0

        mu0 = np.average(x, weights=y)
        sigma0 = np.sqrt(np.average((x - mu0)**2, weights=y))
        if not np.isfinite(sigma0) or sigma0 <= 0:
            sigma0 = (x.max() - x.min()) / 6.0

        popt, _ = curve_fit(
            gaussian, x, y,
            p0=[y.max(), mu0, sigma0],
            sigma=sigma_w, absolute_sigma=True,
            bounds=([0, x.min(), 1e-9], [np.inf, x.max(), np.inf]),
            maxfev=20000,
        )

        av_counts = popt[0]                       
        scale = scal_func(noise * 10, av_counts)
        out[i] = add_poisson(sino, scale)         # float32 on assignment

    out = np.array(out)

    np.save(f"{base}/datasets/noisy_sinograms_ryan_{noise}.npy", out)
    print(f"saved noise={noise}")'''