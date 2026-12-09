import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from models.extramlem import extraCNN
from models.mlem_dataset import MLEMDataset
from utils.image_ops import normalise, sum_normalise
import gc
from skimage.transform import radon
from utils.mlem import mlem_reco


def evaluate(model, loader, loss_function, device):
    """Mean loss over a loader, in eval mode, with fixed weights."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device).float(), y.to(device).float()
            total += loss_function(model(x), y).item()
    return total / len(loader)


#Setup
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

images_train = np.load("/scratch/bggjem001/pet_datasets/datasets/Unaugmented/images_train_sn.npy")
images_val   = np.load("/scratch/bggjem001/pet_datasets/datasets/Unaugmented/images_val_sn.npy")

#Sum-norm changes the pixel intensities - they are now very small, and so before training we scale them up so that the model is able to learn properly
scale = 182 * 182

images_train *= scale
images_val   *= scale

noise_levels = [0, 1.0, 2.0, 3.0]

save_every = 6

out_dir = "/scratch/bggjem001/picoPET-sim/Final_Im_Workflow/model_weights"

for noise in noise_levels:

    for it in range(save_every, 31, save_every):

        prefix = "clean" if noise == 0 else f"noisy{noise}"
        mlem_prefix = '' if noise == 0 else f"noisy{noise}_"

        print(f"Running {prefix}, MLEM iteration {it}")

        #Loading in the training and val data
        mlem_images_train = np.load(f"/scratch/bggjem001/pet_datasets/datasets/Unaugmented/{mlem_prefix}mlem{it}_train_unaug.npy")
        mlem_images_val = np.load(f"/scratch/bggjem001/pet_datasets/datasets/Unaugmented/{mlem_prefix}mlem{it}_val_unaug.npy")

        #Normalise the reconstructed images
        mlem_images_train = np.array([sum_normalise(im) * scale for im in mlem_images_train])
        mlem_images_val   = np.array([sum_normalise(im) * scale for im in mlem_images_val])

        train_dataset = MLEMDataset(mlem_images_train, images_train)
        val_dataset = MLEMDataset(mlem_images_val, images_val)

        train_loader      = DataLoader(train_dataset, batch_size=10, shuffle=True)
        train_eval_loader = DataLoader(train_dataset, batch_size=10, shuffle=False)  # for like-for-like evaluation
        val_loader        = DataLoader(val_dataset, batch_size=10)

        #Model
        model = extraCNN().to(device)
        loss_function = nn.MSELoss()
        optim = torch.optim.Adam(model.parameters(), lr=1e-3)

        epochs = 30
        train_loss_running = []   # mean over batches during the epoch (changing weights, train mode)
        train_loss_eval = []      # end-of-epoch, eval mode, fixed weights
        val_loss = []             # end-of-epoch, eval mode, fixed weights

        # Epoch 0: untrained model, so both curves share a starting point
        train_loss_eval.append(evaluate(model, train_eval_loader, loss_function, device))
        val_loss.append(evaluate(model, val_loader, loss_function, device))
        print(f"Epoch 0 | Train (eval): {train_loss_eval[-1]:.6f} | Val: {val_loss[-1]:.6f}")

        for epoch in range(epochs):

            #Training
            model.train()
            running = 0.0

            for mlem_im, target in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):

                mlem_im = mlem_im.to(device).float()
                target = target.to(device).float()

                output = model(mlem_im)
                loss = loss_function(output, target)
                optim.zero_grad()
                loss.backward()
                optim.step()

                running += loss.item()

            train_loss_running.append(running / len(train_loader))

            #Like-for-like evaluation at end of epoch
            train_loss_eval.append(evaluate(model, train_eval_loader, loss_function, device))
            val_loss.append(evaluate(model, val_loader, loss_function, device))

            print(f"Epoch {epoch+1} | Train (eval): {train_loss_eval[-1]:.6f} "
                  f"| Val: {val_loss[-1]:.6f} | Train (running): {train_loss_running[-1]:.6f}")

        #Saving the model and losses
        torch.save(model.state_dict(), f"{out_dir}/{prefix}_extra{it}_unaug.pth")

        # train_loss_eval and val_loss have length epochs+1 (index 0 = untrained)
        np.save(f"{out_dir}/{prefix}_extra{it}_train_loss_unaug.npy", train_loss_eval)
        np.save(f"{out_dir}/{prefix}_extra{it}_val_loss_unaug.npy", val_loss)
        np.save(f"{out_dir}/{prefix}_extra{it}_train_loss_running_unaug.npy", train_loss_running)

        print(f"Model {prefix} {it} trained")

        del mlem_images_train, mlem_images_val, train_dataset, val_dataset
        del train_loader, train_eval_loader, val_loader, model, optim
        torch.cuda.empty_cache()
        gc.collect()


print("All models trained")




    

