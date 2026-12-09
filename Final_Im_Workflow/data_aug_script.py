from sklearn.model_selection import train_test_split
from utils.data_augm import augment_dataset
from skimage.transform import radon, iradon
import numpy as np 
from scipy import ndimage
from utils.image_ops import sum_normalise

train_ims = np.load(f"/scratch/bggjem001/pet_datasets/datasets/images_test.npy")

train_aug, aug_records = augment_dataset(train_ims, n_aug=10, seed=42,
    max_shift=10,   # largest shift, in pixels, in each of y and x
    min_shift=2,    # smallest shift that counts as a real shift
    max_angle=10.0, #rotation 
    min_angle=2.0,
)
# then build the targets from train_aug as usual

print(len(train_aug), len(train_ims))

'''val_ims = np.load(f"/scratch/bggjem001/pet_datasets/datasets/images_test.npy")

val_aug, aug_records = augment_dataset(val_ims, n_aug=10, seed=42,
    max_shift=10,   # largest shift, in pixels, in each of y and x
    min_shift=2,    # smallest shift that counts as a real shift
    max_angle=10.0, #rotation 
    min_angle=2.0,
)
# then build the targets from train_aug as usual

print(len(val_aug), len(val_ims))'''

#sinograms_train, sinograms_val = [], []
sinograms_train = []

nxd = 182
theta = np.linspace(0., 180., max(nxd, 180), endpoint=False)

for im_train in train_aug:

    #Generate Sinogram by forward projecting image
    sino = radon(im_train, theta=theta, circle=True)

    sinograms_train.append(sino)

'''for im_val in val_aug:

    #Generate Sinogram by forward projecting image
    sino = radon(im_val, theta=theta, circle=True)

    sinograms_val.append(sino)'''

np.save(f"/scratch/bggjem001/pet_datasets/datasets/sinograms_test_aug101.npy", sinograms_train)
#np.save(f"/scratch/bggjem001/pet_datasets/datasets/sinograms_val_aug10.npy", sinograms_val)

train_aug_sn = np.array([sum_normalise(im) for im in train_aug])
#val_aug_sn = np.array([sum_normalise(im) for im in val_aug])

np.save(f"/scratch/bggjem001/pet_datasets/datasets/images_test_aug101.npy", train_aug_sn)
#np.save(f"/scratch/bggjem001/pet_datasets/datasets/images_val_aug10.npy", val_aug_sn)

