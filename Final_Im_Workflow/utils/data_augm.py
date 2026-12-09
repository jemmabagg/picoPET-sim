import numpy as np 
from scipy import ndimage

## Functions to perform all of the transformations
 
# Image rotation (max 10 degrees)
def rotate_image(img, angle_deg, order=1):
    return ndimage.rotate(
        img,
        angle_deg,
        axes=(-2, -1),      # rotate in the (y, x) plane
        reshape=False,      # keep the original array shape
        order=order,        # interpolation order (1 = bilinear)
        mode="constant",    # pixels that come from outside the image...
        cval=0.0,           # ...are filled with zero
    )

#Left/right flip
def flip_lr(img):
    return np.flip(img, axis=-1).copy()

#Pixel shift
#NB that pixels that leave the FOV should be lost

def shift_image(img, dy, dx):
    H, W = img.shape[-2:]
    assert abs(dy) < H and abs(dx) < W, "shift larger than image"

    out = np.zeros_like(img)

    # Which rows/cols of the input survive, and where they land in the output
    src_y = slice(max(0, -dy), H - max(0, dy))
    dst_y = slice(max(0, dy),  H - max(0, -dy))
    src_x = slice(max(0, -dx), W - max(0, dx))
    dst_x = slice(max(0, dx),  W - max(0, -dx))

    out[..., dst_y, dst_x] = img[..., src_y, src_x]
    return out

    #Functions for parameter sampling

def sample_aug_params(rng, max_angle=10, min_angle=2,
                      max_shift=30, min_shift=1, p=0.5):
    """Randomly choose a NON-EMPTY set of transforms with non-trivial magnitudes."""
    # Decide which transforms to use; redraw until at least one is selected
    while True:
        use_flip, use_rot, use_shift = rng.random(3) < p
        if use_flip or use_rot or use_shift:
            break

    angle = 0.0
    if use_rot:
        # Magnitude in [min_angle, max_angle] with random sign
        angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(min_angle, max_angle))

    shift = (0, 0)
    if use_shift:
        # Redraw until the shift is at least min_shift pixels in some direction
        while True:
            dy, dx = rng.integers(-max_shift, max_shift + 1, size=2)
            if max(abs(dy), abs(dx)) >= min_shift:
                break
        shift = (int(dy), int(dx))

    return {"flip": bool(use_flip), "angle": angle, "shift": shift}


def apply_aug(img, params):
    """Apply a fixed set of augmentation parameters to an image."""
    out = img.astype(np.float32, copy=True)
    if params["flip"]:
        out = flip_lr(out)
    if params["angle"] != 0.0:
        out = rotate_image(out, params["angle"])
    if params["shift"] != (0, 0):
        out = shift_image(out, *params["shift"])
    return out

    ##Checks

def is_collision(p, q, angle_tol=0.5):
    """True if two parameter sets produce (near-)identical augmentations."""
    return (p["flip"] == q["flip"]
            and p["shift"] == q["shift"]
            and abs(p["angle"] - q["angle"]) <= angle_tol)


def brain_mask(img, rel_thresh=0.05):
    """Brain support: pixels above rel_thresh * slice maximum."""
    m = img.max()
    if m <= 0:
        return np.zeros_like(img, dtype=bool)
    return img > rel_thresh * m


def brain_retained(mask, params):
    """Fraction of brain-mask pixels still inside the FOV after augmentation."""
    n_orig = mask.sum()
    if n_orig == 0:
        return 1.0  # empty slice, nothing to cut off
    aug_mask = apply_aug(mask.astype(np.float32), params) > 0.5
    return aug_mask.sum() / n_orig

    ## Functions to randomlyy apply the transformation, one function chooses the parameters, and the other function applies the functions 

def augment_slice(img, n_aug, rng, angle_tol=0.5, max_tries=1000,
                  min_retained=0.99, rel_thresh=0.05,
                  **sampler_kwargs):
    """Generate n_aug distinct, non-identity augmentations that keep the brain in the FOV.

    Returns the stacked augmented images (n_aug, H, W) and the parameter dicts used.
    Extra keyword arguments (e.g. max_shift) are passed to sample_aug_params.
    """
    mask = brain_mask(img, rel_thresh)
    used = []
    out = []
    for _ in range(n_aug):
        for _ in range(max_tries):
            params = sample_aug_params(rng, **sampler_kwargs)
            if any(is_collision(params, q, angle_tol) for q in used):
                continue
            if brain_retained(mask, params) < min_retained:
                continue
            break
        else:
            raise RuntimeError(
                f"Could not find a valid unique augmentation after {max_tries} draws; "
                f"reduce n_aug, max_shift or max_angle, or relax min_retained."
            )
        used.append(params)
        out.append(apply_aug(img, params))
    return np.stack(out), used


def augment_dataset(images, n_aug, seed=0, **kwargs):
    """Augment every slice in an (N, H, W) stack.

    Returns the original + augmented images concatenated, plus a record of
    (source slice index, params) for every augmented image.
    Extra keyword arguments are passed to augment_slice / sample_aug_params.
    """
    rng = np.random.default_rng(seed)
    aug_images = []
    records = []
    for i, img in enumerate(images):
        augs, params_list = augment_slice(img, n_aug, rng, **kwargs)
        aug_images.append(augs)
        records.extend({"source_idx": i, **p} for p in params_list)

    aug_images = np.concatenate(aug_images, axis=0)
    combined = np.concatenate([images.astype(np.float32), aug_images], axis=0)
    return combined, records


 