"""This module implements an abstract base class (ABC) 'BaseDataset' for datasets.

It also includes common transformation functions (e.g., get_transform, __scale_width), which can be later used in subclasses.
"""
import random
import numpy as np
import torch.utils.data as data
from PIL import Image
import torchvision.transforms as transforms
from abc import ABC, abstractmethod


class BaseDataset(data.Dataset, ABC):
    """This class is an abstract base class (ABC) for datasets.

    To create a subclass, you need to implement the following four functions:
    -- <__init__>:                      initialize the class, first call BaseDataset.__init__(self, opt).
    -- <__len__>:                       return the size of dataset.
    -- <__getitem__>:                   get a data point.
    -- <modify_commandline_options>:    (optionally) add dataset-specific options and set default options.
    """

    def __init__(self, opt):
        """Initialize the class; save the options in the class

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        self.opt = opt
        self.root = opt.dataroot
        self.current_epoch = 0

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.
        """
        return parser

    @abstractmethod
    def __len__(self):
        """Return the total number of images in the dataset."""
        return 0

    @abstractmethod
    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Parameters:
            index - - a random integer for data indexing

        Returns:
            a dictionary of data with their names. It ususally contains the data itself and its metadata information.
        """
        pass


def get_params(opt, size):
    w, h = size
    new_h = h
    new_w = w
    if opt.preprocess == 'resize_and_crop':
        new_h = new_w = opt.load_size
    elif opt.preprocess == 'scale_width_and_crop':
        new_w = opt.load_size
        new_h = opt.load_size * h // w

    x = random.randint(0, np.maximum(0, new_w - opt.crop_size))
    y = random.randint(0, np.maximum(0, new_h - opt.crop_size))

    flip = random.random() > 0.5

    return {'crop_pos': (x, y), 'flip': flip}


def get_transform(opt, params=None, grayscale=False, method=Image.BICUBIC, convert=True):
    transform_list = []
    if grayscale:
        transform_list.append(transforms.Grayscale(1))
    if 'fixsize' in opt.preprocess:
        transform_list.append(transforms.Resize(params["size"], method))
    if 'resize' in opt.preprocess:
        osize = [opt.load_size, opt.load_size]
        if "gta2cityscapes" in opt.dataroot:
            osize[0] = opt.load_size // 2
        transform_list.append(transforms.Resize(osize, method))
    elif 'scale_width' in opt.preprocess:
        transform_list.append(transforms.Lambda(lambda img: __scale_width(img, opt.load_size, opt.crop_size, method)))
    elif 'scale_shortside' in opt.preprocess:
        transform_list.append(transforms.Lambda(lambda img: __scale_shortside(img, opt.load_size, opt.crop_size, method)))

    if 'zoom' in opt.preprocess:
        if params is None:
            transform_list.append(transforms.Lambda(lambda img: __random_zoom(img, opt.load_size, opt.crop_size, method)))
        else:
            transform_list.append(transforms.Lambda(lambda img: __random_zoom(img, opt.load_size, opt.crop_size, method, factor=params["scale_factor"])))

    if 'crop' in opt.preprocess:
        if params is None or 'crop_pos' not in params:
            transform_list.append(transforms.RandomCrop(opt.crop_size))
        else:
            transform_list.append(transforms.Lambda(lambda img: __crop(img, params['crop_pos'], opt.crop_size)))
    if 'center_patch_batch' in opt.preprocess:
        # batch-level center patch is applied in dataloader collate_fn
        pass
    elif 'random_center_patch' in opt.preprocess:
        distribution = getattr(opt, 'center_patch_distribution', 'uniform')
        full_image_prob = getattr(opt, '_random_center_patch_full_image_prob', 0.5)
        transform_list.append(transforms.Lambda(lambda img: __random_center_patch(img, opt.crop_size, opt.center_patch_offset, method, distribution=distribution, full_image_prob=full_image_prob)))
    elif 'center_patch' in opt.preprocess:
        distribution = getattr(opt, 'center_patch_distribution', 'uniform')
        transform_list.append(transforms.Lambda(lambda img: __center_patch(img, opt.crop_size, opt.center_patch_offset, distribution=distribution)))
    elif 'patch' in opt.preprocess:
        transform_list.append(transforms.Lambda(lambda img: __patch(img, params['patch_index'], opt.crop_size)))

    if 'trim' in opt.preprocess:
        transform_list.append(transforms.Lambda(lambda img: __trim(img, opt.crop_size)))

    # if opt.preprocess == 'none':
    transform_list.append(transforms.Lambda(lambda img: __make_power_2(img, base=4, method=method)))

    if not opt.no_flip:
        if params is None or 'flip' not in params:
            transform_list.append(transforms.RandomHorizontalFlip())
        elif 'flip' in params:
            transform_list.append(transforms.Lambda(lambda img: __flip(img, params['flip'])))

    if convert:
        transform_list += [transforms.ToTensor()]
        if grayscale:
            transform_list += [transforms.Normalize((0.5,), (0.5,))]
        else:
            transform_list += [transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    return transforms.Compose(transform_list)


def __make_power_2(img, base, method=Image.BICUBIC):
    ow, oh = img.size
    h = int(round(oh / base) * base)
    w = int(round(ow / base) * base)
    if h == oh and w == ow:
        return img

    return img.resize((w, h), method)


def __random_zoom(img, target_width, crop_width, method=Image.BICUBIC, factor=None):
    if factor is None:
        zoom_level = np.random.uniform(0.8, 1.0, size=[2])
    else:
        zoom_level = (factor[0], factor[1])
    iw, ih = img.size
    zoomw = max(crop_width, iw * zoom_level[0])
    zoomh = max(crop_width, ih * zoom_level[1])
    img = img.resize((int(round(zoomw)), int(round(zoomh))), method)
    return img


def __scale_shortside(img, target_width, crop_width, method=Image.BICUBIC):
    ow, oh = img.size
    shortside = min(ow, oh)
    if shortside >= target_width:
        return img
    else:
        scale = target_width / shortside
        return img.resize((round(ow * scale), round(oh * scale)), method)


def __trim(img, trim_width):
    ow, oh = img.size
    if ow > trim_width:
        xstart = np.random.randint(ow - trim_width)
        xend = xstart + trim_width
    else:
        xstart = 0
        xend = ow
    if oh > trim_width:
        ystart = np.random.randint(oh - trim_width)
        yend = ystart + trim_width
    else:
        ystart = 0
        yend = oh
    return img.crop((xstart, ystart, xend, yend))


def __scale_width(img, target_width, crop_width, method=Image.BICUBIC):
    ow, oh = img.size
    if ow == target_width and oh >= crop_width:
        return img
    w = target_width
    h = int(max(target_width * oh / ow, crop_width))
    return img.resize((w, h), method)


def __crop(img, pos, size):
    ow, oh = img.size
    x1, y1 = pos
    tw = th = size
    if (ow > tw or oh > th):
        return img.crop((x1, y1, x1 + tw, y1 + th))
    return img


def __patch(img, index, size):
    ow, oh = img.size
    nw, nh = ow // size, oh // size
    roomx = ow - nw * size
    roomy = oh - nh * size
    startx = np.random.randint(int(roomx) + 1)
    starty = np.random.randint(int(roomy) + 1)

    index = index % (nw * nh)
    ix = index // nh
    iy = index % nh
    gridx = startx + ix * size
    gridy = starty + iy * size
    return img.crop((gridx, gridy, gridx + size, gridy + size))

def __center_patch(img, size, max_offset=50, distribution='uniform'):
    """Crop a `size`x`size` patch around the image center with a random offset.

    distribution='uniform'  -- dx, dy ~ Uniform[-max_offset, max_offset]
    distribution='gaussian' -- dx, dy ~ Normal(0, sigma=max_offset), clipped
                               to the image boundaries.
    """
    ow, oh = img.size
    gridx = max(0, (ow - size) // 2)
    gridy = max(0, (oh - size) // 2)

    x_min_shift = -gridx
    x_max_shift = (ow - size) - gridx
    y_min_shift = -gridy
    y_max_shift = (oh - size) - gridy

    if distribution == 'gaussian':
        sigma = max(0.0, float(max_offset))
        if sigma > 0:
            dx = int(round(random.gauss(0.0, sigma)))
            dy = int(round(random.gauss(0.0, sigma)))
        else:
            dx, dy = 0, 0
        dx = max(x_min_shift, min(x_max_shift, dx))
        dy = max(y_min_shift, min(y_max_shift, dy))
    else:
        max_offset = int(max(0, max_offset))
        dx = random.randint(max(-max_offset, x_min_shift), min(max_offset, x_max_shift))
        dy = random.randint(max(-max_offset, y_min_shift), min(max_offset, y_max_shift))

    gridx += dx
    gridy += dy
    return img.crop((gridx, gridy, gridx + size, gridy + size))

def curriculum_full_image_probability(
    epoch, start_prob, end_prob, decay_epochs, decay_type='cosine', warmup_epochs=0
):
    """Probability of the whole-frame (resize) branch of random_center_patch.

    Implements the standard curriculum for field-of-view random tiles: start
    with mostly whole-frame views (easy -- the model first learns the global
    style of the whole fly) and smoothly decay toward mostly zoomed-in native
    crops (hard -- fine body-part texture), settling at a nonzero floor that is
    kept as a global-consistency regularizer.

    epoch is 1-indexed. The probability is held at start_prob for the first
    warmup_epochs epochs (a pure whole-frame warmup), then decays start_prob ->
    end_prob, reaching end_prob at decay_epochs and staying there afterwards.
    decay_type is 'cosine' (smooth ease-out) or 'linear'. decay_epochs <= 0
    disables the decay (constant start_prob). warmup_epochs defaults to 0 (decay
    from epoch 1). Reach the floor a few epochs before the LR anneal begins so
    the input distribution is fixed before and throughout the anneal.
    """
    if decay_epochs is None or decay_epochs <= 0:
        return start_prob
    warmup = max(0, int(warmup_epochs))
    if epoch <= warmup:
        return start_prob
    span = decay_epochs - warmup
    if span <= 0:
        return end_prob
    progress = (epoch - warmup - 1) / float(span)
    progress = min(1.0, max(0.0, progress))
    if decay_type == 'linear':
        remaining = 1.0 - progress
    else:  # cosine ease-out
        remaining = 0.5 * (1.0 + np.cos(np.pi * progress))
    return end_prob + (start_prob - end_prob) * remaining


def __random_center_patch(img, size, max_offset=50, method=Image.BICUBIC,
                          distribution='uniform', full_image_prob=0.5):
    """With probability full_image_prob, resize the whole frame to `size`
    (global, easy view); otherwise take a native-scale center patch (zoomed,
    fine-texture view). full_image_prob is set per epoch by the curriculum
    schedule; the 0.5 default preserves the original flat 50/50 behaviour.
    """
    if random.random() < full_image_prob:
        # whole frame resized down -- global view
        return transforms.Resize((size, size), method)(img)
    # native-scale zoomed crop -- fine-texture view
    return __center_patch(img, size, max_offset, distribution=distribution)


def compute_foreground_crop_pos(mask_pil, crop_size, periphery_power=1.0):
    """Sample a top-left crop position (x0, y0) biased toward the foreground.

    The crop center is drawn from a probability map

        P(center) proportional to  foreground(center) * (1 + d_normalized)^periphery_power

    where d_normalized is the center's distance from the foreground centroid,
    normalized to [0, 1]. periphery_power > 0 up-weights the periphery so thin
    peripheral structures (leg tips) are not under-represented relative to the
    bulky central body; periphery_power == 0 gives a flat foreground bias.

    Only centers whose crop_size window stays fully in-bounds are considered.
    Falls back to a centered / uniform in-bounds position when the mask has no
    usable foreground. Returns an (x0, y0) top-left corner for use as the
    'crop_pos' param of get_transform with a 'crop' preprocess.
    """
    mask = np.asarray(mask_pil.convert("L"), dtype=np.float32)
    height, width = mask.shape
    foreground = (mask > 127).astype(np.float32)

    half = crop_size // 2
    # Valid band of crop *centers* that keep the window fully in-bounds.
    y_low, y_high = half, height - (crop_size - half)
    x_low, x_high = half, width - (crop_size - half)
    if y_high <= y_low or x_high <= x_low:
        # Image smaller than the crop along some axis: center as best we can.
        return (max(0, (width - crop_size) // 2), max(0, (height - crop_size) // 2))

    valid_foreground = foreground[y_low:y_high, x_low:x_high]
    if valid_foreground.sum() == 0:
        # No foreground where a legal crop can be centered: uniform fallback.
        center_y = random.randint(y_low, y_high - 1)
        center_x = random.randint(x_low, x_high - 1)
        return (center_x - half, center_y - half)

    foreground_ys, foreground_xs = np.nonzero(foreground)
    centroid_y = foreground_ys.mean()
    centroid_x = foreground_xs.mean()
    grid_y, grid_x = np.mgrid[y_low:y_high, x_low:x_high]
    distance = np.sqrt((grid_y - centroid_y) ** 2 + (grid_x - centroid_x) ** 2)
    distance /= distance.max() + 1e-6

    weights = valid_foreground * (1.0 + distance) ** periphery_power
    flat_weights = weights.ravel()
    total_weight = flat_weights.sum()
    if total_weight <= 0:
        center_y = random.randint(y_low, y_high - 1)
        center_x = random.randint(x_low, x_high - 1)
        return (center_x - half, center_y - half)

    chosen = np.random.choice(flat_weights.size, p=flat_weights / total_weight)
    band_width = weights.shape[1]
    center_y = y_low + chosen // band_width
    center_x = x_low + chosen % band_width
    return (int(center_x - half), int(center_y - half))


def compute_center_crop_pos(img_size, crop_size, max_offset=0):
    """Top-left crop position for a centered crop with an optional random offset.

    Used for the maskless domain (B), whose subject is already frame-centered,
    so that B crops mirror the foreground-centered distribution of A crops
    instead of being uniform random -- keeping the two crop distributions
    comparable (they should differ in style, not in framing).
    """
    width, height = img_size
    base_x = max(0, (width - crop_size) // 2)
    base_y = max(0, (height - crop_size) // 2)
    x_max_shift = max(0, width - crop_size) - base_x
    y_max_shift = max(0, height - crop_size) - base_y
    offset = int(max(0, max_offset))
    dx = random.randint(max(-offset, -base_x), min(offset, x_max_shift)) if base_x + x_max_shift > 0 else 0
    dy = random.randint(max(-offset, -base_y), min(offset, y_max_shift)) if base_y + y_max_shift > 0 else 0
    return (base_x + dx, base_y + dy)


def compute_paired_crop_pos(mask_pil, target_center, crop_size):
    """Top-left crop position centered on the mask foreground nearest a target.

    Used to pair the domain-B crop with the domain-A crop: given the A crop's
    center (target_center = (x, y)), place the B crop on the B foreground pixel
    closest to that same location, so both crops land on comparable body regions
    (both flies are aligned and centered). The center is clamped so the crop
    stays in bounds; falls back to a centered crop when the mask is empty.
    """
    mask = np.asarray(mask_pil.convert("L"), dtype=np.float32)
    height, width = mask.shape
    half = crop_size // 2
    x_low, x_high = half, width - (crop_size - half)
    y_low, y_high = half, height - (crop_size - half)
    if x_high <= x_low or y_high <= y_low:
        return (max(0, (width - crop_size) // 2), max(0, (height - crop_size) // 2))

    foreground_ys, foreground_xs = np.nonzero(mask > 127)
    if foreground_ys.size == 0:
        return compute_center_crop_pos((width, height), crop_size)

    target_x, target_y = target_center
    nearest = np.argmin(
        (foreground_xs - target_x) ** 2 + (foreground_ys - target_y) ** 2
    )
    center_x = int(np.clip(foreground_xs[nearest], x_low, x_high - 1))
    center_y = int(np.clip(foreground_ys[nearest], y_low, y_high - 1))
    return (center_x - half, center_y - half)


def compute_centroid_crop_pos(mask_pil, crop_size, jitter=0):
    """Top-left crop position centered on the mask's center of mass.

    For the per-body-part models: the crop frames the SAME part on every sample
    by placing the window on the centroid of the (single body-part) mask, rather
    than sampling a random foreground point. An optional uniform jitter of
    +/- `jitter` px per axis adds a little translation variety without drifting
    off the part. Clamped so the window stays in bounds; centered fallback when
    the mask is empty or the image is smaller than the crop.
    """
    mask = np.asarray(mask_pil.convert("L"), dtype=np.float32)
    height, width = mask.shape
    half = crop_size // 2
    foreground_ys, foreground_xs = np.nonzero(mask > 127)
    if foreground_xs.size == 0:
        return (max(0, (width - crop_size) // 2), max(0, (height - crop_size) // 2))
    center_x = float(foreground_xs.mean())
    center_y = float(foreground_ys.mean())
    if jitter > 0:
        center_x += random.uniform(-jitter, jitter)
        center_y += random.uniform(-jitter, jitter)
    x0 = int(round(center_x - half))
    y0 = int(round(center_y - half))
    x0 = max(0, min(x0, max(0, width - crop_size)))
    y0 = max(0, min(y0, max(0, height - crop_size)))
    return (x0, y0)


def compute_joint_crop_pos(center_xy, img_size, crop_size, jitter=0):
    """Top-left crop position centered on an explicit keypoint (e.g. a leg joint).

    Like compute_centroid_crop_pos but the center is given directly as an (x, y)
    keypoint in image pixel coordinates rather than read from a mask. Used by
    --joint_crop so the per-leg-joint models frame the joint on every sample.
    An optional uniform jitter of +/- `jitter` px per axis adds translation
    variety. Clamped so the window stays in bounds.
    """
    width, height = img_size
    half = crop_size // 2
    center_x = float(center_xy[0])
    center_y = float(center_xy[1])
    if jitter > 0:
        center_x += random.uniform(-jitter, jitter)
        center_y += random.uniform(-jitter, jitter)
    x0 = int(round(center_x - half))
    y0 = int(round(center_y - half))
    x0 = max(0, min(x0, max(0, width - crop_size)))
    y0 = max(0, min(y0, max(0, height - crop_size)))
    return (x0, y0)


def rotate_about_center(img, angle_deg, center, method=Image.BICUBIC, fill=0):
    """Rotate a PIL image by `angle_deg` about `center` (x, y), keeping its size.

    Used by --crop_rotation_deg: the full image is rotated about the crop center
    before the fixed window is cut, so the window content is the rotated scene and
    corners that stay inside the original frame keep real pixels (areas rotated in
    from outside the frame are filled with `fill`). A no-op when angle is 0.
    """
    if angle_deg == 0.0:
        return img
    return img.rotate(angle_deg, resample=method, center=center, expand=False, fillcolor=fill)


def compute_mirrored_crop_pos(a_crop_center, a_size, b_size, crop_size):
    """Top-left crop position for B framing the SAME relative location as A.

    Both flies are centered and similarly framed, so placing the B crop at the
    position of the A crop -- scaled by the B/A size ratio in case the two
    domains differ in resolution -- lands it on the same body part on average,
    without needing a per-part mask for B. a_crop_center is the (x, y) center of
    the A crop window in A pixel coordinates; a_size / b_size are PIL (w, h)
    sizes. Clamped to stay in bounds.
    """
    a_width, a_height = a_size
    b_width, b_height = b_size
    a_center_x, a_center_y = a_crop_center
    center_x = a_center_x / max(1, a_width) * b_width
    center_y = a_center_y / max(1, a_height) * b_height
    half = crop_size // 2
    x0 = int(round(center_x - half))
    y0 = int(round(center_y - half))
    x0 = max(0, min(x0, max(0, b_width - crop_size)))
    y0 = max(0, min(y0, max(0, b_height - crop_size)))
    return (x0, y0)


def __flip(img, flip):
    if flip:
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


def __print_size_warning(ow, oh, w, h):
    """Print warning information about image size(only print once)"""
    if not hasattr(__print_size_warning, 'has_printed'):
        print("The image size needs to be a multiple of 4. "
              "The loaded image size was (%d, %d), so it was adjusted to "
              "(%d, %d). This adjustment will be done to all images "
              "whose sizes are not multiples of 4" % (ow, oh, w, h))
        __print_size_warning.has_printed = True
