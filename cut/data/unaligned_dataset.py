import os.path
from cut.data.base_dataset import BaseDataset, get_transform, compute_foreground_crop_pos, compute_center_crop_pos, compute_paired_crop_pos, curriculum_full_image_probability
from cut.data.image_folder import make_dataset
from PIL import Image
import random
import torch
import torchvision.transforms.functional as TF
from cut.util import util


class UnalignedDataset(BaseDataset):
    """
    This dataset class can load unaligned/unpaired datasets.

    It requires two directories to host training images from domain A '/path/to/data/trainA'
    and from domain B '/path/to/data/trainB' respectively.
    You can train the model with the dataset flag '--dataroot /path/to/data'.
    Similarly, you need to prepare two directories:
    '/path/to/data/testA' and '/path/to/data/testB' during test time.
    """

    def __init__(self, opt):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)
        self.dir_A = os.path.join(opt.dataroot, opt.phase + 'A')  # create a path '/path/to/data/trainA'
        self.dir_B = os.path.join(opt.dataroot, opt.phase + 'B')  # create a path '/path/to/data/trainB'

        if opt.phase == "test" and not os.path.exists(self.dir_A) \
           and os.path.exists(os.path.join(opt.dataroot, "valA")):
            self.dir_A = os.path.join(opt.dataroot, "valA")
            self.dir_B = os.path.join(opt.dataroot, "valB")

        self.A_paths = sorted(make_dataset(self.dir_A, opt.max_dataset_size))   # load images from '/path/to/data/trainA'
        self.B_paths = sorted(make_dataset(self.dir_B, opt.max_dataset_size))    # load images from '/path/to/data/trainB'
        self.A_size = len(self.A_paths)  # get the size of dataset A
        self.B_size = len(self.B_paths)  # get the size of dataset B

        # Optional silhouette masks for domain A, used by the edge loss in
        # cut_model.py when --lambda_edge > 0. Same basename as the image,
        # extension is .png to preserve binary values losslessly.
        a_mask_dirname = getattr(opt, "a_mask_dirname", None)
        if a_mask_dirname:
            self.dir_A_mask = os.path.join(opt.dataroot, a_mask_dirname)
        else:
            self.dir_A_mask = self.dir_A + "_mask"
        self.has_mask_A = os.path.isdir(self.dir_A_mask)
        if self.has_mask_A:
            print(f"Found domain-A mask directory: {self.dir_A_mask}")

        # Optional domain-B silhouette masks, used by --paired_crop and the
        # discriminator foreground weighting (real_B side).
        self.dir_B_mask = self.dir_B + "_mask"
        self.has_mask_B = os.path.isdir(self.dir_B_mask)
        if self.has_mask_B:
            print(f"Found domain-B mask directory: {self.dir_B_mask}")

    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Parameters:
            index (int)      -- a random integer for data indexing

        Returns a dictionary that contains A, B, A_paths and B_paths
            A (tensor)       -- an image in the input domain
            B (tensor)       -- its corresponding image in the target domain
            A_paths (str)    -- image paths
            B_paths (str)    -- image paths
        """
        A_path = self.A_paths[index % self.A_size]  # make sure index is within then range
        if self.opt.serial_batches:   # make sure index is within then range
            index_B = index % self.B_size
        else:   # randomize the index for domain B to avoid fixed pairs.
            index_B = random.randint(0, self.B_size - 1)
        B_path = self.B_paths[index_B]
        A_img = Image.open(A_path).convert('RGB')
        B_img = Image.open(B_path).convert('RGB')

        # Apply image transformation
        # For CUT/FastCUT mode, if in finetuning phase (learning rate is decaying),
        # do not perform resize-crop data augmentation of CycleGAN.
        is_finetuning = self.opt.isTrain and self.current_epoch > self.opt.n_epochs
        finetune_load_size = self.opt.finetune_load_size if self.opt.finetune_load_size is not None else self.opt.crop_size
        modified_opt = util.copyconf(self.opt, load_size=finetune_load_size if is_finetuning else self.opt.load_size)

        # Curriculum for random_center_patch (the standard for field-of-view
        # random tiles): decay the whole-frame (resize) probability from
        # start -> end over the schedule, so the model learns the global style
        # first and specialises to zoomed crops later.
        if 'random_center_patch' in getattr(self.opt, 'preprocess', ''):
            decay_epochs = getattr(self.opt, 'curriculum_full_image_decay_epochs', 0)
            if decay_epochs <= 0:
                decay_epochs = self.opt.n_epochs
            modified_opt._random_center_patch_full_image_prob = curriculum_full_image_probability(
                self.current_epoch,
                getattr(self.opt, 'curriculum_full_image_start_prob', 0.5),
                getattr(self.opt, 'curriculum_full_image_end_prob', 0.15),
                decay_epochs,
                getattr(self.opt, 'curriculum_decay_type', 'cosine'),
                getattr(self.opt, 'curriculum_full_image_warmup_epochs', 0),
            )

        # Foreground-biased crop path (--foreground_crop): the A crop position is
        # drawn from the A silhouette mask instead of uniformly. It obeys the SAME
        # cosine curriculum as random_center_patch: with probability
        # full_image_prob (decaying from start -> end over the schedule) take the
        # whole-frame (resize) branch below instead of a crop, so the model sees
        # mostly whole flies early and mostly zoomed crops later. The whole-frame
        # branch is a plain resize with no mask dependency; the silhouette mask is
        # only consulted when a foreground crop is actually taken.
        foreground_active = (
            getattr(self.opt, 'foreground_crop', False)
            and self.has_mask_A
            and self.current_epoch >= getattr(self.opt, 'foreground_crop_start_epoch', 0)
        )
        if foreground_active:
            fg_decay_epochs = getattr(self.opt, 'curriculum_full_image_decay_epochs', 0)
            if fg_decay_epochs <= 0:
                fg_decay_epochs = self.opt.n_epochs
            full_image_prob = curriculum_full_image_probability(
                self.current_epoch,
                getattr(self.opt, 'curriculum_full_image_start_prob', 0.5),
                getattr(self.opt, 'curriculum_full_image_end_prob', 0.15),
                fg_decay_epochs,
                getattr(self.opt, 'curriculum_decay_type', 'cosine'),
                getattr(self.opt, 'curriculum_full_image_warmup_epochs', 0),
            )
            if random.random() >= full_image_prob:
                return self._getitem_foreground_crop(A_path, B_path, A_img, B_img)
            # else: fall through to the whole-frame resize path below (true full
            # frame). For the disc / paired arms the B mask is not emitted on these
            # whole-frame samples, so their weighting/pairing simply applies to the
            # crop samples and these fall back to the standard global loss.

        transform = get_transform(modified_opt)

        # Snapshot RNG state so the optional A mask receives the exact same
        # random spatial transforms (crop, flip) as A.
        py_state = random.getstate()
        torch_state = torch.get_rng_state()
        A = transform(A_img)
        B = transform(B_img)

        result = {'A': A, 'B': B, 'A_paths': A_path, 'B_paths': B_path}

        if self.has_mask_A:
            mask_path = os.path.join(
                self.dir_A_mask, os.path.splitext(os.path.basename(A_path))[0] + ".png"
            )
            A_mask_pil = Image.open(mask_path).convert("L")
            random.setstate(py_state)
            torch.set_rng_state(torch_state)
            # Same spatial transforms, but NEAREST interpolation (preserve binary
            # boundary) and no Normalize (mask should stay in [0, 1]).
            mask_transform = get_transform(modified_opt, method=Image.NEAREST, convert=False)
            A_mask_pil = mask_transform(A_mask_pil)
            A_mask = TF.to_tensor(A_mask_pil)
            A_mask = (A_mask > 0.5).float()
            result["A_mask"] = A_mask

        return result

    def _getitem_foreground_crop(self, A_path, B_path, A_img, B_img):
        """Foreground-biased crop variant of __getitem__ (--foreground_crop).

        The A crop position is sampled from the A silhouette mask (periphery
        up-weighted so leg tips are not under-represented); the A mask is cropped
        identically. B, whose subject is already frame-centered, gets a centered
        crop so the two crop distributions stay comparable. Reuses the 'crop'
        preprocess with an explicit crop_pos so power-of-2 / tensor / normalize
        stay exactly as in the standard path.
        """
        crop_size = self.opt.crop_size
        mask_path = os.path.join(
            self.dir_A_mask, os.path.splitext(os.path.basename(A_path))[0] + ".png"
        )
        A_mask_pil = Image.open(mask_path).convert("L")

        crop_pos_A = compute_foreground_crop_pos(
            A_mask_pil, crop_size, getattr(self.opt, 'foreground_periphery_power', 1.0)
        )
        # Domain-B crop position. Load the B mask only when it is needed
        # (--paired_crop or discriminator foreground weighting). With
        # --paired_crop, place the B crop on the B foreground nearest the A crop
        # center so both crops land on comparable body regions; otherwise center.
        paired_crop = getattr(self.opt, 'paired_crop', False)
        need_b_mask = self.has_mask_B and (
            paired_crop
            or getattr(self.opt, 'discriminator_foreground_weight', 1.0) < 1.0
        )
        B_mask_pil = None
        if need_b_mask:
            b_mask_path = os.path.join(
                self.dir_B_mask, os.path.splitext(os.path.basename(B_path))[0] + ".png"
            )
            if os.path.isfile(b_mask_path):
                B_mask_pil = Image.open(b_mask_path).convert("L")

        if paired_crop and B_mask_pil is not None:
            target_center = (
                crop_pos_A[0] + crop_size // 2,
                crop_pos_A[1] + crop_size // 2,
            )
            crop_pos_B = compute_paired_crop_pos(B_mask_pil, target_center, crop_size)
        else:
            crop_pos_B = compute_center_crop_pos(
                B_img.size, crop_size, getattr(self.opt, 'center_patch_offset', 0)
            )

        flip_A = (not self.opt.no_flip) and (random.random() < 0.5)
        flip_B = (not self.opt.no_flip) and (random.random() < 0.5)

        crop_opt = util.copyconf(self.opt, preprocess='crop')

        A = get_transform(crop_opt, params={'crop_pos': crop_pos_A, 'flip': flip_A})(A_img)
        B = get_transform(crop_opt, params={'crop_pos': crop_pos_B, 'flip': flip_B})(B_img)

        result = {'A': A, 'B': B, 'A_paths': A_path, 'B_paths': B_path}

        a_mask_transform = get_transform(
            crop_opt,
            params={'crop_pos': crop_pos_A, 'flip': flip_A},
            method=Image.NEAREST,
            convert=False,
        )
        A_mask = TF.to_tensor(a_mask_transform(A_mask_pil))
        result["A_mask"] = (A_mask > 0.5).float()

        if B_mask_pil is not None:
            b_mask_transform = get_transform(
                crop_opt,
                params={'crop_pos': crop_pos_B, 'flip': flip_B},
                method=Image.NEAREST,
                convert=False,
            )
            B_mask = TF.to_tensor(b_mask_transform(B_mask_pil))
            result["B_mask"] = (B_mask > 0.5).float()
        return result

    def __len__(self):
        """Return the total number of images in the dataset.

        As we have two datasets with potentially different number of images,
        we take a maximum of
        """
        return max(self.A_size, self.B_size)
