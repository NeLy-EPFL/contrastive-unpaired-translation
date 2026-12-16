import json
import os.path
from cut.data.base_dataset import BaseDataset, get_transform, compute_foreground_crop_pos, compute_center_crop_pos, compute_paired_crop_pos, compute_centroid_crop_pos, compute_joint_crop_pos, compute_mirrored_crop_pos, compute_keypoint_matched_crop_pos, estimate_body_scale, compute_nearest_leg_crop_pos, compute_nearest_leg_crop_pos_from_position_map, LEG_POSITION_PARAMETERS_FILENAME, rotate_about_center, rotate_crop_window, curriculum_full_image_probability
import numpy as np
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

        # Whether this run emits a domain-B mask for EVERY sample. B masks are
        # consumed only by --paired_crop (B crop placement) and the discriminator
        # foreground weighting (real_B side). Decide this ONCE, here, not per
        # sample: every item in a batch must carry the same dict keys or torch's
        # default_collate raises KeyError('B_mask'). The crop path emits the real
        # cropped B mask; the whole-frame branch and any frame whose B mask file
        # is absent emit a neutral all-foreground mask instead -- a no-op
        # downstream, since an all-ones weight reduces to the standard CUT loss.
        self.emit_B_mask = self.has_mask_B and (
            getattr(opt, "paired_crop", False)
            or getattr(opt, "discriminator_foreground_weight", 1.0) < 1.0
        )
        self._warned_missing_b_mask = False

        # --real_leg_snap: the B crop snaps to the nearest real leg pixel. Uses the
        # precomputed leg-position maps in <phase>B_leg_position/ when present
        # (fast), otherwise derives the legs from the B silhouettes on the fly.
        # With neither the mode cannot work, so fail loudly instead of silently
        # training on the mirrored window.
        self.real_leg_snap = getattr(opt, "real_leg_snap", False)
        self.dir_B_leg_position = self.dir_B + "_leg_position"
        self.has_leg_position_B = self.real_leg_snap and os.path.isdir(self.dir_B_leg_position)
        if self.has_leg_position_B:
            self._check_leg_position_parameters(opt)
            print(f"[real_leg_snap] using precomputed leg-position maps: {self.dir_B_leg_position}")
        elif self.real_leg_snap:
            if not self.has_mask_B:
                raise FileNotFoundError(
                    f"--real_leg_snap needs domain-B leg-position maps at "
                    f"'{self.dir_B_leg_position}' or silhouettes at '{self.dir_B_mask}'. "
                    f"Run extract_foreground_masks.py, then extract_real_leg_position_maps.py."
                )
            print(
                f"[real_leg_snap] no '{self.dir_B_leg_position}'; computing legs from the "
                f"B silhouettes on the fly (slower: run extract_real_leg_position_maps.py)."
            )
        self._warned_real_leg_snap_fallback = False

        # --joint_crop: center each A crop on a leg joint keypoint (random leg per
        # sample) instead of the part-mask centroid. Load the keypoint NPZ now and
        # resolve, for the requested joint, the segment column whose PROXIMAL
        # endpoint IS that joint, for every requested leg.
        self.joint_crop = getattr(opt, "joint_crop", False)
        if self.joint_crop:
            self._init_joint_index(opt)
        self._warned_missing_joint = False

        # --keypoint_matched_crop: A keypoints from the annotation NPZ, B keypoints
        # from the keypoint-labeller NPZ; both as (30+, 2) arrays, NaN when unknown.
        self.keypoint_matched_crop = getattr(opt, "keypoint_matched_crop", False)
        if self.keypoint_matched_crop:
            self._init_keypoint_matching(opt)
        self._warned_keypoint_match_fallback = False

    def _check_leg_position_parameters(self, opt):
        """The maps bake in the body radius and minimum leg-piece size: they must match the run's options."""
        parameters_path = os.path.join(self.dir_B_leg_position, LEG_POSITION_PARAMETERS_FILENAME)
        if not os.path.isfile(parameters_path):
            raise FileNotFoundError(
                f"--real_leg_snap: '{parameters_path}' is missing, so it is unknown which "
                f"settings the leg-position maps were made with. Re-run extract_real_leg_position_maps.py."
            )
        with open(parameters_path) as parameters_file:
            parameters = json.load(parameters_file)
        expected = {
            "body_opening_radius": getattr(opt, "real_leg_body_opening_radius", 20),
            "minimum_piece_area": getattr(opt, "real_leg_minimum_piece_area", 300),
        }
        mismatched = {key: (parameters.get(key), value) for key, value in expected.items() if parameters.get(key) != value}
        if mismatched:
            raise ValueError(
                f"--real_leg_snap: leg-position maps in '{self.dir_B_leg_position}' were made with "
                f"different settings than this run (map value, run value): {mismatched}. Re-run "
                f"extract_real_leg_position_maps.py with the run's settings, or match the run's options."
            )

    # Joint -> the leg segment whose PROXIMAL endpoint coincides with that joint.
    _JOINT_CHILD_SUFFIX = {
        "femur_tibia": "tibia",     # femur-tibia joint = tibia proximal end
        "tibia_tarsus": "tarsus1",  # tibia-tarsus joint = tarsus1 proximal end
    }

    def _init_joint_index(self, opt):
        if opt.joint_name is None:
            raise ValueError("--joint_crop requires --joint_name {femur_tibia|tibia_tarsus}")
        suffix = self._JOINT_CHILD_SUFFIX[opt.joint_name]
        self.joint_legs = [leg.strip() for leg in opt.joint_legs.split(",") if leg.strip()]
        if not self.joint_legs:
            raise ValueError("--joint_legs resolved to an empty list")

        ann_root = opt.joint_annotation_root or os.path.join(opt.dataroot, "annotations")
        split_A = os.path.basename(self.dir_A)  # e.g. 'trainA'
        npz_path = os.path.join(ann_root, f"{split_A}_{opt.joint_annotation_suffix}.npz")
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(
                f"--joint_crop: keypoint annotation NPZ not found at '{npz_path}'. "
                f"Expected a [N, K, 2, 2] file with keys rel_paths / xy / segment_names "
                f"(as written by poseforge extract_dataset_bodypart.py) for this split."
            )
        data = np.load(npz_path, allow_pickle=False)
        for key in ("rel_paths", "xy", "segment_names"):
            if key not in data:
                raise ValueError(f"--joint_crop: missing key '{key}' in {npz_path}")
        xy = data["xy"].astype(np.float32, copy=False)  # [N, K, 2, 2]
        segment_names = [str(name) for name in data["segment_names"].tolist()]
        segment_to_col = {name: i for i, name in enumerate(segment_names)}

        # Column (in xy) of the child segment for each requested leg; its endpoint
        # index 0 (proximal) is the joint point.
        self.joint_cols = {}
        for leg in self.joint_legs:
            seg_name = f"{leg}_{suffix}"
            if seg_name not in segment_to_col:
                raise ValueError(
                    f"--joint_crop: segment '{seg_name}' (for leg '{leg}', joint "
                    f"'{opt.joint_name}') is not in segment_names of {npz_path}. "
                    f"Available: {segment_names}"
                )
            self.joint_cols[leg] = segment_to_col[seg_name]

        path_to_row = {}
        for row, raw in enumerate(data["rel_paths"].tolist()):
            path_to_row[str(raw)] = row
        self._joint_xy = xy
        self._joint_path_to_row = path_to_row
        print(
            f"[joint_crop] loaded {xy.shape[0]} frames from {npz_path}; joint "
            f"'{opt.joint_name}' on legs {self.joint_legs}"
        )

    # Proximal joint of each annotated leg segment, in canonical joint order
    # (ThC, CTr, FTi, TiTa); the Claw is the distal end of tarsus1.
    _KEYPOINT_LEGS = ["lf", "lm", "lh", "rf", "rm", "rh"]
    _KEYPOINT_SEGMENTS = ["coxa", "trochanterfemur", "tibia", "tarsus1"]

    def _init_keypoint_matching(self, opt):
        annotation_root = opt.joint_annotation_root or os.path.join(opt.dataroot, "annotations")
        split_A = os.path.basename(self.dir_A)
        a_path = os.path.join(annotation_root, f"{split_A}_{opt.joint_annotation_suffix}.npz")
        if not os.path.isfile(a_path):
            raise FileNotFoundError(f"--keypoint_matched_crop: A keypoint NPZ not found at '{a_path}'")
        a_data = np.load(a_path, allow_pickle=False)
        segment_to_column = {str(name): i for i, name in enumerate(a_data["segment_names"].tolist())}
        segment_xy = a_data["xy"].astype(np.float64)  # [N, segments, 2 endpoints, 2]
        a_keypoints = np.full((segment_xy.shape[0], 30, 2), np.nan)
        for leg_number, leg in enumerate(self._KEYPOINT_LEGS):
            for joint_number, segment in enumerate(self._KEYPOINT_SEGMENTS):
                column = segment_to_column[f"{leg}_{segment}"]
                a_keypoints[:, leg_number * 5 + joint_number] = segment_xy[:, column, 0]
            a_keypoints[:, leg_number * 5 + 4] = segment_xy[:, segment_to_column[f"{leg}_tarsus1"], 1]
        self._a_keypoint_row = {str(path): row for row, path in enumerate(a_data["rel_paths"].tolist())}
        self._a_keypoints = a_keypoints

        split_B = os.path.basename(self.dir_B)
        b_path = opt.b_keypoint_labels_path or os.path.join(opt.dataroot, f"{split_B}_keypoint_labels.npz")
        if not os.path.isfile(b_path):
            raise FileNotFoundError(f"--keypoint_matched_crop: B keypoint labels not found at '{b_path}'")
        b_data = np.load(b_path, allow_pickle=False)
        coordinates = b_data["coordinates"].astype(np.float64)
        visible = b_data["visible"].astype(bool)
        coordinates[~visible] = np.nan
        self._b_keypoints = {
            os.path.splitext(os.path.basename(str(name)))[0]: coordinates[row, :30]
            for row, name in enumerate(b_data["frame_names"].tolist())
        }
        unlabelled = [p for p in self.B_paths if os.path.splitext(os.path.basename(p))[0] not in self._b_keypoints]
        if unlabelled:
            raise ValueError(
                f"--keypoint_matched_crop: {len(unlabelled)} B images have no labels in '{b_path}' "
                f"(e.g. '{unlabelled[0]}')"
            )
        if getattr(opt, "keypoint_match_body_scale", None):
            self._body_scale = float(opt.keypoint_match_body_scale)
        else:
            self._body_scale = estimate_body_scale(a_keypoints, np.stack(list(self._b_keypoints.values())))
        print(
            f"[keypoint_matched_crop] A keypoints for {len(self._a_keypoint_row)} frames from {a_path}; "
            f"B labels for {len(self._b_keypoints)} frames from {b_path}; "
            f"body scale B/A = {self._body_scale:.3f}"
        )

    def _a_keypoints_for(self, A_path):
        relative_path = os.path.relpath(A_path, self.opt.dataroot).replace(os.sep, "/")
        row = self._a_keypoint_row.get(relative_path)
        return None if row is None else self._a_keypoints[row]

    def _joint_center_for(self, A_path):
        """Random valid leg-joint (x, y) for this A image, or None if none valid."""
        rel = os.path.relpath(A_path, self.opt.dataroot).replace(os.sep, "/")
        row = self._joint_path_to_row.get(rel)
        if row is None:
            return None
        legs = list(self.joint_legs)
        random.shuffle(legs)
        for leg in legs:
            pt = self._joint_xy[row, self.joint_cols[leg], 0]  # proximal endpoint (x, y)
            if np.isfinite(pt).all():
                return (float(pt[0]), float(pt[1]))
        return None

    def _a_mask_path(self, image_path):
        """Path to the domain-A mask paired with an A image (same stem, .png)."""
        return os.path.join(
            self.dir_A_mask,
            os.path.splitext(os.path.basename(image_path))[0] + ".png",
        )

    def _b_mask_path(self, image_path):
        """Path to the domain-B mask paired with a B image (same stem, .png)."""
        return os.path.join(
            self.dir_B_mask,
            os.path.splitext(os.path.basename(image_path))[0] + ".png",
        )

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
            # Per-body-part models crop on the part centroid every time: no
            # whole-frame curriculum (the task is one part, consistent framing).
            if getattr(self.opt, 'bodypart_crop', False) or self.keypoint_matched_crop:
                return self._getitem_foreground_crop(A_path, B_path, A_img, B_img)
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
            A_mask_pil = Image.open(self._a_mask_path(A_path)).convert("L")
            random.setstate(py_state)
            torch.set_rng_state(torch_state)
            # Same spatial transforms, but NEAREST interpolation (preserve binary
            # boundary) and no Normalize (mask should stay in [0, 1]).
            mask_transform = get_transform(modified_opt, method=Image.NEAREST, convert=False)
            A_mask_pil = mask_transform(A_mask_pil)
            A_mask = TF.to_tensor(A_mask_pil)
            A_mask = (A_mask > 0.5).float()
            result["A_mask"] = A_mask

        # Keep every sample's dict keys constant for the default collate: if this
        # run emits B masks at all, the whole-frame branch (no crop placement)
        # emits a neutral all-foreground B mask. All-ones weight is a no-op, so
        # this sample falls back to the standard global GAN loss.
        if self.emit_B_mask:
            result["B_mask"] = torch.ones((1, B.shape[-2], B.shape[-1]))

        return result

    def _getitem_foreground_crop(self, A_path, B_path, A_img, B_img):
        """Foreground-biased crop variant of __getitem__ (--foreground_crop).

        Default mode: the A crop position is sampled from the A silhouette mask
        (periphery up-weighted so leg tips are not under-represented) and B,
        whose subject is already frame-centered, gets a centered crop so the two
        crop distributions stay comparable. With --bodypart_crop instead: the A
        crop is centered on the part mask's centroid (plus optional jitter) and
        the same window is mirrored onto B (or, with --real_leg_snap, snapped to
        the nearest real leg pixel). Either way the A mask is cropped
        identically to A, and this reuses the 'crop' preprocess with an explicit
        crop_pos so power-of-2 / tensor / normalize stay exactly as in the
        standard path.
        """
        crop_size = self.opt.crop_size
        half = crop_size // 2
        A_mask_pil = Image.open(self._a_mask_path(A_path)).convert("L")

        if self.keypoint_matched_crop:
            # A crop anywhere on the synthetic fly; B crop on the same anatomy of
            # the labelled real frame (see compute_keypoint_matched_crop_pos).
            crop_pos_A = compute_foreground_crop_pos(
                A_mask_pil, crop_size, getattr(self.opt, 'foreground_periphery_power', 1.0)
            )
            a_crop_center = (crop_pos_A[0] + half, crop_pos_A[1] + half)
            a_keypoints = self._a_keypoints_for(A_path)
            b_keypoints = self._b_keypoints.get(os.path.splitext(os.path.basename(B_path))[0])
            if a_keypoints is not None and b_keypoints is not None:
                crop_pos_B, _ = compute_keypoint_matched_crop_pos(
                    a_crop_center, a_keypoints, b_keypoints, B_img.size, crop_size,
                    getattr(self.opt, 'keypoint_match_leg_distance', 30.0), self._body_scale,
                )
            else:
                if not self._warned_keypoint_match_fallback:
                    print(
                        f"[keypoint_matched_crop] WARNING: no A keypoints for some frames "
                        f"(e.g. '{A_path}'); using the mirrored window for those."
                    )
                    self._warned_keypoint_match_fallback = True
                crop_pos_B = compute_mirrored_crop_pos(a_crop_center, A_img.size, B_img.size, crop_size)
            B_mask_pil = None
        elif getattr(self.opt, 'bodypart_crop', False):
            # Per-body-part mode: center the crop on the part mask's centroid
            # (plus a small optional jitter) so every crop frames the same part,
            # and mirror that exact window onto B so it lands on the same part of
            # the (centered) real fly. Only --real_leg_snap consults the B mask.
            jitter = getattr(self.opt, 'bodypart_crop_jitter', 0)
            joint_center = self._joint_center_for(A_path) if self.joint_crop else None
            if self.joint_crop and joint_center is None and not self._warned_missing_joint:
                print(
                    f"[joint_crop] WARNING: no valid leg joint for some frames "
                    f"(e.g. '{A_path}'); falling back to the part-mask centroid. "
                    f"Check keypoint coverage/finiteness in the annotation NPZ."
                )
                self._warned_missing_joint = True
            if joint_center is not None:
                crop_pos_A = compute_joint_crop_pos(
                    joint_center, A_img.size, crop_size, jitter
                )
            else:
                crop_pos_A = compute_centroid_crop_pos(A_mask_pil, crop_size, jitter)
            a_crop_center = (crop_pos_A[0] + half, crop_pos_A[1] + half)
            crop_pos_B = None
            if self.real_leg_snap:
                # Snap the mirrored center onto the nearest REAL leg pixel so the
                # real crop is centered on a leg, not background or body.
                b_mask_path = self._b_mask_path(B_path)
                b_leg_position_path = os.path.join(
                    self.dir_B_leg_position,
                    os.path.splitext(os.path.basename(B_path))[0] + ".png",
                )
                if self.has_leg_position_B and os.path.isfile(b_leg_position_path):
                    crop_pos_B = compute_nearest_leg_crop_pos_from_position_map(
                        Image.open(b_leg_position_path), a_crop_center, A_img.size, crop_size,
                        getattr(self.opt, 'real_leg_band_start', 0.0),
                        getattr(self.opt, 'real_leg_band_end', 1.0),
                    )
                elif os.path.isfile(b_mask_path):
                    b_silhouette_pil = Image.open(b_mask_path).convert("L")
                    crop_pos_B = compute_nearest_leg_crop_pos(
                        b_silhouette_pil, a_crop_center, A_img.size, crop_size,
                        getattr(self.opt, 'real_leg_body_opening_radius', 20),
                        getattr(self.opt, 'real_leg_minimum_piece_area', 300),
                        getattr(self.opt, 'real_leg_band_start', 0.0),
                        getattr(self.opt, 'real_leg_band_end', 1.0),
                    )
                if crop_pos_B is None and not self._warned_real_leg_snap_fallback:
                    print(
                        f"[real_leg_snap] WARNING: no B mask or no leg pixels for some "
                        f"frames (e.g. '{B_path}'); using the mirrored window for those."
                    )
                    self._warned_real_leg_snap_fallback = True
            if crop_pos_B is None:
                crop_pos_B = compute_mirrored_crop_pos(
                    a_crop_center, A_img.size, B_img.size, crop_size
                )
            B_mask_pil = None
        else:
            crop_pos_A = compute_foreground_crop_pos(
                A_mask_pil, crop_size, getattr(self.opt, 'foreground_periphery_power', 1.0)
            )
            # Domain-B crop position. Load the B mask only when it is needed
            # (--paired_crop or discriminator foreground weighting). With
            # --paired_crop, place the B crop on the B foreground nearest the A
            # crop center so both crops land on comparable body regions; otherwise
            # center.
            paired_crop = getattr(self.opt, 'paired_crop', False)
            # This run emits a B mask for every sample (self.emit_B_mask) or for
            # none, so batch keys stay constant. Load the per-frame B mask when the
            # file exists; a real B mask also lets --paired_crop place the B crop on
            # the matching body region. A missing B file falls back to a centered
            # crop and a neutral mask (emitted below).
            B_mask_pil = None
            if self.emit_B_mask:
                b_mask_path = self._b_mask_path(B_path)
                if os.path.isfile(b_mask_path):
                    B_mask_pil = Image.open(b_mask_path).convert("L")
                elif not self._warned_missing_b_mask:
                    print(
                        f"[UnalignedDataset] WARNING: missing domain-B mask "
                        f"'{b_mask_path}'. Using an all-foreground B mask (standard "
                        f"GAN loss for such frames). Check trainB_mask/testB_mask "
                        f"coverage against the B image split."
                    )
                    self._warned_missing_b_mask = True

            if paired_crop and B_mask_pil is not None:
                target_center = (
                    crop_pos_A[0] + half,
                    crop_pos_A[1] + half,
                )
                crop_pos_B = compute_paired_crop_pos(B_mask_pil, target_center, crop_size)
            else:
                crop_pos_B = compute_center_crop_pos(
                    B_img.size, crop_size, getattr(self.opt, 'center_patch_offset', 0)
                )

        # Rotation augmentation (--crop_rotation_deg): rotate each image about its
        # crop center by an independent random angle BEFORE the window is cut, so
        # the fixed crop_pos window stays centered on the same point and corners
        # pull in real surrounding pixels. Masks rotate with their image (nearest).
        rot_deg = getattr(self.opt, 'crop_rotation_deg', 0.0)
        if rot_deg > 0.0:
            angle_A = random.uniform(-rot_deg, rot_deg)
            # Matched crops keep the same orientation: one angle for both.
            angle_B = angle_A if self.keypoint_matched_crop else random.uniform(-rot_deg, rot_deg)
            # Rotate only the window around each crop (not the whole frame); the
            # crop position is re-expressed inside that window.
            A_mask_pil, _ = rotate_crop_window(A_mask_pil, angle_A, crop_pos_A, crop_size, method=Image.NEAREST, fill=0)
            A_img, crop_pos_A = rotate_crop_window(A_img, angle_A, crop_pos_A, crop_size, method=Image.BICUBIC, fill=(0, 0, 0))
            if B_mask_pil is not None:
                B_mask_pil, _ = rotate_crop_window(B_mask_pil, angle_B, crop_pos_B, crop_size, method=Image.NEAREST, fill=0)
            B_img, crop_pos_B = rotate_crop_window(B_img, angle_B, crop_pos_B, crop_size, method=Image.BICUBIC, fill=(0, 0, 0))

        flip_A = (not self.opt.no_flip) and (random.random() < 0.5)
        flip_B = (not self.opt.no_flip) and (random.random() < 0.5)
        if self.keypoint_matched_crop:
            flip_B = flip_A  # a flip swaps left and right legs: flip both or neither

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

        if self.emit_B_mask:
            if B_mask_pil is not None:
                b_mask_transform = get_transform(
                    crop_opt,
                    params={'crop_pos': crop_pos_B, 'flip': flip_B},
                    method=Image.NEAREST,
                    convert=False,
                )
                B_mask = TF.to_tensor(b_mask_transform(B_mask_pil))
                result["B_mask"] = (B_mask > 0.5).float()
            else:
                # Missing B file: neutral all-foreground mask sized to the B crop.
                result["B_mask"] = torch.ones((1, B.shape[-2], B.shape[-1]))
        return result

    def __len__(self):
        """Return the total number of images in the dataset.

        As we have two datasets with potentially different number of images,
        we take a maximum of
        """
        return max(self.A_size, self.B_size)
