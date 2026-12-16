import argparse
import os
from cut.util import util
import torch
import cut.models
import cut.data


class BaseOptions():
    """This class defines options used during both training and test time.

    It also implements several helper functions such as parsing, printing, and saving the options.
    It also gathers additional options defined in <modify_commandline_options> functions in both dataset class and model class.
    """

    def __init__(self, cmd_line=None):
        """Reset the class; indicates the class hasn't been initailized"""
        self.initialized = False
        self.cmd_line = None
        if cmd_line is not None:
            self.cmd_line = cmd_line.split()

    def initialize(self, parser):
        """Define the common options that are used in both training and test."""
        # basic parameters
        parser.add_argument('--dataroot', default='placeholder', help='path to images (should have subfolders trainA, trainB, valA, valB, etc)')
        parser.add_argument('--name', type=str, default='experiment_name', help='name of the experiment. It decides where to store samples and models')
        parser.add_argument('--easy_label', type=str, default='experiment_name', help='Interpretable name')
        parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU')
        parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints', help='models are saved here')
        # model parameters
        parser.add_argument('--model', type=str, default='cut', help='chooses which model to use.')
        parser.add_argument('--input_nc', type=int, default=3, help='# of input image channels: 3 for RGB and 1 for grayscale')
        parser.add_argument('--output_nc', type=int, default=3, help='# of output image channels: 3 for RGB and 1 for grayscale')
        parser.add_argument('--ngf', type=int, default=64, help='# of gen filters in the last conv layer')
        parser.add_argument('--ndf', type=int, default=64, help='# of discrim filters in the first conv layer')
        parser.add_argument('--netD', type=str, default='basic', choices=['basic', 'n_layers', 'pixel', 'patch', 'tilestylegan2', 'stylegan2'], help='specify discriminator architecture. The basic model is a 70x70 PatchGAN. n_layers allows you to specify the layers in the discriminator')
        parser.add_argument('--netG', type=str, default='resnet_9blocks', choices=['resnet_9blocks', 'resnet_6blocks', 'unet_256', 'unet_128', 'stylegan2', 'smallstylegan2', 'resnet_cat'], help='specify generator architecture')
        parser.add_argument('--n_layers_D', type=int, default=3, help='only used if netD==n_layers')
        parser.add_argument('--normG', type=str, default='instance', choices=['instance', 'batch', 'none'], help='instance normalization or batch normalization for G')
        parser.add_argument('--normD', type=str, default='instance', choices=['instance', 'batch', 'none'], help='instance normalization or batch normalization for D')
        parser.add_argument('--init_type', type=str, default='xavier', choices=['normal', 'xavier', 'kaiming', 'orthogonal'], help='network initialization')
        parser.add_argument('--init_gain', type=float, default=0.02, help='scaling factor for normal, xavier and orthogonal.')
        parser.add_argument('--no_dropout', type=util.str2bool, nargs='?', const=True, default=True,
                            help='no dropout for the generator')
        parser.add_argument('--no_antialias', action='store_true', help='if specified, use stride=2 convs instead of antialiased-downsampling (sad)')
        parser.add_argument('--no_antialias_up', action='store_true', help='if specified, use [upconv(learned filter)] instead of [upconv(hard-coded [1,3,3,1] filter), conv]')
        # dataset parameters
        parser.add_argument('--dataset_mode', type=str, default='unaligned', help='chooses how datasets are loaded. [unaligned | aligned | single | colorization]')
        parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
        parser.add_argument('--serial_batches', action='store_true', help='if true, takes images in order to make batches, otherwise takes them randomly')
        parser.add_argument('--num_threads', default=4, type=int, help='# threads for loading data')
        parser.add_argument('--batch_size', type=int, default=1, help='input batch size')
        parser.add_argument('--load_size', type=int, default=286, help='scale images to this size')
        parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
        parser.add_argument('--center_patch_offset', type=int, default=0, help='max random offset in pixels around the image center when using center_patch preprocess. With --center_patch_distribution gaussian this value is the standard deviation instead.')
        parser.add_argument('--center_patch_distribution', type=str, default='uniform', choices=['uniform', 'gaussian'], help='distribution of the random center offset for center_patch / random_center_patch. uniform: Uniform[-offset, offset]. gaussian: Normal(0, sigma=offset), clipped to image bounds.')
        parser.add_argument('--curriculum_full_image_start_prob', type=float, default=0.5, help='random_center_patch curriculum: probability of the whole-frame (resize) branch at the start of training. The model first sees mostly whole flies (easy) and decays toward mostly zoomed crops (hard).')
        parser.add_argument('--curriculum_full_image_end_prob', type=float, default=0.15, help='random_center_patch curriculum: floor probability of the whole-frame branch, reached at --curriculum_full_image_decay_epochs and held afterwards. Kept nonzero as a global-consistency regularizer. Set equal to --curriculum_full_image_start_prob to disable the curriculum (flat behaviour).')
        parser.add_argument('--curriculum_full_image_decay_epochs', type=int, default=0, help='random_center_patch curriculum: the epoch at which the whole-frame probability reaches the end floor (held afterwards). 0 (default) uses --n_epochs. Set it a few epochs before the LR anneal begins (--n_epochs) so the input distribution is fixed before and throughout the anneal.')
        parser.add_argument('--curriculum_full_image_warmup_epochs', type=int, default=0, help='random_center_patch curriculum: number of initial epochs held at --curriculum_full_image_start_prob before the decay begins (a pure whole-frame warmup). Default 0 (decay from epoch 1).')
        parser.add_argument('--curriculum_decay_type', type=str, default='cosine', choices=['cosine', 'linear'], help='shape of the random_center_patch whole-frame probability decay: cosine (smooth ease-out) or linear.')
        parser.add_argument('--lambda_edge', type=float, default=0.0, help='weight for the mask-aware background edge loss: penalizes Sobel gradient in the generator output where the domain-A silhouette mask is 0 (background). Requires per-frame masks for domain A under <dataroot>/<phase>A_mask/. Assumes A is the structurally-known (e.g. simulation) domain; incompatible with --direction BtoA.')
        parser.add_argument('--foreground_crop', action='store_true', help='sample the training crop position from the domain-A silhouette mask (foreground-biased) instead of uniformly. Requires per-frame masks for domain A under <dataroot>/<phase>A_mask/. Domain B is cropped with a centered patch (its subject is already frame-centered) so the two crop distributions stay comparable.')
        parser.add_argument('--foreground_periphery_power', type=float, default=1.0, help='periphery up-weighting exponent for --foreground_crop. 0 = flat foreground bias; larger values concentrate crops on peripheral thin structures (e.g. leg tips) relative to the bulky central body.')
        parser.add_argument('--foreground_crop_start_epoch', type=int, default=0, help='epoch at which --foreground_crop becomes active. Before this epoch the standard --preprocess transform is used, so a full-image curriculum (e.g. preprocess that resizes the whole frame) can run first and the foreground-biased crop takes over afterwards. 0 = active from the start.')
        parser.add_argument('--a_mask_dirname', type=str, default=None, help="basename of the domain-A mask directory under <dataroot>, e.g. 'trainA_legs_mask'. Defaults to '<phase>A_mask'. Point this at a per-body-part mask directory to center --foreground_crop on one body part (used by the per-body-part experiment).")
        parser.add_argument('--paired_crop', action='store_true', help='(with --foreground_crop) choose domain-B crop region to match domain-A: pick a target region from the A mask, then crop B at the nearest B-foreground location, so A and B crops land on comparable body regions. Requires a domain-B mask directory (<phase>B_mask/).')
        parser.add_argument('--bodypart_crop', action='store_true', help='(with --foreground_crop) per-body-part mode: center the crop on the CENTROID of the domain-A part mask (not a random foreground sample) and mirror that exact window onto domain B, so every crop frames the same part on both domains. Always crops -- no whole-frame curriculum. Intended with --a_mask_dirname pointing at a per-part mask.')
        parser.add_argument('--bodypart_crop_jitter', type=int, default=0, help='(with --bodypart_crop) max uniform jitter in pixels (per axis) applied to the centroid crop center, for a little translation variety without drifting off the part. 0 = exact centroid.')
        parser.add_argument('--crop_rotation_deg', type=float, default=0.0, help='(with --bodypart_crop) max absolute in-plane rotation in degrees applied as augmentation to each crop. Per sample a uniform angle in [-crop_rotation_deg, +crop_rotation_deg] is applied about the crop center BEFORE the window is cut, so corners pull in real surrounding pixels rather than black. Domain A and B get independent angles; the A mask rotates with A (nearest). 0 = no rotation.')
        parser.add_argument('--joint_crop', action='store_true', help='(with --bodypart_crop) center the crop on a LEG JOINT keypoint instead of the mask centroid. Reads per-frame leg-segment endpoints from a keypoint annotation NPZ (same [N, K, 2, 2] layout as extract_dataset_bodypart.py). Each sample picks one leg at random (from --joint_legs) and centers on the joint named by --joint_name; jitter and --crop_rotation_deg still apply. The A mask (--a_mask_dirname, e.g. trainA_legs_mask) is still loaded for the silhouette/edge loss.')
        parser.add_argument('--real_leg_snap', action='store_true', help='(with --bodypart_crop) place the domain-B crop on the REAL leg pixel nearest the mirrored A crop center, instead of the plain mirrored window. A legs-only mask is derived from the domain-B whole-fly silhouette (<phase>B_mask/) by removing the body with a morphological opening (--real_leg_body_opening_radius). Meant for the leg-joint models, whose mirrored window usually lands on real background or body. Frames with no B mask file or no leg pixels fall back to the mirrored window.')
        parser.add_argument('--real_leg_body_opening_radius', type=int, default=20, help='(with --real_leg_snap) radius in domain-B pixels of the disk used to open the B silhouette into a body blob; anything thinner than this disk counts as leg. Must exceed the real leg width and stay well below the body half-width (20 suits 900x900 real frames).')
        parser.add_argument('--real_leg_band_start', type=float, default=0.0, help='(with --real_leg_snap) start of the stretch of each real leg the crop may snap to, as a relative position along the visible leg from the body (0) to the tip (1). With --real_leg_band_end this lets each leg-joint model snap to where its joint usually sits (femur-tibia is more proximal than tibia-tarsus). Default 0 with end 1 = whole leg.')
        parser.add_argument('--real_leg_band_end', type=float, default=1.0, help='(with --real_leg_snap) end of the snapping stretch along each real leg, body (0) to tip (1). See --real_leg_band_start.')
        parser.add_argument('--real_leg_minimum_piece_area', type=int, default=300, help='(with --real_leg_snap) leg-mask pieces smaller than this many domain-B pixels are dropped, so the crop never snaps onto the thin slivers the opening leaves along the body outline. 300 keeps about one piece per visible leg on 900x900 real frames.')
        parser.add_argument('--joint_name', type=str, default=None, choices=['femur_tibia', 'tibia_tarsus'], help='(with --joint_crop) which leg joint to center on. femur_tibia = the proximal endpoint of <leg>_tibia (= distal end of trochanterfemur). tibia_tarsus = the proximal endpoint of <leg>_tarsus1 (= distal end of tibia).')
        parser.add_argument('--joint_legs', type=str, default='lf,lm,lh,rf,rm,rh', help='(with --joint_crop) comma-separated leg prefixes to sample from, one picked uniformly at random per sample. Legs whose joint keypoint is missing/non-finite on a given frame are skipped; if none are valid the sample falls back to the part-mask centroid.')
        parser.add_argument('--keypoint_matched_crop', action='store_true', help='(with --foreground_crop) sample the A crop on the A silhouette (--foreground_periphery_power) and place the B crop on the SAME anatomy of a labelled B frame: same leg, same segment, same position along it for leg crops; the thorax-coxa similarity transform for body crops. Needs A keypoints (<joint_annotation_root>/<phase>A_<joint_annotation_suffix>.npz) and B labels (--b_keypoint_labels_path). Always crops (no whole-frame curriculum); A and B share the same flip and rotation so the match survives augmentation.')
        parser.add_argument('--b_keypoint_labels_path', type=str, default=None, help='(with --keypoint_matched_crop) keypoint-labeller NPZ for the B frames (keys frame_names / coordinates / visible, 6 legs x 5 joints first). Defaults to <dataroot>/<phase>B_keypoint_labels.npz.')
        parser.add_argument('--keypoint_match_body_scale', type=float, default=None, help='(with --keypoint_matched_crop) B/A body size. Default: estimated from the front-to-hind thorax-coxa distances of all A and B frames. Set it to compare runs with different B frame sets at the same scale (a single labelled frame gives a noisier estimate).')
        parser.add_argument('--keypoint_match_leg_distance', type=float, default=30.0, help='(with --keypoint_matched_crop) a crop center within this many pixels of a leg segment is matched along that segment; farther away it is treated as a body crop.')
        parser.add_argument('--joint_annotation_root', type=str, default=None, help='(with --joint_crop) directory holding the keypoint annotation NPZ files. Defaults to <dataroot>/annotations.')
        parser.add_argument('--joint_annotation_suffix', type=str, default='bodyparts', help='(with --joint_crop) NPZ filename suffix: <phase>A_<suffix>.npz under --joint_annotation_root (e.g. trainA_bodyparts.npz).')
        parser.add_argument('--discriminator_foreground_weight', type=float, default=1.0, help='background patch weight for the PatchGAN discriminator loss, in (0, 1]. 1.0 = off (uniform). <1 downweights background patches so the adversarial signal focuses on the fly: fake_B patches are weighted by the A mask, real_B patches by the B mask. Requires foreground masks for both domains.')
        parser.add_argument('--nce_foreground_weight', type=float, default=1.0, help='background weight for PatchNCE patch sampling on the main (real_A -> fake_B) term, in (0, 1]. 1.0 = off (uniform). <1 biases the sampled content-preservation patches toward the fly (helps fine-texture matching on thin parts like legs). Requires a domain-A mask.')
        parser.add_argument('--max_dataset_size', type=int, default=float("inf"), help='Maximum number of samples allowed per dataset. If the dataset directory contains more than max_dataset_size, only a subset is loaded.')
        parser.add_argument('--preprocess', type=str, default='resize_and_crop', help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | patch | center_patch | center_patch_batch | none]')
        parser.add_argument('--no_flip', action='store_true', help='if specified, do not flip the images for data augmentation')
        parser.add_argument('--display_winsize', type=int, default=256, help='display window size for both tensorboard and HTML')
        parser.add_argument('--random_scale_max', type=float, default=3.0,
                            help='(used for single image translation) Randomly scale the image by the specified factor as data augmentation.')
        # additional parameters
        parser.add_argument('--epoch', type=str, default='latest', help='which epoch to load? set to latest to use latest cached model')
        parser.add_argument('--verbose', action='store_true', help='if specified, print more debugging information')
        parser.add_argument('--suffix', default='', type=str, help='customized suffix: opt.name = opt.name + suffix: e.g., {model}_{netG}_size{load_size}')

        # parameters related to StyleGAN2-based networks
        parser.add_argument('--stylegan2_G_num_downsampling',
                            default=1, type=int,
                            help='Number of downsampling layers used by StyleGAN2Generator')

        self.initialized = True
        return parser

    def gather_options(self):
        """Initialize our parser with basic options(only once).
        Add additional model-specific and dataset-specific options.
        These options are defined in the <modify_commandline_options> function
        in model and dataset classes.
        """
        if not self.initialized:  # check if it has been initialized
            parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
            parser = self.initialize(parser)

        # get the basic options
        if self.cmd_line is None:
            opt, _ = parser.parse_known_args()
        else:
            opt, _ = parser.parse_known_args(self.cmd_line)

        # modify model-related parser options
        model_name = opt.model
        model_option_setter = cut.models.get_option_setter(model_name)
        parser = model_option_setter(parser, self.isTrain)
        if self.cmd_line is None:
            opt, _ = parser.parse_known_args()  # parse again with new defaults
        else:
            opt, _ = parser.parse_known_args(self.cmd_line)  # parse again with new defaults

        # modify dataset-related parser options
        dataset_name = opt.dataset_mode
        dataset_option_setter = cut.data.get_option_setter(dataset_name)
        parser = dataset_option_setter(parser, self.isTrain)

        # save and return the parser
        self.parser = parser
        if self.cmd_line is None:
            return parser.parse_args()
        else:
            return parser.parse_args(self.cmd_line)

    def print_options(self, opt):
        """Print and save options

        It will print both current options and default values(if different).
        It will save options into a text file / [checkpoints_dir] / opt.txt
        """
        message = ''
        message += '----------------- Options ---------------\n'
        for k, v in sorted(vars(opt).items()):
            comment = ''
            default = self.parser.get_default(k)
            if v != default:
                comment = '\t[default: %s]' % str(default)
            message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        message += '----------------- End -------------------'
        print(message)

        # save to the disk
        expr_dir = os.path.join(opt.checkpoints_dir, opt.name)
        util.mkdirs(expr_dir)
        file_name = os.path.join(expr_dir, '{}_opt.txt'.format(opt.phase))
        try:
            with open(file_name, 'wt') as opt_file:
                opt_file.write(message)
                opt_file.write('\n')
        except PermissionError as error:
            print("permission error {}".format(error))
            pass

    def parse(self):
        """Parse our options, create checkpoints directory suffix, and set up gpu device."""
        opt = self.gather_options()
        opt.isTrain = self.isTrain   # train or test

        # process opt.suffix
        if opt.suffix:
            suffix = ('_' + opt.suffix.format(**vars(opt))) if opt.suffix != '' else ''
            opt.name = opt.name + suffix

        self.print_options(opt)

        # set gpu ids
        str_ids = opt.gpu_ids.split(',')
        opt.gpu_ids = []
        for str_id in str_ids:
            id = int(str_id)
            if id >= 0:
                opt.gpu_ids.append(id)
        if len(opt.gpu_ids) > 0:
            torch.cuda.set_device(opt.gpu_ids[0])

        self.opt = opt
        return self.opt
