import numpy as np
import torch
import torch.nn.functional as F
from cut.models.base_model import BaseModel
from cut.models import networks
from cut.models.patchnce import PatchNCELoss
from cut.util import util


def _sobel_magnitude(image):
    """Sobel gradient magnitude on a (B, C, H, W) tensor, returned as (B, 1, H, W).

    Operates on the channel mean (treating any input as grayscale for edge
    detection) so the cost is independent of input channel count.
    """
    gray = image.mean(dim=1, keepdim=True)
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=image.dtype, device=image.device,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=image.dtype, device=image.device,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


class CUTModel(BaseModel):
    """ This class implements CUT and FastCUT model, described in the paper
    Contrastive Learning for Unpaired Image-to-Image Translation
    Taesung Park, Alexei A. Efros, Richard Zhang, Jun-Yan Zhu
    ECCV, 2020

    The code borrows heavily from the PyTorch implementation of CycleGAN
    https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix
    """
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """  Configures options specific for CUT model
        """
        parser.add_argument('--CUT_mode', type=str, default="CUT", choices=['CUT', 'cut', 'FastCUT', 'fastcut'])

        parser.add_argument('--lambda_GAN', type=float, default=1.0, help='weight for GAN loss：GAN(G(X))')
        parser.add_argument('--lambda_NCE', type=float, default=1.0, help='weight for NCE loss: NCE(G(X), X)')
        parser.add_argument('--nce_idt', type=util.str2bool, nargs='?', const=True, default=False, help='use NCE loss for identity mapping: NCE(G(Y), Y))')
        parser.add_argument('--nce_layers', type=str, default='0,4,8,12,16', help='compute NCE loss on which layers')
        parser.add_argument('--nce_includes_all_negatives_from_minibatch',
                            type=util.str2bool, nargs='?', const=True, default=False,
                            help='(used for single image translation) If True, include the negatives from the other samples of the minibatch when computing the contrastive loss. Please see models/patchnce.py for more details.')
        parser.add_argument('--netF', type=str, default='mlp_sample', choices=['sample', 'reshape', 'mlp_sample'], help='how to downsample the feature map')
        parser.add_argument('--netF_nc', type=int, default=256)
        parser.add_argument('--nce_T', type=float, default=0.07, help='temperature for NCE loss')
        parser.add_argument('--num_patches', type=int, default=256, help='number of patches per layer')
        parser.add_argument('--flip_equivariance',
                            type=util.str2bool, nargs='?', const=True, default=False,
                            help="Enforce flip-equivariance as additional regularization. It's used by FastCUT, but not CUT")

        parser.set_defaults(pool_size=0)  # no image pooling

        opt, _ = parser.parse_known_args()

        # Set default parameters for CUT and FastCUT
        if opt.CUT_mode.lower() == "cut":
            parser.set_defaults(nce_idt=True, lambda_NCE=1.0)
        elif opt.CUT_mode.lower() == "fastcut":
            parser.set_defaults(
                nce_idt=False, lambda_NCE=10.0, flip_equivariance=True,
                n_epochs=150, n_epochs_decay=50
            )
        else:
            raise ValueError(opt.CUT_mode)

        return parser

    def __init__(self, opt):
        BaseModel.__init__(self, opt)

        # specify the training losses you want to print out.
        # The training/test scripts will call <BaseModel.get_current_losses>
        self.loss_names = ['G_GAN', 'D_real', 'D_fake', 'G', 'NCE']
        self.visual_names = ['real_A', 'fake_B', 'real_B']
        self.nce_layers = [int(i) for i in self.opt.nce_layers.split(',')]

        # Domain A may carry geometric-prior channels appended after the image
        # slot (input_nc > output_nc). When it does, every netG input must be
        # channel-matched to input_nc, and real_A is shown by its image slot
        # only (see get_current_visuals). When input_nc == output_nc this flag
        # is False and the model behaves exactly like stock CUT.
        self.has_prior_channels = self.opt.input_nc != self.opt.output_nc

        if opt.nce_idt and self.isTrain:
            self.loss_names += ['NCE_Y']
            self.visual_names += ['idt_B']

        if getattr(opt, 'lambda_edge', 0.0) > 0.0:
            # The mask-aware edge loss assumes A is the structurally-known
            # domain. Using --direction BtoA would feed B-domain images into G
            # while still referencing the A-side mask -- ill-defined.
            assert opt.direction == 'AtoB', (
                "--lambda_edge > 0 requires --direction AtoB "
                "(domain A must be the source with masks)."
            )
            self.loss_names += ['edge']

        if self.isTrain:
            self.model_names = ['G', 'F', 'D']
        else:  # during test time, only load G
            self.model_names = ['G']

        # define networks (both generator and discriminator)
        self.netG = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.normG, not opt.no_dropout, opt.init_type, opt.init_gain, opt.no_antialias, opt.no_antialias_up, self.gpu_ids, opt)
        self.netF = networks.define_F(opt.input_nc, opt.netF, opt.normG, not opt.no_dropout, opt.init_type, opt.init_gain, opt.no_antialias, self.gpu_ids, opt)

        if self.isTrain:
            self.netD = networks.define_D(opt.output_nc, opt.ndf, opt.netD, opt.n_layers_D, opt.normD, opt.init_type, opt.init_gain, opt.no_antialias, self.gpu_ids, opt)

            # define loss functions
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionNCE = []

            for nce_layer in self.nce_layers:
                self.criterionNCE.append(PatchNCELoss(opt).to(self.device))

            self.criterionIdt = torch.nn.L1Loss().to(self.device)
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, opt.beta2))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.lr, betas=(opt.beta1, opt.beta2))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

    def data_dependent_initialize(self, data):
        """
        The feature network netF is defined in terms of the shape of the intermediate, extracted
        features of the encoder portion of netG. Because of this, the weights of netF are
        initialized at the first feedforward pass with some input images.
        Please also see PatchSampleF.create_mlp(), which is called at the first forward() call.
        """
        bs_per_gpu = data["A"].size(0) // max(len(self.opt.gpu_ids), 1)
        self.set_input(data)
        self.real_A = self.real_A[:bs_per_gpu]
        self.real_B = self.real_B[:bs_per_gpu]
        self.forward()                     # compute fake images: G(A)
        if self.opt.isTrain:
            self.compute_D_loss().backward()                  # calculate gradients for D
            self.compute_G_loss().backward()                   # calculate graidents for G
            if self.opt.lambda_NCE > 0.0:
                self.optimizer_F = torch.optim.Adam(self.netF.parameters(), lr=self.opt.lr, betas=(self.opt.beta1, self.opt.beta2))
                self.optimizers.append(self.optimizer_F)

    def optimize_parameters(self):
        # forward
        self.forward()

        # update D
        self.set_requires_grad(self.netD, True)
        self.optimizer_D.zero_grad()
        self.loss_D = self.compute_D_loss()
        self.loss_D.backward()
        self.optimizer_D.step()

        # update G
        self.set_requires_grad(self.netD, False)
        self.optimizer_G.zero_grad()
        if self.opt.netF == 'mlp_sample':
            self.optimizer_F.zero_grad()
        self.loss_G = self.compute_G_loss()
        self.loss_G.backward()
        self.optimizer_G.step()
        if self.opt.netF == 'mlp_sample':
            self.optimizer_F.step()

    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.
        Parameters:
            input (dict): include the data itself and its metadata information.
        The option 'direction' can be used to swap domain A and domain B.
        """
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.image_paths = input['A_paths' if AtoB else 'B_paths']
        # Foreground silhouette mask for real_A (1 = fly, 0 = background).
        # Only present when --lambda_edge > 0 and a <dataroot>/<phase>A_mask/
        # directory exists; otherwise the edge loss is disabled.
        if 'A_mask' in input:
            self.real_A_mask = input['A_mask'].to(self.device)
        else:
            self.real_A_mask = None
        # Foreground mask for real_B (1 = fly). Present when --paired_crop or
        # --discriminator_foreground_weight is used and a <phase>B_mask/ exists.
        if 'B_mask' in input:
            self.real_B_mask = input['B_mask'].to(self.device)
        else:
            self.real_B_mask = None

    def get_current_visuals(self):
        """Return visuals for display; show real_A by its image slot only.

        In multiprior mode real_A carries geometric-prior channels after the
        image slot, which tensor2im/montages cannot render. Slice it to the
        first output_nc channels so the simulated reference image still shows
        (under the usual "real_A" key, which the visualizer montage expects).
        """
        visuals = super().get_current_visuals()
        if self.has_prior_channels and "real_A" in visuals:
            visuals["real_A"] = visuals["real_A"][:, : self.opt.output_nc]
        return visuals

    def _pad_priors_with_zeros(self, image):
        """Append zero prior channels so a 3-channel image reaches input_nc.

        Used for domain B (no synthetic geometry) and for the identity branch,
        whose generated images carry no priors. No-op callers guard on
        self.has_prior_channels, so this is only reached when padding is needed.
        """
        n_prior = self.opt.input_nc - self.opt.output_nc
        zeros = image.new_zeros(image.size(0), n_prior, image.size(2), image.size(3))
        return torch.cat([image, zeros], dim=1)

    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        # Split domain A's prior channels from its image slot, and channel-match
        # domain B (zero priors) so both can pass through the shared generator.
        if self.has_prior_channels:
            self.real_A_priors = self.real_A[:, self.opt.output_nc:]
            real_B_in = self._pad_priors_with_zeros(self.real_B)
        else:
            self.real_A_priors = None
            real_B_in = self.real_B

        self.real = torch.cat((self.real_A, real_B_in), dim=0) if self.opt.nce_idt and self.opt.isTrain else self.real_A
        if self.opt.flip_equivariance:
            self.flipped_for_equivariance = self.opt.isTrain and (np.random.random() < 0.5)
            if self.flipped_for_equivariance:
                self.real = torch.flip(self.real, [3])

        self.fake = self.netG(self.real)
        self.fake_B = self.fake[:self.real_A.size(0)]
        if self.opt.nce_idt:
            self.idt_B = self.fake[self.real_A.size(0):]

    def _foreground_weighted_gan_loss(
        self, prediction, target_is_real, foreground_mask, background_weight
    ):
        """GAN loss weighting each PatchGAN patch score by foreground overlap.

        background_weight in (0, 1] is the weight for pure-background patches;
        1.0 reduces to the standard mean. Falls back to the unweighted criterion
        for gan modes other than lsgan/vanilla, or when no mask is available.
        """
        if foreground_mask is None or self.opt.gan_mode not in ('lsgan', 'vanilla'):
            return self.criterionGAN(prediction, target_is_real).mean()
        target = self.criterionGAN.get_target_tensor(prediction, target_is_real)
        if self.opt.gan_mode == 'lsgan':
            elementwise = (prediction - target) ** 2
        else:  # vanilla
            elementwise = F.binary_cross_entropy_with_logits(
                prediction, target, reduction='none'
            )
        # Foreground *fraction* of each patch's receptive region (area pooling),
        # then weight = background_weight on background, 1 on fly.
        foreground = F.interpolate(
            foreground_mask, size=prediction.shape[-2:], mode='area'
        )
        weight = background_weight + (1.0 - background_weight) * foreground
        return (elementwise * weight).sum() / (weight.sum() + 1e-8)

    def _nce_sample_weights(self, feats, foreground_mask, background_weight):
        """Per-layer flattened PatchNCE sampling weights (foreground-biased).

        netF shares patch ids across the batch, so the mask is averaged over the
        batch. weight = background_weight on background, 1 on fly; returned as a
        list of 1-D numpy arrays (one per feature layer, length H*W, normalized),
        matching netF's feat.permute(0,2,3,1).flatten(1,2) ordering.
        """
        weights = []
        for feat in feats:
            height, width = feat.shape[2], feat.shape[3]
            foreground = F.interpolate(
                foreground_mask, size=(height, width), mode='area'
            )
            foreground = foreground.mean(dim=0).reshape(-1)  # (H*W,)
            weight = background_weight + (1.0 - background_weight) * foreground
            weight = weight.detach().cpu().numpy().astype('float64')
            total = weight.sum()
            weights.append(weight / total if total > 0 else None)
        return weights

    def compute_D_loss(self):
        """Calculate GAN loss for the discriminator"""
        fake = self.fake_B.detach()
        # Fake; stop backprop to the generator by detaching fake_B
        pred_fake = self.netD(fake)
        self.pred_real = self.netD(self.real_B)

        discriminator_foreground_weight = getattr(
            self.opt, 'discriminator_foreground_weight', 1.0
        )
        if discriminator_foreground_weight < 1.0:
            # fake_B is the translation of real_A -> weight by the A mask; real_B
            # -> weight by the B mask.
            self.loss_D_fake = self._foreground_weighted_gan_loss(
                pred_fake, False, self.real_A_mask, discriminator_foreground_weight
            )
            self.loss_D_real = self._foreground_weighted_gan_loss(
                self.pred_real, True, self.real_B_mask, discriminator_foreground_weight
            )
        else:
            self.loss_D_fake = self.criterionGAN(pred_fake, False).mean()
            self.loss_D_real = self.criterionGAN(self.pred_real, True).mean()

        # combine loss and calculate gradients
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        return self.loss_D

    def compute_G_loss(self):
        """Calculate GAN and NCE loss for the generator"""
        fake = self.fake_B
        # First, G(A) should fake the discriminator
        if self.opt.lambda_GAN > 0.0:
            pred_fake = self.netD(fake)
            discriminator_foreground_weight = getattr(
                self.opt, 'discriminator_foreground_weight', 1.0
            )
            if discriminator_foreground_weight < 1.0:
                gan_loss = self._foreground_weighted_gan_loss(
                    pred_fake, True, self.real_A_mask, discriminator_foreground_weight
                )
            else:
                gan_loss = self.criterionGAN(pred_fake, True).mean()
            self.loss_G_GAN = gan_loss * self.opt.lambda_GAN
        else:
            self.loss_G_GAN = 0.0

        if self.opt.lambda_NCE > 0.0:
            # fake_B is the translation of real_A's frame, so it reuses real_A's
            # known priors; the NCE pair then differs only in the image channels.
            if self.real_A_priors is not None:
                priors_for_fake = self.real_A_priors
                if self.opt.flip_equivariance and self.flipped_for_equivariance:
                    priors_for_fake = torch.flip(priors_for_fake, [3])
                fake_B_in = torch.cat([self.fake_B, priors_for_fake], dim=1)
            else:
                fake_B_in = self.fake_B
            self.loss_NCE = self.calculate_NCE_loss(
                self.real_A, fake_B_in, foreground_mask=self.real_A_mask
            )
        else:
            self.loss_NCE, self.loss_NCE_bd = 0.0, 0.0

        if self.opt.nce_idt and self.opt.lambda_NCE > 0.0:
            # Identity branch: real_B and idt_B both carry zero priors, so their
            # prior channels cancel and NCE_Y contrasts only the image content.
            if self.has_prior_channels:
                real_B_in = self._pad_priors_with_zeros(self.real_B)
                idt_B_in = self._pad_priors_with_zeros(self.idt_B)
            else:
                real_B_in, idt_B_in = self.real_B, self.idt_B
            self.loss_NCE_Y = self.calculate_NCE_loss(real_B_in, idt_B_in)
            loss_NCE_both = (self.loss_NCE + self.loss_NCE_Y) * 0.5
        else:
            loss_NCE_both = self.loss_NCE

        self.loss_G = self.loss_G_GAN + loss_NCE_both

        # Mask-aware background edge loss: penalize generator-output gradients
        # in regions where the source mask says "background". Foreground (the
        # fly body, including legs) is unconstrained, so internal texture
        # transfer remains free. Asymmetric on purpose -- we discourage
        # hallucinated background structures without enforcing edges anywhere.
        if getattr(self.opt, 'lambda_edge', 0.0) > 0.0 and self.real_A_mask is not None:
            grad_fake_B = _sobel_magnitude(self.fake_B)
            background_weight = 1.0 - self.real_A_mask
            self.loss_edge = self.opt.lambda_edge * (grad_fake_B * background_weight).mean()
            self.loss_G = self.loss_G + self.loss_edge

        return self.loss_G

    def calculate_NCE_loss(self, src, tgt, foreground_mask=None):
        n_layers = len(self.nce_layers)
        feat_q = self.netG(tgt, self.nce_layers, encode_only=True)

        if self.opt.flip_equivariance and self.flipped_for_equivariance:
            feat_q = [torch.flip(fq, [3]) for fq in feat_q]

        feat_k = self.netG(src, self.nce_layers, encode_only=True)

        # Foreground-biased patch sampling (--nce_foreground_weight < 1): bias
        # the shared sample ids toward the fly. Computed from feat_k (the src
        # features), whose mask is foreground_mask.
        nce_foreground_weight = getattr(self.opt, 'nce_foreground_weight', 1.0)
        sample_weights = None
        if nce_foreground_weight < 1.0 and foreground_mask is not None:
            sample_weights = self._nce_sample_weights(
                feat_k, foreground_mask, nce_foreground_weight
            )

        feat_k_pool, sample_ids = self.netF(
            feat_k, self.opt.num_patches, None, sample_weights
        )
        feat_q_pool, _ = self.netF(feat_q, self.opt.num_patches, sample_ids)

        total_nce_loss = 0.0
        for f_q, f_k, crit, nce_layer in zip(feat_q_pool, feat_k_pool, self.criterionNCE, self.nce_layers):
            loss = crit(f_q, f_k) * self.opt.lambda_NCE
            total_nce_loss += loss.mean()

        return total_nce_loss / n_layers
