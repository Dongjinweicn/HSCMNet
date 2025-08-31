from cmath import e
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F

from util.misc import NestedTensor, interpolate, nested_tensor_from_tensor_list
from .UNet import Unet
from .Resnet import ResNet


def sample_normal_jit(mu, log_var):
    sigma = torch.exp(log_var / 2)
    eps = mu.mul(0).normal_()
    z = eps.mul_(sigma).add_(mu)
    return z, eps


class HSCMnet(nn.Module):
    def __init__(self, args, freeze_whst=False):
        super(HSCMnet, self).__init__()

        self.args = args
        if freeze_whst:
            for p in self.parameters():
                p.requires_grad_(False)

        self.tasks = args.tasks

        # reconstruct clean image(anatomy), pathology, and infer appearance
        self.res_clean = ResNet(num_in_ch=3, num_out_ch=2)
        self.res_patho = ResNet(num_in_ch=3, num_out_ch=2)  #
        self.res_appearance = ResNet(num_in_ch=3, num_out_ch=6, num_block=6, bn=True)  #
        # pred mu and log var unit for seg_masks: B x C x W x H
        self.unet = Unet(args, in_ch=2, out_ch=12)

        # postprecess
        self.softmax = nn.Softmax(dim=1)

        Ds = torch.zeros([1, 1, 3, 3], dtype=torch.float)
        Ds[:, :, 1, 1] = 1
        Ds[:, :, 1, 0] = Ds[:, :, 1, 2] = Ds[:, :, 0, 1] = Ds[:, :, 2, 1] = -1 / 4
        self.Ds = nn.Parameter(data=Ds, requires_grad=False)

        Do = torch.zeros([1, 1, 3, 3], dtype=torch.float)
        Do[:, :, 1, 1] = 1
        Do[:, :, 1, 0] = Do[:, :, 1, 2] = Do[:, :, 0, 1] = Do[:, :, 2, 1] = -1 / 4
        self.Do = nn.Parameter(data=Do, requires_grad=False)

        Dz = torch.zeros([4, 4, 3, 3], dtype=torch.float)
        Dz[:, :, 1, 1] = 1
        Dz[:, :, 1, 0] = Dz[:, :, 1, 2] = Dz[:, :, 0, 1] = Dz[:, :, 2, 1] = -1 / 4
        self.Dz = nn.Parameter(data=Dz, requires_grad=False)

        Dx = torch.zeros([3, 3, 3, 3], dtype=torch.float)
        Dx[:, :, 1, 1] = 1
        Dx[:, :, 1, 0] = Dx[:, :, 1, 2] = Dx[:, :, 0, 1] = Dx[:, :, 2, 1] = -1 / 4
        self.Dx = nn.Parameter(data=Dx, requires_grad=False)

    def generate_m(self, samples):
        # m : mean of appearance
        feature = self.res_appearance(samples)
        mu_m, log_var_m = torch.chunk(feature, 2, dim=1)
        log_var_m = torch.clamp(log_var_m, -20, 0)
        m, _ = sample_normal_jit(mu_m, log_var_m)
        return m, mu_m, log_var_m

    def generate_s(self, samples):
        # s : clean image for anatomy
        feature = self.res_clean(samples)
        mu_s, log_var_s = torch.chunk(feature, 2, dim=1)
        log_var_s = torch.clamp(log_var_s, -20, 0)
        s, _ = sample_normal_jit(mu_s, log_var_s)
        return s, mu_s, log_var_s

    def generate_o(self, samples):
        # o : clean image for pathology
        feature = self.res_patho(samples)  #
        mu_o, log_var_o = torch.chunk(feature, 2, dim=1)
        log_var_o = torch.clamp(log_var_o, -20, 0)
        o, _ = sample_normal_jit(mu_o, log_var_o)
        return o, mu_o, log_var_o

    def generate_zx(self, x):
        # z : Seg logit
        feature = self.unet(x)
        mu_z, log_var_z = torch.chunk(feature, 2, dim=1)
        log_var_z = torch.clamp(log_var_z, -20, 0)
        z, _ = sample_normal_jit(mu_z, log_var_z)
        return self.softmax(z), self.softmax(mu_z), log_var_z

    def forward(self, samples: torch.Tensor, task):
        s, mu_s, log_var_s = self.generate_s(samples)
        samples_s = samples - s
        o, mu_o, log_var_o = self.generate_o(samples_s)
        m, mu_m, log_var_m = self.generate_m(samples_s)
        so = torch.cat([s, o], dim=1)
        zx, mu_zx, log_var_zx = self.generate_zx(so)

        mu_z = torch.cat([mu_zx[:, 0:1, ...], mu_zx[:, 1:2, ...], torch.sum(
            torch.cat([mu_zx[:, 2:3, ...], mu_zx[:, 4:5, ...], mu_zx[:, 5:6, ...]], dim=1), dim=1,
            keepdim=True), mu_zx[:, 3:4, ...]], dim=1)
        mu_x = torch.cat([torch.sum(mu_zx[:, 0:4, ...], dim=1, keepdim=True), mu_zx[:, 4:5, ...], mu_zx[:, 5:6, ...]],
                         dim=1)

        log_var_z = torch.cat([log_var_zx[:, 0:1, ...], log_var_zx[:, 1:2, ...], torch.sum(
            torch.cat([log_var_zx[:, 2:3, ...], log_var_zx[:, 4:5, ...], log_var_zx[:, 5:6, ...]], dim=1), dim=1,
            keepdim=True), log_var_zx[:, 3:4, ...]], dim=1)
        log_var_x = torch.cat([torch.sum(log_var_zx[:, 0:4, ...], dim=1, keepdim=True), log_var_zx[:, 4:5, ...], log_var_zx[:, 5:6, ...]], dim=1)

        z = torch.cat([zx[:, 0:1, ...], zx[:, 1:2, ...], torch.sum(
            torch.cat([zx[:, 2:3, ...], zx[:, 4:5, ...], zx[:, 5:6, ...]], dim=1), dim=1,
            keepdim=True), zx[:, 3:4, ...]], dim=1)
        x = torch.cat([torch.sum(zx[:, 0:4, ...], dim=1, keepdim=True), zx[:, 4:5, ...], zx[:, 5:6, ...]], dim=1)

        K = 4  # n_class for anatomy
        N = 3  # n_class for pathology

        # compute VB params
        ###################################
        # appearance std rho

        residual = samples - (s + m + o)
        mu_rho_hat = (2 * self.args.gamma_rho + 1) / (residual * residual + 2 * self.args.phi_rho)
        normalization = torch.sum(mu_rho_hat).detach()
        a, _ = sample_normal_jit(m, torch.log(1 / mu_rho_hat))

        # Image line upsilon υ for anatomy
        alpha_upsilon_hat = 2 * self.args.gamma_upsilon + K
        difference_s = F.conv2d(mu_s, self.Ds, padding=1)
        beta_upsilon_hat = torch.sum(mu_z * (difference_s * difference_s + 2 * torch.exp(log_var_s)), dim=1, keepdim=True) + 2 * self.args.phi_upsilon  # B x 1 x W x H
        mu_upsilon_hat = alpha_upsilon_hat / beta_upsilon_hat

        # Seg boundary omega for anatomy
        difference_z = F.conv2d(mu_z, self.Dz, padding=1)  # B x K x W x H
        alpha_omega_hat = 2 * self.args.gamma_omega + 1
        pseudo_pi = torch.mean(mu_z, dim=(2, 3), keepdim=True)
        beta_omega_hat = pseudo_pi * (difference_z * difference_z + 2 * torch.exp(log_var_z)) + 2 * self.args.phi_omega
        mu_omega_hat = alpha_omega_hat / beta_omega_hat

        # Seg category probability pi for anatomy
        _, _, W, H = samples.shape
        alpha_pi_hat = self.args.alpha_pi + W * H / 2
        beta_pi_hat = torch.sum(mu_omega_hat * (difference_z * difference_z + 2 * torch.exp(log_var_z)), dim=(2, 3), keepdim=True) / 2 + self.args.beta_pi
        digamma_pi = torch.digamma(alpha_pi_hat + beta_pi_hat) - torch.digamma(beta_pi_hat)

        # Image line epsilon ε for pathology
        alpha_epsilon_hat = 2 * self.args.gamma_epsilon + N
        difference_o = F.conv2d(mu_o, self.Do, padding=1)
        beta_epsilon_hat = torch.sum(mu_x * (difference_o * difference_o + 2 * torch.exp(log_var_o)), dim=1, keepdim=True) + 2 * self.args.phi_epsilon  # B x 1 x W x H
        mu_epsilon_hat = alpha_epsilon_hat / beta_epsilon_hat

        # Seg boundary eta for pathology
        difference_x = F.conv2d(mu_x, self.Dx, padding=1)  # B x K x W x H
        alpha_eta_hat = 2 * self.args.gamma_eta + 1
        pseudo_eta = torch.mean(mu_x, dim=(2, 3), keepdim=True)
        beta_eta_hat = pseudo_eta * (difference_x * difference_x + 2 * torch.exp(log_var_x)) + 2 * self.args.phi_eta
        mu_eta_hat = alpha_eta_hat / beta_eta_hat

        # Seg category probability tau for pathology
        _, _, W, H = samples.shape
        alpha_tau_hat = self.args.alpha_tau + W * H / 2
        beta_tau_hat = torch.sum(mu_eta_hat * (difference_x * difference_x + 2 * torch.exp(log_var_x)), dim=(2, 3), keepdim=True) / 2 + self.args.beta_tau
        digamma_tau = torch.digamma(alpha_tau_hat + beta_tau_hat) - torch.digamma(beta_tau_hat)

        # compute loss-related
        kl_y = residual * mu_rho_hat.detach() * residual

        kl_mu_z = torch.sum(digamma_pi.detach() * difference_z * mu_omega_hat.detach() * difference_z, dim=1)
        kl_sigma_z = torch.sum(digamma_pi.detach() * (2 * torch.exp(log_var_z) * mu_omega_hat.detach() - log_var_z), dim=1)

        kl_mu_s = torch.sum(difference_s * difference_s * mu_upsilon_hat.detach() * mu_z.detach(), dim=1)
        kl_sigma_s = torch.sum(2 * torch.exp(log_var_s) * mu_upsilon_hat.detach() * mu_z.detach(), dim=1) - log_var_s

        kl_mu_x = torch.sum(digamma_tau.detach() * difference_x * mu_eta_hat.detach() * difference_x, dim=1)
        kl_sigma_x = torch.sum(digamma_tau.detach() * (2 * torch.exp(log_var_x) * mu_eta_hat.detach() - log_var_x), dim=1)

        kl_mu_o = torch.sum(difference_o * difference_o * mu_epsilon_hat.detach() * mu_o.detach(), dim=1)
        kl_sigma_o = torch.sum(2 * torch.exp(log_var_o) * mu_epsilon_hat.detach() * mu_o.detach(), dim=1) - log_var_o

        kl_mu_m = self.args.sigma_0 * mu_m * mu_m
        kl_sigma_m = self.args.sigma_0 * torch.exp(log_var_m) - log_var_m

        visualize = {'recon_shape': torch.cat([torch.mean(s, dim=1, keepdim=True), torch.mean(mu_s, dim=1, keepdim=True), torch.exp(log_var_s / 2)]),
                     'recon_pathology': torch.cat([torch.mean(o, dim=1, keepdim=True), torch.mean(mu_o, dim=1, keepdim=True),
                                           torch.exp(log_var_o / 2)]),
                     'recon_appearance': torch.cat([torch.mean(a, dim=1, keepdim=True), torch.mean(m, dim=1, keepdim=True),
                                         torch.mean(1 / mu_rho_hat.sqrt(), dim=1, keepdim=True)]),
                     'myo_logit': torch.cat([z[:, 2:3, ...], mu_z[:, 2:3, ...], torch.exp(log_var_z / 2)[:, 2:3, ...]]),
                     'scare_logit': torch.cat([x[:, 1:2, ...], mu_x[:, 1:2, ...], torch.exp(log_var_x / 2)[:, 1:2, ...]]),
                     'shape_lines': mu_upsilon_hat,
                     'o_lines': mu_epsilon_hat,
                     'contour_z': mu_omega_hat[:, 2:3, ...],
                     }

        visualize_test = {'y': samples, 'a': a,
                          'm': m,
                          'rho': mu_rho_hat, 's': s, 'o': o,
                          'epsilon': mu_epsilon_hat,
                          'upsilon': mu_upsilon_hat, 'z': z, 'x': x, 'omega': mu_omega_hat,
                          'eta': mu_eta_hat,
                          'a_mean': torch.mean(a, dim=1, keepdim=True),
                          'm_mean': torch.mean(m, dim=1, keepdim=True),
                          'rho_mean': torch.mean(mu_rho_hat, dim=1, keepdim=True),
                          'mu_s': mu_s,
                          'mu_o': mu_o,
                          }

        pred = zx if self.training else mu_zx
        out = {'pred_masks': pred,
               'kl_y': kl_y,
               'kl_mu_z': kl_mu_z, 'kl_sigma_z': kl_sigma_z,
               'kl_mu_s': kl_mu_s, 'kl_sigma_s': kl_sigma_s,
               'kl_mu_x': kl_mu_x, 'kl_sigma_x': kl_sigma_x,
               'kl_mu_o': kl_mu_o, 'kl_sigma_o': kl_sigma_o,
               'kl_mu_m': kl_mu_m, 'kl_sigma_m': kl_sigma_m,

               'normalization': normalization,
               'rho': mu_rho_hat,
               'omega': mu_omega_hat * digamma_pi,
               'upsilon': mu_upsilon_hat * mu_z,
               'eta': mu_eta_hat * digamma_tau,
               'epsilon': mu_epsilon_hat * mu_x,
               'visualize': visualize,
               'visualize_test': visualize_test,
               }
        return out


class SetCriterion(nn.Module):
    """ This class computes the loss for HSCMnet.
    """

    def __init__(self, losses, weight_dict, args):
        super().__init__()
        self.losses = losses
        self.weight_dict = weight_dict
        self.args = args

    def loss_Bayes(self, outputs, targets):
        N = outputs['normalization']
        loss_y = torch.sum(outputs['kl_y']) / N
        loss_mu_m = torch.sum(outputs['kl_mu_m']) / N
        loss_sigma_m = torch.sum(outputs['kl_sigma_m']) / N
        loss_mu_s = torch.sum(outputs['kl_mu_s']) / N
        loss_sigma_s = torch.sum(outputs['kl_sigma_s']) / N
        loss_mu_z = torch.sum(outputs['kl_mu_z']) / N
        loss_sigma_z = torch.sum(outputs['kl_sigma_z']) / N
        loss_mu_o = torch.sum(outputs['kl_mu_o']) / N
        loss_sigma_o = torch.sum(outputs['kl_sigma_o']) / N
        loss_mu_x = torch.sum(outputs['kl_mu_x']) / N
        loss_sigma_x = torch.sum(outputs['kl_sigma_x']) / N

        mean_rho = torch.mean(outputs['rho'])
        mean_omega = torch.mean(outputs['omega'])
        mean_upsilon = torch.mean(outputs['upsilon'])
        mean_eta = torch.mean(outputs['eta'])
        mean_epsilon = torch.mean(outputs['epsilon'])
        loss_Bayes = loss_y + loss_mu_m + loss_sigma_m + loss_mu_s + loss_sigma_s + loss_mu_z + loss_sigma_z + loss_mu_o + loss_sigma_o + loss_mu_x + loss_sigma_x
        losses = {
            'mean_rho': mean_rho,
            'mean_omega': mean_omega,
            'mean_upsilon': mean_upsilon,
            'mean_eta': mean_eta,
            'mean_epsilon': mean_epsilon,
            'loss_Bayes': loss_Bayes,
        }
        return losses

    def loss_AvgDice(self, outputs, targets):
        src_masks = outputs["pred_masks"]
        src_masks = src_masks.argmax(1)
        targets_masks = targets.argmax(1)
        avg_dice = 0
        for i in range(1, 6, 1):
            dice = (2 * torch.sum((src_masks == i) * (targets_masks == i), (1, 2)).float()) / (
                        torch.sum(src_masks == i, (1, 2)).float() + torch.sum(targets_masks == i,
                                                                              (1, 2)).float() + 1e-10)
            avg_dice += dice.mean()
        return {"loss_AvgDice": avg_dice / 5}

    def loss_Inclusive(self, outputs, targets):
        scar_edema = outputs["pred_masks"]
        scar = scar_edema[:, 4:5, ...]
        edema = scar_edema[:, 4:5, ...] + scar_edema[:, 5:6, ...]

        gd_scar = targets[:, 4:5, ...]
        gd_edema = targets[:, 4:5, ...] + targets[:, 5:6, ...]

        gd_myo = targets[:, 2:3, ...]
        constraint_loss_myo_scar = -1 * (1 - gd_myo) * torch.log((1 - scar) + 1e-10)
        constraint_loss_myo_scar = constraint_loss_myo_scar.sum() / ((1 - gd_myo).sum() + 1e-10)
        constraint_loss_myo_edema = -1 * (1 - gd_myo) * torch.log((1 - edema) + 1e-10)
        constraint_loss_myo_edema = constraint_loss_myo_edema.sum() / ((1 - gd_myo).sum() + 1e-10)
        # (scar, gd_edema)
        inclusive_loss_scar = -1 * (1 - gd_edema) * torch.log((1 - scar) + 1e-10)
        inclusive_loss_scar = inclusive_loss_scar.sum() / ((1 - gd_edema).sum() + 1e-10)
        # (edema, gd_scar)
        inclusive_loss_edema = -1 * gd_scar * torch.log(edema + 1e-10)
        inclusive_loss_edema = inclusive_loss_edema.sum() / (gd_scar.sum() + 1e-10)

        return {"loss_Inclusive": 0.2 * inclusive_loss_scar + 0.2 * inclusive_loss_edema + 1.0 * constraint_loss_myo_edema + 0.1 * constraint_loss_myo_scar}


    def loss_CrossEntropy(self, outputs, targets, eps=1e-12):
        src_masks = outputs["pred_masks"]
        y_labeled = targets[:, 0:6, :, :]
        cross_entropy = -torch.sum(y_labeled * torch.log(src_masks + eps), dim=1)
        # criterion = nn.BCEWithLogitsLoss(reduction='none')
        # raw_loss = criterion(src_masks, y_labeled)
        losses = {
            "loss_CrossEntropy": cross_entropy.mean(),
        }
        return losses

    def get_loss(self, loss, outputs, targets):
        loss_map = {'Bayes': self.loss_Bayes,
                    'CrossEntropy': self.loss_CrossEntropy,
                    'Inclusive': self.loss_Inclusive,
                    'AvgDice': self.loss_AvgDice,
                    }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets)

    def forward(self, outputs, targets):
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets))
        return losses


class PostProcessSegm(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    @torch.no_grad()
    def forward(self, results, outputs, orig_target_sizes, max_target_sizes):
        assert len(orig_target_sizes) == len(max_target_sizes)
        max_h, max_w = max_target_sizes.max(0)[0].tolist()
        outputs_masks = outputs["pred_masks"].squeeze(2)
        outputs_masks = F.interpolate(outputs_masks, size=(max_h, max_w), mode="bilinear", align_corners=False)
        outputs_masks = (outputs_masks.sigmoid() > self.threshold).cpu()

        for i, (cur_mask, t, tt) in enumerate(zip(outputs_masks, max_target_sizes, orig_target_sizes)):
            img_h, img_w = t[0], t[1]
            results[i]["masks"] = cur_mask[:, :img_h, :img_w].unsqueeze(1)
            results[i]["masks"] = F.interpolate(
                results[i]["masks"].float(), size=tuple(tt.tolist()), mode="nearest"
            ).byte()
        return results


class Visualization(nn.Module):
    def __init__(self):
        super().__init__()

    def save_image(self, image, tag, epoch, writer):
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)
        grid = torchvision.utils.make_grid(image, nrow=4, pad_value=1)
        writer.add_image(tag, grid, epoch)

    def forward(self, inputs, outputs, labels, others, epoch, writer):
        self.save_image(inputs, 'inputs', epoch, writer)
        self.save_image(outputs.float(), 'outputs', epoch, writer)
        self.save_image(labels.float(), 'labels', epoch, writer)
        self.save_image(others['recon_shape'].float(), 'recon_shape', epoch, writer)
        self.save_image(others['recon_pathology'].float(), 'recon_pathology', epoch, writer)
        self.save_image(others['recon_appearance'].float(), 'recon_appearance', epoch, writer)
        self.save_image(others['myo_logit'].float(), 'myo_logit', epoch, writer)
        self.save_image(others['shape_lines'].float(), 'shape_lines', epoch, writer)
        self.save_image(others['contour_z'].float(), 'contour_z', epoch, writer)


def build(args):
    device = torch.device(args.device)
    model = HSCMnet(args, freeze_whst=(args.frozen_weights is not None))
    if args.model == 'Baseline':
        weight_dict = {
            'loss_CrossEntropy': args.CrossEntropy_loss_coef,
            # 'loss_AvgDice': args.AvgDice_loss_coef,  
            # 'loss_Bayes':args.Bayes_loss_coef,
        }
    else:
        weight_dict = {
            'loss_CrossEntropy': args.CrossEntropy_loss_coef,
            'loss_Inclusive': args.Inclusive_loss_coef,
            # 'loss_AvgDice': args.AvgDice_loss_coef,
            'loss_Bayes': args.Bayes_loss_coef,
        }
    losses = ['CrossEntropy', 'AvgDice', 'Bayes', 'Inclusive']
    criterion = SetCriterion(losses=losses, weight_dict=weight_dict, args=args)
    criterion.to(device)
    visualizer = Visualization()
    postprocessors = {'segm': PostProcessSegm()}

    return model, criterion, postprocessors, visualizer
