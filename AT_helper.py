"""Adversarial-example helpers preserved in the restricted public release.

This module retains selected helper implementations so editors and reviewers can
inspect the adversarial distillation point generation strategy referenced by the
manuscript. The full training loop that invokes these helpers remains private.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torch.optim as optim


def adaad_inner_loss(model,
                     teacher_model,
                     x_natural,
                     step_size=2/255,
                     steps=10,
                     epsilon=8/255,
                     BN_eval=True,
                     random_init=True,
                     clip_min=0.0,
                     clip_max=1.0):
    """Approximate the Section 3.2 inner maximization for adversarial distillation.

    Public manuscript mapping:
    - `x_natural` corresponds to the natural sample `x_i`
    - `steps` corresponds to the projected ascent length `K`
    - `epsilon` corresponds to the perturbation budget `epsilon`
    - `step_size` corresponds to the inner-loop ascent step size `alpha_p`
    - the returned `x_adv` corresponds to the adversarial distillation point `x_i*`

    Manuscript anchor:
    - Eq. (2): local perturbation neighborhood B_p(x_i, epsilon)
    - Eq. (3): maximize teacher-student KL discrepancy over the perturbation set
    - Eq. (4): projected ascent update for delta_{i,k}
    - Eq. (5): x_i* = x_i + delta_{i,K}

    The optimization target is the KL discrepancy between teacher and student
    softened predictions. In the manuscript-aligned interpretation, maximizing this
    discrepancy is used only to expose hard adversarial distillation points in the
    inner loop; it does not by itself define the outer training objective.
    """
    criterion_kl = nn.KLDivLoss(reduction='none')
    if BN_eval:
        model.eval()

    teacher_model.eval()
    if random_init:
        x_adv = x_natural.detach() + 0.001 * torch.randn(x_natural.shape).cuda().detach()
    else:
        x_adv = x_natural.detach()
    for _ in range(steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_kl = criterion_kl(F.log_softmax(model(x_adv), dim=1),
                                   F.softmax(teacher_model(x_adv), dim=1))
            loss_kl = torch.sum(loss_kl)
        grad = torch.autograd.grad(loss_kl, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x_natural -
                          epsilon), x_natural + epsilon)
        x_adv = torch.clamp(x_adv, clip_min, clip_max)

    if BN_eval:
        model.train()
    model.train()

    x_adv = Variable(torch.clamp(x_adv, clip_min, clip_max),
                     requires_grad=False)
    return x_adv


def Madry_PGD(model, x_ori, y,
              step_size=2/255,
              steps=10,
              epsilon=8/255,
              norm='L_inf',
              BN_eval=True,
              random_init=True,
              clip_min=0.0,
              clip_max=1.0):
    """Generic PGD helper retained for baseline or utility attack generation.

    This helper is preserved as a standard adversarial-example utility. Unlike
    `adaad_inner_loss`, it is not the manuscript-specific Section 3.2 mechanism.
    """
    criterion = nn.CrossEntropyLoss()

    if BN_eval:
        model.eval()
    if random_init:
        x_adv = x_ori.detach() + 0.001 * torch.randn(x_ori.shape).cuda().detach()
    else:
        x_adv = x_ori.detach()
    x_adv = torch.clamp(x_adv, clip_min, clip_max)
    if norm == 'L_inf':
        for _ in range(steps):
            x_adv.requires_grad_()
            with torch.enable_grad():
                loss_i = criterion(model(x_adv), y)

            grad = torch.autograd.grad(loss_i, [x_adv])[0]
            x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
            x_adv = torch.min(
                torch.max(x_adv, x_ori - epsilon), x_ori + epsilon)
            x_adv = torch.clamp(x_adv, clip_min, clip_max)
    else:
        raise NotImplementedError
    if BN_eval:
        model.train()
    return x_adv
