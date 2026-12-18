"""Training objectives for M1 (Set), M2 (Neural Factor/CRF), and M3 (Latent Pointer AR)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .heads import NEG_INF, masked_log_softmax, masked_softmax
from .inference import compute_joint_energy, parallel_sum_product_bp


def _masked_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean cross-entropy over valid questions."""
    log_p = masked_log_softmax(logits, option_mask, dim=-1)
    safe_t = targets.clamp(min=0, max=logits.shape[-1] - 1)
    nll = -log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
    q_f = question_mask.float()
    return (nll * q_f).sum() / q_f.sum().clamp(min=1.0)


def _masked_brier(
    probs: torch.Tensor,
    targets: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean multi-class Brier score over valid questions."""
    c_max = probs.shape[-1]
    safe_t = targets.clamp(min=0, max=c_max - 1)
    y_oh = F.one_hot(safe_t, num_classes=c_max).to(probs.dtype) * option_mask.float()
    sq = ((probs - y_oh) ** 2 * option_mask.float()).sum(dim=-1)
    q_f = question_mask.float()
    return (sq * q_f).sum() / q_f.sum().clamp(min=1.0)


def m1_loss(
    refined_unary: torch.Tensor,
    targets: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
    lambda_cal: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """M1 loss: masked cross-entropy + Brier calibration regularizer."""
    ce = _masked_ce(refined_unary, targets, option_mask, question_mask)
    probs = masked_softmax(refined_unary, option_mask, dim=-1)
    brier = _masked_brier(probs, targets, option_mask, question_mask)
    total = ce + lambda_cal * brier
    return total, {"loss": float(total.item()), "ce": float(ce.item()), "brier": float(brier.item())}


def _sample_hard_negatives(
    tilde_u: torch.Tensor,
    targets: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
) -> torch.Tensor:
    """Construct K=3 hard negative assignments [B, 3, Q]: unary argmax + 1-flip + 2-flip."""
    bsz, q_max, c_max = tilde_u.shape
    device = tilde_u.device
    unary_arg = tilde_u.masked_fill(~option_mask, NEG_INF).argmax(dim=-1)

    neg_1 = targets.clone()
    neg_2 = targets.clone()
    for b in range(bsz):
        valid_qs = torch.nonzero(question_mask[b], as_tuple=False).squeeze(-1).tolist()
        if not valid_qs:
            continue
        # Single-question flip to a valid wrong option
        q1 = valid_qs[int(torch.randint(len(valid_qs), (1,), device=device).item())]
        c1 = int(option_mask[b, q1].sum().item())
        if c1 > 1:
            wrong = (int(targets[b, q1].item()) + int(torch.randint(1, c1, (1,), device=device).item())) % c1
            neg_1[b, q1] = wrong
        # Pair-question flip
        if len(valid_qs) >= 2:
            perm = torch.randperm(len(valid_qs), device=device)[:2].tolist()
            for idx in perm:
                qq = valid_qs[idx]
                cc = int(option_mask[b, qq].sum().item())
                if cc > 1:
                    neg_2[b, qq] = (int(targets[b, qq].item()) + int(torch.randint(1, cc, (1,), device=device).item())) % cc

    return torch.stack([unary_arg, neg_1, neg_2], dim=1)


def m2_composite_loss(
    tilde_u: torch.Tensor,
    psi: torch.Tensor,
    g: torch.Tensor,
    targets: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
    lambda_margin: float = 0.5,
    lambda_cal: float = 0.25,
    lambda_sparse: float = 0.05,
    lambda_psi_l2: float = 1e-2,
    bp_iters: int = 4,
    margin_gamma: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """M2 composite loss: sibling-dropout Pseudolikelihood + Hamming-margin + BP Brier + sparsity."""
    bsz, q_max, c_max = tilde_u.shape
    device = tilde_u.device
    safe_t = targets.clamp(min=0, max=c_max - 1)
    y_oh = F.one_hot(safe_t, num_classes=c_max).to(psi.dtype) * question_mask.float().unsqueeze(-1)

    # 1. Full-sibling and random-sibling-dropout Pseudolikelihood
    full_pair = torch.einsum("bqrcd,brd->bqc", psi, y_oh)
    l_pll_full = _masked_ce(tilde_u + full_pair, targets, option_mask, question_mask)

    drop_rate = torch.rand((bsz, 1), device=device)
    keep_sib = (torch.rand((bsz, q_max), device=device) > drop_rate).to(psi.dtype) * question_mask.float()
    drop_pair = torch.einsum("bqrcd,brd->bqc", psi, y_oh * keep_sib.unsqueeze(-1))
    l_pll_drop = _masked_ce(tilde_u + drop_pair, targets, option_mask, question_mask)
    l_pll = 0.5 * (l_pll_full + l_pll_drop)

    # 2. Hard-negative Hamming-margin structured energy loss
    negs = _sample_hard_negatives(tilde_u, targets, option_mask, question_mask)  # [B, 3, Q]
    e_pos = compute_joint_energy(targets.unsqueeze(1), tilde_u, psi, question_mask)  # [B, 1]
    e_neg = compute_joint_energy(negs, tilde_u, psi, question_mask)                  # [B, 3]
    hamming = ((negs != targets.unsqueeze(1)) & question_mask.unsqueeze(1)).float().sum(dim=-1)
    l_margin = F.relu(margin_gamma * hamming - (e_pos - e_neg)).mean()

    # 3. Differentiable BP marginal Brier calibration anchor
    bp_logp = parallel_sum_product_bp(
        tilde_u, psi, option_mask, question_mask, n_iters=bp_iters, damping=0.5
    )
    bp_probs = torch.where(option_mask, torch.exp(bp_logp), torch.zeros_like(bp_logp))
    l_cal = _masked_brier(bp_probs, targets, option_mask, question_mask)

    # 4. Off-diagonal edge-gate sparsity & pairwise potential L2 regularization
    off_diag = ~torch.eye(q_max, dtype=torch.bool, device=device).unsqueeze(0)
    valid_pair_bool = question_mask.unsqueeze(2) & question_mask.unsqueeze(1) & off_diag
    valid_pairs = valid_pair_bool.float()
    l_sparse = (g * valid_pairs).sum() / valid_pairs.sum().clamp(min=1.0)

    valid_opt_pair = (
        valid_pair_bool.unsqueeze(-1).unsqueeze(-1)
        & option_mask.unsqueeze(2).unsqueeze(4)
        & option_mask.unsqueeze(1).unsqueeze(3)
    ).float()
    l_psi_l2 = (psi.pow(2) * valid_opt_pair).sum() / valid_opt_pair.sum().clamp(min=1.0)

    total = (
        l_pll
        + lambda_margin * l_margin
        + lambda_cal * l_cal
        + lambda_sparse * l_sparse
        + lambda_psi_l2 * l_psi_l2
    )
    return total, {
        "loss": float(total.item()),
        "pll": float(l_pll.item()),
        "margin": float(l_margin.item()),
        "cal": float(l_cal.item()),
        "sparse": float(l_sparse.item()),
        "psi_l2": float(l_psi_l2.item()),
    }


def m2b_mixture_loss(
    log_pi: torch.Tensor,
    world_log_probs: torch.Tensor,
    marg_probs: torch.Tensor,
    targets: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
    lambda_cal: float = 0.25,
    lambda_wta: float = 0.10,
    world_delta: torch.Tensor | None = None,
    lambda_delta_l2: float = 5e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """M2b loss: exact per-question joint NLL + WTA-on-likelihood sharpening + exact marginal Brier + delta L2."""
    bsz, n_worlds, _q_max, c_max = world_log_probs.shape
    safe_t = targets.clamp(min=0, max=c_max - 1)
    idx = safe_t[:, None, :, None].expand(-1, n_worlds, -1, 1)
    lp_y = world_log_probs.gather(-1, idx).squeeze(-1)  # [B, M, Q]
    q_f = question_mask.float()
    world_joint_lp = (lp_y * q_f.unsqueeze(1)).sum(dim=-1)  # [B, M]
    joint_lp = torch.logsumexp(log_pi + world_joint_lp, dim=-1)  # [B]
    q_counts = q_f.sum(dim=-1).clamp(min=1.0)
    l_nll = (-joint_lp / q_counts).mean()

    # Winner-Take-All sharpening selected by world_joint_lp ONLY (never log_pi -> no mode collapse)
    m_star = world_joint_lp.detach().argmax(dim=-1)
    l_wta = (-world_joint_lp[torch.arange(bsz, device=log_pi.device), m_star] / q_counts).mean()

    l_cal = _masked_brier(marg_probs, targets, option_mask, question_mask)
    total = l_nll + lambda_wta * l_wta + lambda_cal * l_cal
    l_delta_val = 0.0
    if world_delta is not None and lambda_delta_l2 > 0.0:
        valid_m_opt = (option_mask & question_mask.unsqueeze(-1)).unsqueeze(1).expand_as(world_delta).float()
        l_delta_l2 = (world_delta.pow(2) * valid_m_opt).sum() / valid_m_opt.sum().clamp(min=1.0)
        total = total + lambda_delta_l2 * l_delta_l2
        l_delta_val = float(l_delta_l2.item())

    return total, {
        "loss": float(total.item()),
        "nll": float(l_nll.item()),
        "wta": float(l_wta.item()),
        "cal": float(l_cal.item()),
        "delta_l2": l_delta_val,
    }


def m3_pointer_loss(
    ordered_logits: torch.Tensor,
    ordered_targets: torch.Tensor,
    ordered_opt_mask: torch.Tensor,
    ordered_q_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """M3 loss: teacher-forced causal pointer cross-entropy over random question permutations."""
    ce = _masked_ce(ordered_logits, ordered_targets, ordered_opt_mask, ordered_q_mask)
    return ce, {"loss": float(ce.item()), "ce": float(ce.item())}
