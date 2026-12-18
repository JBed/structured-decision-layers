"""Vectorized single-pass structured inference: BP, exact MAP, multi-seed ICM, and latent beam."""

from __future__ import annotations

import itertools
from typing import Any

import torch
import torch.nn.functional as F

from .heads import NEG_INF, LatentPointerARHead, masked_log_softmax, masked_softmax


def parallel_sum_product_bp(
    unary: torch.Tensor,
    psi: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
    n_iters: int = 6,
    damping: float = 0.5,
) -> torch.Tensor:
    """Damped log-space parallel Sum-Product Loopy Belief Propagation.

    Args:
        unary: [B, Q, C] unary log-potentials
        psi: [B, Q, Q, C, C] symmetric pairwise potentials psi[b, r, q, c_r, c_q]
        option_mask: [B, Q, C] bool
        question_mask: [B, Q] bool
    Returns:
        Normalized log-marginals [B, Q, C] (0.0 on padded options).
    """
    bsz, q_max, c_max = unary.shape
    device = unary.device
    dtype = unary.dtype

    off_diag = ~torch.eye(q_max, dtype=torch.bool, device=device).unsqueeze(0)
    valid_edge = (question_mask.unsqueeze(2) & question_mask.unsqueeze(1) & off_diag).unsqueeze(-1)
    target_opt_valid = valid_edge & option_mask.unsqueeze(1)  # [B, Q_r, Q_q, C_q]
    source_opt_valid = option_mask.unsqueeze(2)  # [B, Q_r, 1, C_r]

    msg = torch.zeros((bsz, q_max, q_max, c_max), device=device, dtype=dtype)
    unary_clean = unary.masked_fill(~option_mask, NEG_INF)

    for _ in range(n_iters):
        # Incoming message sum to node r: [B, Q_r, C_r]
        total_in = msg.sum(dim=1)
        # Cavity belief at r excluding message from q -> r: [B, Q_r, Q_q, C_r]
        msg_rev = msg.transpose(1, 2)
        cavity = unary_clean.unsqueeze(2) + total_in.unsqueeze(2) - msg_rev
        cavity = cavity.masked_fill(~source_opt_valid, NEG_INF)

        # Contract over source option c_r: [B, Q_r, Q_q, C_r, C_q] -> [B, Q_r, Q_q, C_q]
        scores = cavity.unsqueeze(-1) + psi
        new_msg = torch.logsumexp(scores, dim=3)

        # Normalize message over valid target options c_q to prevent drift
        new_msg = masked_log_softmax(new_msg, target_opt_valid, dim=-1)
        new_msg = new_msg * target_opt_valid.float()
        msg = damping * msg + (1.0 - damping) * new_msg

    log_belief = unary_clean + msg.sum(dim=1)
    return masked_log_softmax(log_belief, option_mask, dim=-1)


def parallel_max_product_bp(
    unary: torch.Tensor,
    psi: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
    n_iters: int = 6,
    damping: float = 0.5,
) -> torch.Tensor:
    """Damped log-space parallel Max-Product BP returning max-marginal scores [B, Q, C]."""
    bsz, q_max, c_max = unary.shape
    device = unary.device
    dtype = unary.dtype

    off_diag = ~torch.eye(q_max, dtype=torch.bool, device=device).unsqueeze(0)
    valid_edge = (question_mask.unsqueeze(2) & question_mask.unsqueeze(1) & off_diag).unsqueeze(-1)
    target_opt_valid = valid_edge & option_mask.unsqueeze(1)
    source_opt_valid = option_mask.unsqueeze(2)

    msg = torch.zeros((bsz, q_max, q_max, c_max), device=device, dtype=dtype)
    unary_clean = unary.masked_fill(~option_mask, NEG_INF)

    for _ in range(n_iters):
        total_in = msg.sum(dim=1)
        cavity = unary_clean.unsqueeze(2) + total_in.unsqueeze(2) - msg.transpose(1, 2)
        cavity = cavity.masked_fill(~source_opt_valid, NEG_INF)
        scores = cavity.unsqueeze(-1) + psi
        new_msg = scores.max(dim=3).values
        # Shift by max valid entry for numerical stability
        max_val = new_msg.masked_fill(~target_opt_valid, NEG_INF).max(dim=-1, keepdim=True).values
        max_val = torch.where(target_opt_valid.any(dim=-1, keepdim=True), max_val, torch.zeros_like(max_val))
        new_msg = (new_msg - max_val) * target_opt_valid.float()
        msg = damping * msg + (1.0 - damping) * new_msg

    return (unary_clean + msg.sum(dim=1)).masked_fill(~option_mask, NEG_INF)


def compute_joint_energy(
    assignments: torch.Tensor,
    unary: torch.Tensor,
    psi: torch.Tensor,
    question_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute exact joint energy E(y) = sum_q u_{q,y_q} + 0.5 * sum_{q!=r} psi_{q,r}(y_q, y_r).

    Args:
        assignments: [B, K, Q] integer option indices
        unary: [B, Q, C]
        psi: [B, Q, Q, C, C]
        question_mask: [B, Q]
    Returns:
        energies: [B, K]
    """
    bsz, k_seeds, q_max = assignments.shape
    c_max = unary.shape[-1]
    safe_y = assignments.clamp(min=0, max=c_max - 1)
    q_f = question_mask.float()  # [B, Q]

    # Unary term: [B, K, Q]
    u_exp = unary.unsqueeze(1).expand(-1, k_seeds, -1, -1)
    u_sel = u_exp.gather(3, safe_y.unsqueeze(-1)).squeeze(-1) * q_f.unsqueeze(1)
    e_unary = u_sel.sum(dim=-1)

    # Pairwise term via one-hot contraction (fast for small/medium Q)
    y_oh = F.one_hot(safe_y, num_classes=c_max).to(psi.dtype) * q_f.unsqueeze(1).unsqueeze(-1)
    e_pair = 0.5 * torch.einsum("bkqc,bqrcd,bkrd->bk", y_oh, psi, y_oh)
    return e_unary + e_pair


def exact_joint_inference(
    unary_1d: torch.Tensor,
    psi_1d: torch.Tensor,
    option_mask_1d: torch.Tensor,
    question_mask_1d: torch.Tensor,
) -> dict[str, Any]:
    """Exact brute-force enumeration over all valid joint states (use when prod C_q <= 4096)."""
    device = unary_1d.device
    q_max, c_max = unary_1d.shape
    valid_qs = torch.nonzero(question_mask_1d, as_tuple=False).squeeze(-1).tolist()
    ranges = [list(range(int(option_mask_1d[q].sum().item()))) for q in valid_qs]
    combos = list(itertools.product(*ranges))
    n_states = len(combos)

    all_y = torch.zeros((1, n_states, q_max), dtype=torch.long, device=device)
    for idx, combo in enumerate(combos):
        for q, val in zip(valid_qs, combo):
            all_y[0, idx, q] = val

    energies = compute_joint_energy(
        all_y,
        unary_1d.unsqueeze(0),
        psi_1d.unsqueeze(0),
        question_mask_1d.unsqueeze(0),
    ).squeeze(0)  # [N_states]

    log_z = torch.logsumexp(energies, dim=0)
    state_probs = torch.exp(energies - log_z)

    exact_marginals = torch.zeros((q_max, c_max), dtype=unary_1d.dtype, device=device)
    for q in valid_qs:
        c_cnt = int(option_mask_1d[q].sum().item())
        for c in range(c_cnt):
            exact_marginals[q, c] = state_probs[all_y[0, :, q] == c].sum()

    best_idx = int(energies.argmax().item())
    return {
        "log_z": float(log_z.item()),
        "exact_marginals": exact_marginals,
        "map_assignment": all_y[0, best_idx],
        "map_energy": float(energies[best_idx].item()),
        "combos": combos,
        "state_probs": state_probs,
    }


@torch.no_grad()
def parallel_max_product_icm(
    unary: torch.Tensor,
    psi: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
    n_seeds: int = 16,
    n_sweeps: int = 8,
    bp_iters: int = 6,
    bp_damping: float = 0.5,
    hard_pair_mask: torch.Tensor | None = None,
    exact_threshold: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass joint MAP + coherent BP marginals (exact when small, multi-seed ICM otherwise)."""
    bsz, q_max, c_max = unary.shape
    device = unary.device

    psi_eff = psi if hard_pair_mask is None else psi.masked_fill(~hard_pair_mask, -1e4)
    bp_log_probs = parallel_sum_product_bp(
        unary, psi_eff, option_mask, question_mask, n_iters=bp_iters, damping=bp_damping
    )
    bp_probs = torch.where(option_mask, torch.exp(bp_log_probs), torch.zeros_like(bp_log_probs))

    # Initialize K seeds: unary argmax, Sum-BP argmax, Max-BP argmax, + Gumbel-sampled BP seeds
    max_bp_scores = parallel_max_product_bp(
        unary, psi_eff, option_mask, question_mask, n_iters=bp_iters, damping=bp_damping
    )
    unary_arg = unary.masked_fill(~option_mask, NEG_INF).argmax(dim=-1)
    sumbp_arg = bp_log_probs.masked_fill(~option_mask, NEG_INF).argmax(dim=-1)
    maxbp_arg = max_bp_scores.argmax(dim=-1)

    seeds = torch.zeros((bsz, max(3, n_seeds), q_max), dtype=torch.long, device=device)
    seeds[:, 0] = unary_arg
    seeds[:, 1] = sumbp_arg
    seeds[:, 2] = maxbp_arg
    if n_seeds > 3:
        temps = torch.linspace(0.5, 1.5, n_seeds - 3, device=device).view(1, -1, 1, 1)
        gumbel = -torch.log(-torch.log(torch.rand((bsz, n_seeds - 3, q_max, c_max), device=device).clamp(1e-6, 1.0 - 1e-6)))
        noisy = (bp_log_probs.unsqueeze(1) / temps + gumbel).masked_fill(~option_mask.unsqueeze(1), NEG_INF)
        seeds[:, 3:] = noisy.argmax(dim=-1)
    seeds = seeds[:, :n_seeds]

    # Vectorized steepest-ascent ICM (ZERO `for q in range(Q)` Python loop; strictly monotone in energy)
    b_arange = torch.arange(bsz, device=device).unsqueeze(1)
    k_arange = torch.arange(n_seeds, device=device).unsqueeze(0)
    for _ in range(n_sweeps):
        y_oh = F.one_hot(seeds.clamp(0, c_max - 1), num_classes=c_max).to(psi_eff.dtype)
        y_oh = y_oh * question_mask.float().unsqueeze(1).unsqueeze(-1)
        cond_all = unary.unsqueeze(1) + torch.einsum("bqrcd,bkrd->bkqc", psi_eff, y_oh)
        cond_all = cond_all.masked_fill(~option_mask.unsqueeze(1), NEG_INF)
        best_val, best_c = cond_all.max(dim=-1)  # [B, K, Q]
        cur_val = cond_all.gather(-1, seeds.unsqueeze(-1)).squeeze(-1)
        gain = (best_val - cur_val) * question_mask.float().unsqueeze(1)
        max_gain, q_star = gain.max(dim=-1)  # [B, K]
        if float(max_gain.max().item()) <= 1e-6:
            break
        improve = max_gain > 1e-6
        chosen_c = best_c[b_arange, k_arange, q_star]
        old_c = seeds[b_arange, k_arange, q_star]
        seeds[b_arange, k_arange, q_star] = torch.where(improve, chosen_c, old_c)

    energies = compute_joint_energy(seeds, unary, psi_eff, question_mask)
    best_k = energies.argmax(dim=1)
    b_idx = torch.arange(bsz, device=device)
    best_assign = seeds[b_idx, best_k]
    best_energy = energies[b_idx, best_k]

    # Exact override for small state spaces when requested
    if exact_threshold > 0:
        for b in range(bsz):
            valid_qs = torch.nonzero(question_mask[b], as_tuple=False).squeeze(-1).tolist()
            n_states = 1
            for q in valid_qs:
                n_states *= max(1, int(option_mask[b, q].sum().item()))
                if n_states > exact_threshold:
                    break
            if n_states <= exact_threshold:
                ex = exact_joint_inference(unary[b], psi_eff[b], option_mask[b], question_mask[b])
                best_assign[b] = ex["map_assignment"]
                best_energy[b] = ex["map_energy"]

    best_assign = torch.where(question_mask, best_assign, torch.zeros_like(best_assign))
    return best_assign, bp_probs, best_energy


@torch.no_grad()
def mixture_exact_candidate_decode(
    log_pi: torch.Tensor,
    world_log_probs: torch.Tensor,
    marg_probs: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-ms vectorized exact-candidate decoding for M2b (`MixtureOfWorldsHead`).

    Scores all M per-mode argmaxes + the marginal argmax under the exact mixture density
    log P(y | x) = logsumexp_m (log pi_m + sum_q log P(y_q | m, x)).
    """
    bsz, n_worlds, q_max, c_max = world_log_probs.shape
    device = world_log_probs.device
    opt_mask_m = option_mask.unsqueeze(1).expand(-1, n_worlds, -1, -1)

    mode_args = world_log_probs.masked_fill(~opt_mask_m, NEG_INF).argmax(dim=-1)  # [B, M, Q]
    marg_arg = marg_probs.masked_fill(~option_mask, NEG_INF).argmax(dim=-1, keepdim=False).unsqueeze(1)  # [B, 1, Q]
    cands = torch.cat([mode_args, marg_arg], dim=1)  # [B, M+1, Q]
    n_cands = n_worlds + 1

    # Evaluate exact mixture log-density for all M+1 candidates in one vectorized pass:
    # cands_exp: [B, M+1, M, Q, 1] -> gather from world_log_probs [B, 1, M, Q, C]
    safe_c = cands.clamp(0, c_max - 1)
    wlp_exp = world_log_probs.unsqueeze(1).expand(-1, n_cands, -1, -1, -1)
    idx_exp = safe_c.unsqueeze(2).unsqueeze(-1).expand(-1, -1, n_worlds, -1, 1)
    gathered = wlp_exp.gather(-1, idx_exp).squeeze(-1)  # [B, M+1, M, Q]
    sum_q = (gathered * question_mask[:, None, None, :].float()).sum(dim=-1)  # [B, M+1, M]
    cand_lp = torch.logsumexp(log_pi.unsqueeze(1) + sum_q, dim=-1)  # [B, M+1]

    best_k = cand_lp.argmax(dim=1)
    b_idx = torch.arange(bsz, device=device)
    best_assign = torch.where(question_mask, cands[b_idx, best_k], torch.zeros((bsz, q_max), dtype=torch.long, device=device))
    return best_assign, marg_probs, cand_lp[b_idx, best_k], torch.exp(log_pi)


@torch.no_grad()
def latent_beam_decode(
    model: LatentPointerARHead,
    unary: torch.Tensor,
    h_dec: torch.Tensor,
    h_opt: torch.Tensor,
    option_mask: torch.Tensor,
    question_mask: torch.Tensor,
    beam_size: int = 4,
    order: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KV-cached batched beam search over M3 (`LatentPointerARHead`) with zero generated text tokens."""
    bsz, q_max, c_max = unary.shape
    device = unary.device
    tilde_u, z_opt, z_q_ctx = model.encode_context(unary, h_dec, h_opt, option_mask, question_mask)

    if order is None:
        order = torch.arange(q_max, device=device).unsqueeze(0).expand(bsz, -1)

    best_assign = torch.zeros((bsz, q_max), dtype=torch.long, device=device)
    best_probs = torch.zeros((bsz, q_max, c_max), dtype=unary.dtype, device=device)
    best_logprob = torch.zeros((bsz,), dtype=unary.dtype, device=device)

    for b in range(bsz):
        n_valid = int(question_mask[b].sum().item())
        has_sib = n_valid > 1
        perm_b = order[b, :n_valid]
        ord_u = tilde_u[b, perm_b]         # [Qv, C]
        ord_z_opt = z_opt[b, perm_b]       # [Qv, C, H]
        ord_z_q = z_q_ctx[b, perm_b]       # [Qv, H]
        ord_om = option_mask[b, perm_b]    # [Qv, C]

        beams_y = torch.zeros((1, 0), dtype=torch.long, device=device)
        prev_emb: torch.Tensor | None = None
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        beams_lp = torch.zeros((1,), dtype=unary.dtype, device=device)
        beams_step_p: list[torch.Tensor] = []

        for t in range(n_valid):
            k_cur = beams_y.shape[0]
            logits_t, next_kvs = model.step_logits_cached(
                step_idx=t,
                slot_u=ord_u[t].unsqueeze(0).expand(k_cur, -1),
                slot_z_opt=ord_z_opt[t].unsqueeze(0).expand(k_cur, -1, -1),
                slot_z_q=ord_z_q[t].unsqueeze(0).expand(k_cur, -1),
                slot_opt_mask=ord_om[t].unsqueeze(0).expand(k_cur, -1),
                prev_chosen_opt=prev_emb,
                past_kvs=past_kvs,
                has_siblings=has_sib,
            )
            logp_t = masked_log_softmax(logits_t, ord_om[t].unsqueeze(0).expand(k_cur, -1), dim=-1)
            probs_t = masked_softmax(logits_t, ord_om[t].unsqueeze(0).expand(k_cur, -1), dim=-1)
            logp_t_masked = logp_t.masked_fill(~ord_om[t].unsqueeze(0).expand(k_cur, -1), NEG_INF)

            cand_lp = (beams_lp.unsqueeze(1) + logp_t_masked).reshape(-1)
            k_next = min(beam_size, int(ord_om[t].sum().item()) * k_cur)
            top_lp, top_idx = torch.topk(cand_lp, k=k_next)
            parent_idx = top_idx // c_max
            opt_idx = top_idx % c_max

            beams_y = torch.cat([beams_y[parent_idx], opt_idx.unsqueeze(1)], dim=1)
            prev_emb = ord_z_opt[t, opt_idx]  # [k_next, H]
            past_kvs = [(k[parent_idx], v[parent_idx]) for k, v in next_kvs]
            beams_lp = top_lp
            beams_step_p = [sp[parent_idx] for sp in beams_step_p] + [probs_t[parent_idx]]

        top_y = beams_y[0]
        best_logprob[b] = beams_lp[0]
        for t in range(n_valid):
            orig_q = int(perm_b[t].item())
            best_assign[b, orig_q] = top_y[t]
            best_probs[b, orig_q] = beams_step_p[t][0]

    return best_assign, best_probs, best_logprob
