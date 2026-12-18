"""Structured coordination heads (M1, M2, M3) operating on frozen decision hidden states."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically safe log-softmax over valid positions; all-masked rows return 0.0."""
    has_valid = mask.any(dim=dim, keepdim=True)
    safe_mask = torch.where(has_valid, mask, torch.ones_like(mask))
    masked_logits = logits.masked_fill(~safe_mask, NEG_INF)
    lsm = F.log_softmax(masked_logits, dim=dim)
    return torch.where(mask, lsm, torch.zeros_like(lsm))


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically safe softmax over valid positions; masked positions have exact 0.0 probability."""
    has_valid = mask.any(dim=dim, keepdim=True)
    safe_mask = torch.where(has_valid, mask, torch.ones_like(mask))
    masked_logits = logits.masked_fill(~safe_mask, NEG_INF)
    probs = F.softmax(masked_logits, dim=dim)
    return torch.where(mask, probs, torch.zeros_like(probs))


class SharedOptionBottleneck(nn.Module):
    """Probability-aware, permutation-equivariant projection of frozen (h_dec, h_opt, u) states."""

    def __init__(self, d_model: int, d_hidden: int = 256):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.w_opt = nn.Linear(d_model, d_hidden)
        self.w_dec = nn.Linear(d_model, d_hidden)
        self.w_u = nn.Linear(1, d_hidden)
        self.w_p = nn.Linear(1, d_hidden)
        self.norm_opt = nn.LayerNorm(d_hidden)
        self.w_pool = nn.Linear(2 * d_hidden, d_hidden)
        self.norm_q = nn.LayerNorm(d_hidden)

    def forward(
        self,
        unary_logits: torch.Tensor,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        option_mask: torch.Tensor,
        question_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (z_opt [B,Q,C,H], z_q [B,Q,H], base_probs [B,Q,C])."""
        opt_f = option_mask.float()
        q_f = question_mask.float()

        base_probs = masked_softmax(unary_logits, option_mask, dim=-1)
        # Never feed -1e9 pad values into linear layers
        u_clean = torch.where(option_mask, unary_logits, torch.zeros_like(unary_logits)).clamp(-20.0, 20.0)
        n_opts = opt_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        u_mean = (u_clean * opt_f).sum(dim=-1, keepdim=True) / n_opts
        u_centered = (u_clean - u_mean) * opt_f

        h_opt_clean = h_opt * opt_f.unsqueeze(-1)
        h_dec_clean = h_dec * q_f.unsqueeze(-1)

        z_opt = (
            self.w_opt(h_opt_clean)
            + self.w_dec(h_dec_clean).unsqueeze(2)
            + self.w_u(u_centered.unsqueeze(-1))
            + self.w_p(base_probs.unsqueeze(-1))
        )
        z_opt = self.norm_opt(z_opt) * opt_f.unsqueeze(-1)

        # Option-order-invariant pooling -> question summary
        z_prob = (base_probs.unsqueeze(-1) * z_opt).sum(dim=2)
        z_mean = z_opt.sum(dim=2) / n_opts
        z_q = self.norm_q(self.w_pool(torch.cat([z_prob, z_mean], dim=-1))) * q_f.unsqueeze(-1)
        return z_opt, z_q, base_probs


class CrossQuestionSetEncoder(nn.Module):
    """Permutation-equivariant bidirectional Transformer across parallel question slots."""

    def __init__(self, d_hidden: int = 256, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_hidden,
            nhead=n_heads,
            dim_feedforward=4 * d_hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)

    def forward(self, z_q: torch.Tensor, question_mask: torch.Tensor) -> torch.Tensor:
        has_any = question_mask.any(dim=1, keepdim=True)
        safe_mask = torch.where(has_any, question_mask, torch.ones_like(question_mask))
        out = self.encoder(z_q, src_key_padding_mask=~safe_mask)
        return out * question_mask.float().unsqueeze(-1)


def _zero_init_linear(in_dim: int, out_dim: int) -> nn.Linear:
    lin = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


class CrossQuestionSetHead(nn.Module):
    """M1: Order-invariant cross-question Set Transformer outputting refined factorized marginals."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.bottleneck = SharedOptionBottleneck(d_model, d_hidden)
        self.set_encoder = CrossQuestionSetEncoder(d_hidden, n_heads, n_layers, dropout)
        self.unary_mlp = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden),
            nn.GELU(),
            _zero_init_linear(d_hidden, 1),
        )

    def forward(
        self,
        unary_logits: torch.Tensor,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        option_mask: torch.Tensor,
        question_mask: torch.Tensor,
    ) -> torch.Tensor:
        z_opt, z_q, _ = self.bottleneck(unary_logits, h_dec, h_opt, option_mask, question_mask)
        z_q_ctx = self.set_encoder(z_q, question_mask)
        ctx_exp = z_q_ctx.unsqueeze(2).expand_as(z_opt)
        delta = self.unary_mlp(torch.cat([z_opt, ctx_exp], dim=-1)).squeeze(-1)
        has_siblings = (question_mask.sum(dim=1, keepdim=True) > 1).float().unsqueeze(-1)
        refined = unary_logits + delta * has_siblings * option_mask.float()
        return refined.masked_fill(~option_mask, NEG_INF)


class NeuralFactorCRFHead(nn.Module):
    """M2 (Primary): Order-invariant unary + symmetric low-rank bilinear pairwise energy head."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        pair_rank: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.pair_rank = pair_rank
        self.bottleneck = SharedOptionBottleneck(d_model, d_hidden)
        self.set_encoder = CrossQuestionSetEncoder(d_hidden, n_heads, n_layers, dropout)
        self.unary_mlp = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden),
            nn.GELU(),
            _zero_init_linear(d_hidden, 1),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pair_rank),
        )
        # Zero-initialized bilinear core: psi == 0 at step 0 AND dL/dA != 0 on step 1
        self.bilinear_a = nn.Parameter(torch.zeros(pair_rank, pair_rank))
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
        )

    def forward_potentials(
        self,
        unary_logits: torch.Tensor,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        option_mask: torch.Tensor,
        question_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (tilde_u [B,Q,C], symmetric psi [B,Q,Q,C,C], edge_gate g [B,Q,Q])."""
        bsz, q_max, _ = unary_logits.shape
        device = unary_logits.device
        opt_f = option_mask.float()

        z_opt, z_q, _ = self.bottleneck(unary_logits, h_dec, h_opt, option_mask, question_mask)
        z_q_ctx = self.set_encoder(z_q, question_mask)
        ctx_exp = z_q_ctx.unsqueeze(2).expand_as(z_opt)
        joint_opt = torch.cat([z_opt, ctx_exp], dim=-1)

        has_siblings = (question_mask.sum(dim=1, keepdim=True) > 1).float().unsqueeze(-1)
        delta_u = self.unary_mlp(joint_opt).squeeze(-1)
        tilde_u = (unary_logits + delta_u * has_siblings * opt_f).masked_fill(~option_mask, NEG_INF)

        # Symmetric low-rank bilinear pairwise potential psi[b, q, r, c, c']
        f = self.pair_mlp(joint_opt) * opt_f.unsqueeze(-1)  # [B, Q, C, R]
        sym_s = 0.5 * (self.bilinear_a + self.bilinear_a.transpose(0, 1))
        f_s = torch.einsum("bqcr,rs->bqcs", f, sym_s)
        raw_psi = torch.einsum("bqcs,brds->bqrcd", f_s, f) / math.sqrt(self.pair_rank)

        # Strictly symmetric edge gate g[b, q, r]
        zi = z_q_ctx.unsqueeze(2)
        zj = z_q_ctx.unsqueeze(1)
        edge_feat = torch.cat([zi * zj, torch.abs(zi - zj)], dim=-1)
        g = torch.sigmoid(self.edge_mlp(edge_feat).squeeze(-1))

        off_diag = ~torch.eye(q_max, dtype=torch.bool, device=device).unsqueeze(0)
        valid_q_pair = question_mask.unsqueeze(2) & question_mask.unsqueeze(1) & off_diag
        g = g * valid_q_pair.float()

        valid_opt_pair = (
            valid_q_pair.unsqueeze(-1).unsqueeze(-1)
            & option_mask.unsqueeze(2).unsqueeze(4)
            & option_mask.unsqueeze(1).unsqueeze(3)
        )
        psi = (g.unsqueeze(-1).unsqueeze(-1) * raw_psi) * valid_opt_pair.float()
        return tilde_u, psi, g


class LatentPointerARHead(nn.Module):
    """M3: Micro-autoregressive causal pointer Transformer over frozen question/option latents."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_hidden = d_hidden
        self.bottleneck = SharedOptionBottleneck(d_model, d_hidden)
        self.set_encoder = CrossQuestionSetEncoder(d_hidden, n_heads, n_layers, dropout)
        self.unary_mlp = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden),
            nn.GELU(),
            _zero_init_linear(d_hidden, 1),
        )
        self.bos_embed = nn.Parameter(torch.zeros(d_hidden))
        self.prev_opt_proj = nn.Linear(d_hidden, d_hidden)
        causal_layer = nn.TransformerEncoderLayer(
            d_model=d_hidden,
            nhead=n_heads,
            dim_feedforward=4 * d_hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.causal_decoder = nn.TransformerEncoder(
            causal_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.query_proj = _zero_init_linear(d_hidden, d_hidden)

    def encode_context(
        self,
        unary_logits: torch.Tensor,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        option_mask: torch.Tensor,
        question_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute shared (tilde_u, z_opt, z_q_ctx) once per request."""
        z_opt, z_q, _ = self.bottleneck(unary_logits, h_dec, h_opt, option_mask, question_mask)
        z_q_ctx = self.set_encoder(z_q, question_mask)
        ctx_exp = z_q_ctx.unsqueeze(2).expand_as(z_opt)
        has_siblings = (question_mask.sum(dim=1, keepdim=True) > 1).float().unsqueeze(-1)
        delta_u = self.unary_mlp(torch.cat([z_opt, ctx_exp], dim=-1)).squeeze(-1)
        tilde_u = (unary_logits + delta_u * has_siblings * option_mask.float()).masked_fill(~option_mask, NEG_INF)
        return tilde_u, z_opt, z_q_ctx

    def forward_teacher_forced(
        self,
        unary_logits: torch.Tensor,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        option_mask: torch.Tensor,
        question_mask: torch.Tensor,
        targets: torch.Tensor,
        perm: torch.Tensor | None = None,
        random_order: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Teacher-forced causal forward over question order `perm` (random over valid slots by default)."""
        bsz, q_max, c_max = unary_logits.shape
        device = unary_logits.device
        tilde_u, z_opt, z_q_ctx = self.encode_context(unary_logits, h_dec, h_opt, option_mask, question_mask)

        if perm is None:
            perm = torch.arange(q_max, device=device).unsqueeze(0).expand(bsz, -1).clone()
            if random_order:
                for b in range(bsz):
                    n_valid = int(question_mask[b].sum().item())
                    if n_valid > 1:
                        perm[b, :n_valid] = torch.randperm(n_valid, device=device)

        b_idx = torch.arange(bsz, device=device).unsqueeze(1)
        ord_u = tilde_u[b_idx, perm]
        ord_z_opt = z_opt[b_idx, perm]
        ord_z_q = z_q_ctx[b_idx, perm]
        ord_opt_mask = option_mask[b_idx, perm]
        ord_q_mask = question_mask[b_idx, perm]
        ord_targets = targets[b_idx, perm]

        # Gather selected target option embeddings for t-1 -> t conditioning
        safe_t = ord_targets.clamp(min=0, max=c_max - 1)
        chosen_opt = ord_z_opt.gather(
            2, safe_t.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, self.d_hidden)
        ).squeeze(2)

        prev_cond = torch.zeros_like(ord_z_q)
        prev_cond[:, 0] = self.bos_embed
        if q_max > 1:
            prev_cond[:, 1:] = self.prev_opt_proj(chosen_opt[:, :-1])

        seq_in = (ord_z_q + prev_cond) * ord_q_mask.float().unsqueeze(-1)
        causal_mask = torch.triu(torch.ones((q_max, q_max), dtype=torch.bool, device=device), diagonal=1)
        has_any = ord_q_mask.any(dim=1, keepdim=True)
        safe_pad = torch.where(has_any, ord_q_mask, torch.ones_like(ord_q_mask))
        dec_out = self.causal_decoder(seq_in, mask=causal_mask, src_key_padding_mask=~safe_pad)
        q_vec = self.query_proj(dec_out)

        pointer_delta = torch.einsum("bqh,bqch->bqc", q_vec, ord_z_opt) / math.sqrt(self.d_hidden)
        has_siblings = (ord_q_mask.sum(dim=1, keepdim=True) > 1).float().unsqueeze(-1)
        ord_logits = (ord_u + pointer_delta * has_siblings * ord_opt_mask.float()).masked_fill(~ord_opt_mask, NEG_INF)
        return {
            "ordered_logits": ord_logits,
            "ordered_targets": ord_targets,
            "ordered_option_mask": ord_opt_mask,
            "ordered_question_mask": ord_q_mask,
            "perm": perm,
        }

    def step_logits(
        self,
        step_idx: int,
        ord_u: torch.Tensor,
        ord_z_opt: torch.Tensor,
        ord_z_q: torch.Tensor,
        ord_opt_mask: torch.Tensor,
        prev_chosen_opt: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute conditional logits [N, C_max] for slot `step_idx` given chosen option embeddings `[N, step_idx, H]`."""
        n_batch = ord_u.shape[0]
        device = ord_u.device
        t_len = step_idx + 1
        prev_cond = torch.zeros((n_batch, t_len, self.d_hidden), device=device, dtype=ord_z_q.dtype)
        prev_cond[:, 0] = self.bos_embed
        if step_idx > 0 and prev_chosen_opt is not None:
            prev_cond[:, 1:] = self.prev_opt_proj(prev_chosen_opt)
        seq_in = ord_z_q[:, :t_len] + prev_cond
        causal_mask = torch.triu(torch.ones((t_len, t_len), dtype=torch.bool, device=device), diagonal=1)
        dec_out = self.causal_decoder(seq_in, mask=causal_mask)
        q_vec = self.query_proj(dec_out[:, step_idx])
        delta = torch.einsum("nh,nch->nc", q_vec, ord_z_opt[:, step_idx]) / math.sqrt(self.d_hidden)
        logits = ord_u[:, step_idx] + delta * ord_opt_mask[:, step_idx].float()
        return logits.masked_fill(~ord_opt_mask[:, step_idx], NEG_INF)
