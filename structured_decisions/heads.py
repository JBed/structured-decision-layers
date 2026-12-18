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
        # Exact zero bilinear core: step-0 psi == 0 AND dL/dA != 0 on step 1
        self.bilinear_a = nn.Parameter(torch.zeros(pair_rank, pair_rank))
        edge_out = nn.Linear(d_hidden // 2, 1)
        nn.init.constant_(edge_out.bias, 0.0)
        self.edge_mlp = nn.Sequential(
            nn.LayerNorm(2 * d_hidden),
            nn.Linear(2 * d_hidden, d_hidden // 2),
            nn.GELU(),
            edge_out,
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
        # Centering f across valid options per question enforces exact zero-mean double-centering on psi in O(Q*C*R)
        f_raw = self.pair_mlp(joint_opt) * opt_f.unsqueeze(-1)  # [B, Q, C, R]
        n_opts = opt_f.sum(dim=2, keepdim=True).clamp(min=1.0).unsqueeze(-1)  # [B, Q, 1, 1]
        f_mean = f_raw.sum(dim=2, keepdim=True) / n_opts
        f = (f_raw - f_mean) * opt_f.unsqueeze(-1)
        sym_s = 0.5 * (self.bilinear_a + self.bilinear_a.transpose(0, 1))
        f_s = torch.einsum("bqcr,rs->bqcs", f, sym_s)
        raw_psi = torch.einsum("bqcs,brds->bqrcd", f_s, f) / math.sqrt(self.pair_rank)

        # Strictly symmetric bounded-logit edge gate g[b, q, r] (cannot saturate into dead sigmoid)
        zi = z_q_ctx.unsqueeze(2)
        zj = z_q_ctx.unsqueeze(1)
        edge_feat = torch.cat([zi * zj, torch.abs(zi - zj)], dim=-1)
        edge_logit = 3.5 * torch.tanh(self.edge_mlp(edge_feat).squeeze(-1) / 3.5)
        g = torch.sigmoid(edge_logit)

        off_diag = ~torch.eye(q_max, dtype=torch.bool, device=device).unsqueeze(0)
        valid_q_pair = question_mask.unsqueeze(2) & question_mask.unsqueeze(1) & off_diag
        g = g * valid_q_pair.float()

        valid_opt_pair = (
            valid_q_pair.unsqueeze(-1).unsqueeze(-1)
            & option_mask.unsqueeze(2).unsqueeze(4)
            & option_mask.unsqueeze(1).unsqueeze(3)
        )
        valid_opt_pair_f = valid_opt_pair.float()
        # Per-edge scalar RMS cap preserves exact double-centering & breaks g*raw_psi scale loophole
        raw_psi = raw_psi * valid_opt_pair_f
        cnt = valid_opt_pair_f.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
        rms = torch.sqrt((raw_psi.pow(2) * valid_opt_pair_f).sum(dim=(-2, -1), keepdim=True) / cnt + 1e-6)
        psi_max = 5.0
        bounded_raw = raw_psi * (psi_max / (psi_max + rms))
        psi = (g.unsqueeze(-1).unsqueeze(-1) * bounded_raw) * valid_opt_pair_f
        return tilde_u, psi, g


class MixtureOfWorldsHead(nn.Module):
    """M2b: Option-Level Slot Attention + Mixture of Factorized Worlds.

    Models P(y_1..y_Q | x) = sum_{m=1}^M pi_m(x) prod_{q=1}^Q P(y_q | m, x).
    Strictly question- and option-order equivariant, O(M * Q * C) linear scaling,
    exact tractable joint NLL, exact closed-form marginals, and native k-way gate expressivity.
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        n_worlds: int = 8,
        slot_iters: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_hidden = d_hidden
        self.n_worlds = n_worlds
        self.slot_iters = slot_iters

        self.bottleneck = SharedOptionBottleneck(d_model, d_hidden)
        self.set_encoder = CrossQuestionSetEncoder(d_hidden, n_heads, n_layers, dropout)
        self.opt_fuse = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden),
            nn.GELU(),
            nn.LayerNorm(d_hidden),
        )
        self.unary_mlp = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden),
            nn.GELU(),
            _zero_init_linear(d_hidden, 1),
        )

        # Orthogonal world queries scaled to unit per-coordinate std so Slot Attention preserves mode diversity
        self.world_queries = nn.Parameter(torch.empty(n_worlds, d_hidden))
        nn.init.orthogonal_(self.world_queries, gain=math.sqrt(d_hidden))

        self.slot_norm = nn.LayerNorm(d_hidden)
        self.slot_q = nn.Linear(d_hidden, d_hidden, bias=False)
        self.slot_k = nn.Linear(d_hidden, d_hidden, bias=False)
        self.slot_v = nn.Linear(d_hidden, d_hidden, bias=False)
        self.pooled_norm = nn.LayerNorm(d_hidden)
        self.slot_gru = nn.GRUCell(d_hidden, d_hidden)
        self.slot_update_norm = nn.LayerNorm(d_hidden)
        self.slot_mlp = nn.Sequential(
            nn.Linear(d_hidden, 2 * d_hidden),
            nn.GELU(),
            nn.Linear(2 * d_hidden, d_hidden),
        )
        self.world_out_norm = nn.LayerNorm(d_hidden)

        self.pi_head = nn.Sequential(
            nn.LayerNorm(2 * d_hidden),
            nn.Linear(2 * d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
        )
        self.world_opt_proj = nn.Linear(d_hidden, d_hidden)
        nn.init.xavier_uniform_(self.world_opt_proj.weight)
        nn.init.zeros_(self.world_opt_proj.bias)
        self.opt_world_proj = nn.Linear(d_hidden, d_hidden)
        self.world_scale_logit = nn.Parameter(torch.zeros(()))

    def forward_mixture_full(
        self,
        unary_logits: torch.Tensor,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        option_mask: torch.Tensor,
        question_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (log_pi [B, M], world_log_probs [B, M, Q, C], exact_marginals [B, Q, C], world_delta [B, M, Q, C])."""
        bsz, q_max, c_max = unary_logits.shape
        opt_f = option_mask.float()
        q_f = question_mask.float()

        z_opt, z_q, _ = self.bottleneck(unary_logits, h_dec, h_opt, option_mask, question_mask)
        z_q_ctx = self.set_encoder(z_q, question_mask)
        ctx_exp = z_q_ctx.unsqueeze(2).expand_as(z_opt)
        joint_opt = torch.cat([z_opt, ctx_exp], dim=-1)

        has_siblings_u = (question_mask.sum(dim=1, keepdim=True) > 1).float().unsqueeze(-1)
        tilde_u = (unary_logits + self.unary_mlp(joint_opt).squeeze(-1) * has_siblings_u * opt_f).masked_fill(
            ~option_mask, NEG_INF
        )
        opt_ctx = self.opt_fuse(joint_opt) * opt_f.unsqueeze(-1)  # [B, Q, C, H]

        # Option-Level Competitive Slot Attention with GRU slot update
        opt_flat = opt_ctx.reshape(bsz, q_max * c_max, self.d_hidden)
        flat_mask = option_mask.reshape(bsz, q_max * c_max)
        k_opt = self.slot_k(opt_flat)
        v_opt = self.slot_v(opt_flat)

        slots = self.world_queries.unsqueeze(0).expand(bsz, -1, -1)
        scale = 1.0 / math.sqrt(self.d_hidden)
        for _ in range(self.slot_iters):
            q_s = self.slot_q(self.slot_norm(slots))
            attn_logits = torch.einsum("bmh,bnh->bmn", q_s, k_opt) * scale
            attn_logits = attn_logits.masked_fill(~flat_mask.unsqueeze(1), NEG_INF)
            # Competitive softmax across slots (dim=1)
            attn = F.softmax(attn_logits, dim=1) * flat_mask.unsqueeze(1).float()
            attn_w = attn / (attn.sum(dim=-1, keepdim=True) + 1e-6)
            pooled = torch.einsum("bmn,bnh->bmh", attn_w, v_opt)
            pooled_n = self.pooled_norm(pooled)
            slots = self.slot_gru(
                pooled_n.reshape(bsz * self.n_worlds, self.d_hidden),
                slots.reshape(bsz * self.n_worlds, self.d_hidden),
            ).reshape(bsz, self.n_worlds, self.d_hidden)
            slots = slots + self.slot_mlp(self.slot_update_norm(slots))

        slots_n = self.world_out_norm(slots)
        ctx_global = (z_q_ctx * q_f.unsqueeze(-1)).sum(dim=1) / q_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        ctx_exp_m = ctx_global.unsqueeze(1).expand_as(slots_n)
        log_pi = F.log_softmax(self.pi_head(torch.cat([slots_n, ctx_exp_m], dim=-1)).squeeze(-1), dim=-1)  # [B, M]

        # Cosine-normalized, bounded world modulation for OOD calibration
        slot_p = F.normalize(self.world_opt_proj(slots_n), dim=-1, eps=1e-6)  # [B, M, H]
        opt_k = F.normalize(self.opt_world_proj(opt_ctx), dim=-1, eps=1e-6)   # [B, Q, C, H]
        world_scale = 6.0 * torch.sigmoid(self.world_scale_logit)

        has_siblings_m = (question_mask.sum(dim=1) > 1).float().view(bsz, 1, 1, 1)
        opt_mask_m = option_mask.unsqueeze(1).expand(-1, self.n_worlds, -1, -1)
        world_delta = torch.einsum("bmh,bqch->bmqc", slot_p, opt_k) * world_scale * has_siblings_m * opt_mask_m.float()
        world_logits = tilde_u.unsqueeze(1) + world_delta
        world_log_probs = masked_log_softmax(world_logits, opt_mask_m, dim=-1)

        pi = torch.exp(log_pi)
        world_probs = torch.where(opt_mask_m, torch.exp(world_log_probs), torch.zeros_like(world_log_probs))
        marg_probs = torch.einsum("bm,bmqc->bqc", pi, world_probs)
        return log_pi, world_log_probs, marg_probs, world_delta

    def forward_mixture(
        self,
        unary_logits: torch.Tensor,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        option_mask: torch.Tensor,
        question_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (log_pi [B, M], world_log_probs [B, M, Q, C], exact_marginals [B, Q, C])."""
        log_pi, world_log_probs, marg_probs, _ = self.forward_mixture_full(
            unary_logits, h_dec, h_opt, option_mask, question_mask
        )
        return log_pi, world_log_probs, marg_probs


class CausalTransformerBlock(nn.Module):
    """Pre-norm causal Transformer block supporting incremental KV-cache decoding."""

    def __init__(self, d_hidden: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.d_hidden = d_hidden
        self.n_heads = n_heads
        self.head_dim = d_hidden // n_heads
        self.norm1 = nn.LayerNorm(d_hidden)
        self.q_proj = nn.Linear(d_hidden, d_hidden)
        self.k_proj = nn.Linear(d_hidden, d_hidden)
        self.v_proj = nn.Linear(d_hidden, d_hidden)
        self.out_proj = nn.Linear(d_hidden, d_hidden)
        self.norm2 = nn.LayerNorm(d_hidden)
        self.ffn = nn.Sequential(
            nn.Linear(d_hidden, 4 * d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_hidden, d_hidden),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, t_len, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if causal_mask is not None:
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), NEG_INF)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), NEG_INF)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, t_len, self.d_hidden)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x, present_kv


class LatentPointerARHead(nn.Module):
    """M3: Micro-autoregressive causal pointer Transformer with incremental KV-cache decoding."""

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
        self.causal_blocks = nn.ModuleList(
            [CausalTransformerBlock(d_hidden, n_heads, dropout) for _ in range(n_layers)]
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

        safe_t = ord_targets.clamp(min=0, max=c_max - 1)
        chosen_opt = ord_z_opt.gather(
            2, safe_t.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, self.d_hidden)
        ).squeeze(2)

        prev_cond = torch.zeros_like(ord_z_q)
        prev_cond[:, 0] = self.bos_embed
        if q_max > 1:
            prev_cond[:, 1:] = self.prev_opt_proj(chosen_opt[:, :-1])

        h = (ord_z_q + prev_cond) * ord_q_mask.float().unsqueeze(-1)
        causal_mask = torch.triu(torch.ones((q_max, q_max), dtype=torch.bool, device=device), diagonal=1)
        has_any = ord_q_mask.any(dim=1, keepdim=True)
        safe_pad = torch.where(has_any, ord_q_mask, torch.ones_like(ord_q_mask))
        for blk in self.causal_blocks:
            h, _ = blk(h, causal_mask=causal_mask, key_padding_mask=~safe_pad)
        q_vec = self.query_proj(h)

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

    def step_logits_cached(
        self,
        step_idx: int,
        slot_u: torch.Tensor,
        slot_z_opt: torch.Tensor,
        slot_z_q: torch.Tensor,
        slot_opt_mask: torch.Tensor,
        prev_chosen_opt: torch.Tensor | None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None,
        has_siblings: bool = True,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Incremental KV-cached step for slot `step_idx` ([N, 1, H] -> [N, C], next_kvs)."""
        if step_idx == 0 or prev_chosen_opt is None:
            cond = self.bos_embed.view(1, 1, self.d_hidden).expand(slot_z_q.shape[0], 1, -1)
        else:
            cond = self.prev_opt_proj(prev_chosen_opt).unsqueeze(1)
        h = slot_z_q.unsqueeze(1) + cond
        next_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.causal_blocks):
            pkv = past_kvs[idx] if past_kvs is not None else None
            h, present = blk(h, past_kv=pkv)
            next_kvs.append(present)
        q_vec = self.query_proj(h.squeeze(1))
        delta = torch.einsum("nh,nch->nc", q_vec, slot_z_opt) / math.sqrt(self.d_hidden)
        if not has_siblings:
            delta = torch.zeros_like(delta)
        logits = (slot_u + delta * slot_opt_mask.float()).masked_fill(~slot_opt_mask, NEG_INF)
        return logits, next_kvs
