"""Training loops for M1, M2, and M3 structured coordination heads on cached frozen features."""

from __future__ import annotations

import copy
from typing import Any, Literal

import torch
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .heads import CrossQuestionSetHead, LatentPointerARHead, MixtureOfWorldsHead, NeuralFactorCRFHead
from .losses import m1_loss, m2_composite_loss, m2b_mixture_loss, m3_pointer_loss


def build_head(
    head_type: Literal["M1", "M2", "M2b", "M3"],
    d_model: int,
    cfg: ExperimentConfig,
) -> torch.nn.Module:
    """Instantiate one of the four structured coordination heads."""
    if head_type == "M1":
        return CrossQuestionSetHead(
            d_model=d_model,
            d_hidden=cfg.d_hidden,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
        )
    if head_type == "M2":
        return NeuralFactorCRFHead(
            d_model=d_model,
            d_hidden=cfg.d_hidden,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            pair_rank=cfg.pair_rank,
            dropout=cfg.dropout,
        )
    if head_type == "M2b":
        return MixtureOfWorldsHead(
            d_model=d_model,
            d_hidden=cfg.d_hidden,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            n_worlds=cfg.n_worlds,
            slot_iters=cfg.slot_iters,
            dropout=cfg.dropout,
        )
    if head_type == "M3":
        return LatentPointerARHead(
            d_model=d_model,
            d_hidden=cfg.d_hidden,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
        )
    raise ValueError(f"Unknown head_type={head_type!r}. Expected 'M1', 'M2', 'M2b', or 'M3'.")


def _to_device(batch: dict[str, Any], device: str | torch.device) -> dict[str, Any]:
    out = dict(batch)
    for k in ("unary_logits", "h_dec", "h_opt", "option_mask", "question_mask", "labels"):
        out[k] = batch[k].to(device)
    return out


def train_head(
    head_type: Literal["M1", "M2", "M2b", "M3"],
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    cfg: ExperimentConfig,
    d_model: int,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, dict[str, list[float]]]:
    """Train a lightweight structured head on cached frozen representations."""
    model = build_head(head_type, d_model=d_model, cfg=cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _epoch in range(cfg.epochs):
        model.train()
        tr_sum = 0.0
        tr_n = 0
        for raw_batch in train_loader:
            b = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            if head_type == "M1":
                refined = model(b["unary_logits"], b["h_dec"], b["h_opt"], b["option_mask"], b["question_mask"])
                loss, _ = m1_loss(refined, b["labels"], b["option_mask"], b["question_mask"], lambda_cal=cfg.lambda_cal)
            elif head_type == "M2":
                tilde_u, psi, g = model.forward_potentials(
                    b["unary_logits"], b["h_dec"], b["h_opt"], b["option_mask"], b["question_mask"]
                )
                loss, _ = m2_composite_loss(
                    tilde_u,
                    psi,
                    g,
                    b["labels"],
                    b["option_mask"],
                    b["question_mask"],
                    lambda_margin=cfg.lambda_margin,
                    lambda_cal=cfg.lambda_cal,
                    lambda_sparse=cfg.lambda_sparse,
                    lambda_psi_l2=cfg.lambda_psi_l2,
                    bp_iters=min(4, cfg.bp_iters),
                )
            elif head_type == "M2b":
                log_pi, wlp, marg, world_delta = model.forward_mixture_full(
                    b["unary_logits"], b["h_dec"], b["h_opt"], b["option_mask"], b["question_mask"]
                )
                loss, _ = m2b_mixture_loss(
                    log_pi,
                    wlp,
                    marg,
                    b["labels"],
                    b["option_mask"],
                    b["question_mask"],
                    lambda_cal=cfg.lambda_cal,
                    lambda_wta=cfg.lambda_wta,
                    world_delta=world_delta,
                    lambda_delta_l2=cfg.lambda_delta_l2,
                )
            else:
                tf = model.forward_teacher_forced(
                    b["unary_logits"],
                    b["h_dec"],
                    b["h_opt"],
                    b["option_mask"],
                    b["question_mask"],
                    b["labels"],
                    random_order=True,
                )
                loss, _ = m3_pointer_loss(
                    tf["ordered_logits"],
                    tf["ordered_targets"],
                    tf["ordered_option_mask"],
                    tf["ordered_question_mask"],
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            tr_sum += float(loss.item())
            tr_n += 1
        scheduler.step()
        history["train_loss"].append(tr_sum / max(1, tr_n))

        if val_loader is not None:
            model.eval()
            va_sum = 0.0
            va_n = 0
            with torch.no_grad():
                for raw_batch in val_loader:
                    b = _to_device(raw_batch, device)
                    if head_type == "M1":
                        refined = model(b["unary_logits"], b["h_dec"], b["h_opt"], b["option_mask"], b["question_mask"])
                        vloss, _ = m1_loss(refined, b["labels"], b["option_mask"], b["question_mask"], lambda_cal=cfg.lambda_cal)
                    elif head_type == "M2":
                        tilde_u, psi, g = model.forward_potentials(
                            b["unary_logits"], b["h_dec"], b["h_opt"], b["option_mask"], b["question_mask"]
                        )
                        vloss, _ = m2_composite_loss(
                            tilde_u,
                            psi,
                            g,
                            b["labels"],
                            b["option_mask"],
                            b["question_mask"],
                            lambda_margin=cfg.lambda_margin,
                            lambda_cal=cfg.lambda_cal,
                            lambda_sparse=cfg.lambda_sparse,
                            lambda_psi_l2=cfg.lambda_psi_l2,
                            bp_iters=min(4, cfg.bp_iters),
                        )
                    elif head_type == "M2b":
                        log_pi, wlp, marg, world_delta = model.forward_mixture_full(
                            b["unary_logits"], b["h_dec"], b["h_opt"], b["option_mask"], b["question_mask"]
                        )
                        vloss, _ = m2b_mixture_loss(
                            log_pi,
                            wlp,
                            marg,
                            b["labels"],
                            b["option_mask"],
                            b["question_mask"],
                            lambda_cal=cfg.lambda_cal,
                            lambda_wta=cfg.lambda_wta,
                            world_delta=world_delta,
                            lambda_delta_l2=cfg.lambda_delta_l2,
                        )
                    else:
                        tf = model.forward_teacher_forced(
                            b["unary_logits"],
                            b["h_dec"],
                            b["h_opt"],
                            b["option_mask"],
                            b["question_mask"],
                            b["labels"],
                            random_order=False,
                        )
                        vloss, _ = m3_pointer_loss(
                            tf["ordered_logits"],
                            tf["ordered_targets"],
                            tf["ordered_option_mask"],
                            tf["ordered_question_mask"],
                        )
                    va_sum += float(vloss.item())
                    va_n += 1
            val_mean = va_sum / max(1, va_n)
            history["val_loss"].append(val_mean)
            if val_mean < best_val:
                best_val = val_mean
                best_state = copy.deepcopy(model.state_dict())
        else:
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, history
