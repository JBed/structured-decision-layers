"""Evaluation metrics, paired bootstrap 95% CIs, permutation invariance, and latency scaling."""

from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .baselines import predict_b0_independent, predict_b1_oracle_ilp
from .config import ExperimentConfig
from .heads import NEG_INF, masked_log_softmax, masked_softmax
from .inference import (
    exact_joint_inference,
    latent_beam_decode,
    mixture_exact_candidate_decode,
    parallel_max_product_icm,
)
from .schemas import (
    build_hard_pairwise_mask,
    check_hard_constraints,
    compute_soft_coherence_gap,
    permute_constraints,
)

PredictFn = Callable[[dict[str, Any]], tuple[torch.Tensor, torch.Tensor]]


def make_predictor(
    method: str,
    model: torch.nn.Module | None,
    cfg: ExperimentConfig,
    device: str | torch.device = "cpu",
    temperature: float = 1.0,
    use_hard_mask: bool = False,
) -> PredictFn:
    """Create a unified batch predictor returning (assignments [B, Q], probs [B, Q, C])."""

    @torch.no_grad()
    def _predict(batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        if method == "B0":
            return predict_b0_independent(batch, temperature=temperature)
        if method == "B1":
            return predict_b1_oracle_ilp(batch, temperature=temperature)

        assert model is not None, f"Model required for method={method!r}"
        model.eval()
        u = batch["unary_logits"].to(device)
        hd = batch["h_dec"].to(device)
        ho = batch["h_opt"].to(device)
        om = batch["option_mask"].to(device)
        qm = batch["question_mask"].to(device)

        if method == "M1":
            refined = model(u, hd, ho, om, qm)
            probs = masked_softmax(refined, om, dim=-1)
            assign = refined.masked_fill(~om, NEG_INF).argmax(dim=-1)
            assign = torch.where(qm, assign, torch.zeros_like(assign))
            return assign.cpu(), probs.cpu()

        if method in ("M2", "M2+HardMask"):
            tilde_u, psi, _ = model.forward_potentials(u, hd, ho, om, qm)
            hard_mask = None
            if use_hard_mask or method == "M2+HardMask":
                bsz, q_max, c_max = u.shape
                hm = np.ones((bsz, q_max, q_max, c_max, c_max), dtype=bool)
                for b in range(bsz):
                    qs = batch["questions"][b]
                    cons = batch["constraints"][b]
                    sub = build_hard_pairwise_mask(qs, cons, c_max)
                    hm[b, : len(qs), : len(qs)] = sub
                hard_mask = torch.as_tensor(hm, dtype=torch.bool, device=device)
            assign, probs, _ = parallel_max_product_icm(
                tilde_u,
                psi,
                om,
                qm,
                n_seeds=cfg.icm_seeds,
                n_sweeps=cfg.icm_sweeps,
                bp_iters=cfg.bp_iters,
                bp_damping=cfg.bp_damping,
                hard_pair_mask=hard_mask,
                exact_threshold=cfg.exact_threshold,
            )
            return assign.cpu(), probs.cpu()

        if method == "M2b":
            log_pi, wlp, marg = model.forward_mixture(u, hd, ho, om, qm)
            assign, probs, _, _ = mixture_exact_candidate_decode(log_pi, wlp, marg, om, qm)
            return assign.cpu(), probs.cpu()

        if method == "M3":
            assign, probs, _ = latent_beam_decode(
                model, u, hd, ho, om, qm, beam_size=cfg.ar_beam_size
            )
            return assign.cpu(), probs.cpu()

        raise ValueError(f"Unknown method: {method!r}")

    return _predict


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> tuple[float, dict[str, list[float]]]:
    """10-bin Expected Calibration Error plus reliability-curve bin statistics."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_conf: list[float] = []
    bin_acc: list[float] = []
    bin_count: list[int] = []
    n = max(1, len(confidences))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (confidences >= lo) & (confidences <= hi if i == n_bins - 1 else confidences < hi)
        cnt = int(in_bin.sum())
        bin_count.append(cnt)
        if cnt > 0:
            c_mean = float(confidences[in_bin].mean())
            a_mean = float(correct[in_bin].mean())
            ece += (cnt / n) * abs(a_mean - c_mean)
            bin_conf.append(c_mean)
            bin_acc.append(a_mean)
        else:
            bin_conf.append(float(0.5 * (lo + hi)))
            bin_acc.append(float("nan"))
    return float(ece), {"bin_conf": bin_conf, "bin_acc": bin_acc, "bin_count": bin_count}


def paired_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(vals_a - vals_b)."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"mean_diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_lo": float(np.percentile(boot_means, 2.5)),
        "ci_hi": float(np.percentile(boot_means, 97.5)),
    }


def _permute_batch(batch: dict[str, Any], perm: list[int]) -> dict[str, Any]:
    """Permute the first `len(perm)` valid questions in a single-example batch."""
    p_t = torch.tensor(perm, dtype=torch.long)
    out = dict(batch)
    q_max = batch["unary_logits"].shape[1]
    full_p = torch.arange(q_max, dtype=torch.long)
    full_p[: len(perm)] = p_t
    out["unary_logits"] = batch["unary_logits"][:, full_p]
    out["h_dec"] = batch["h_dec"][:, full_p]
    out["h_opt"] = batch["h_opt"][:, full_p]
    out["option_mask"] = batch["option_mask"][:, full_p]
    out["question_mask"] = batch["question_mask"][:, full_p]
    out["labels"] = batch["labels"][:, full_p]
    out["questions"] = [tuple(batch["questions"][0][i] for i in perm)]
    out["option_counts"] = [[batch["option_counts"][0][i] for i in perm]]
    out["constraints"] = [permute_constraints(batch["constraints"][0], perm)]
    return out


def evaluate_method(
    name: str,
    predict_fn: PredictFn,
    batches: Sequence[dict[str, Any]],
    n_bootstrap: int = 1000,
    seed: int = 42,
    b0_per_example: dict[str, np.ndarray] | None = None,
    n_perm_eval: int = 0,
) -> dict[str, Any]:
    """Evaluate a predictor on a list of collated batches across all research metrics."""
    joint_ems: list[float] = []
    hard_cvrs: list[float] = []
    soft_gaps: list[float] = []
    valid_hits: list[float] = []
    valid_masses: list[float] = []
    marg_accs: list[float] = []
    briers: list[float] = []
    all_conf: list[float] = []
    all_corr: list[float] = []

    for batch in batches:
        assign, probs = predict_fn(batch)
        assign_np = assign.detach().cpu().numpy()
        probs_np = probs.detach().cpu().numpy()
        labels_np = batch["labels"].detach().cpu().numpy()
        qm_np = batch["question_mask"].detach().cpu().numpy()

        for b in range(assign_np.shape[0]):
            n_q = int(qm_np[b].sum())
            y_hat = [int(assign_np[b, q]) for q in range(n_q)]
            y_true = [int(labels_np[b, q]) for q in range(n_q)]
            p_list = [probs_np[b, q, : batch["option_counts"][b][q]] for q in range(n_q)]

            joint_ems.append(float(y_hat == y_true))
            ok, _, _ = check_hard_constraints(y_hat, batch["constraints"][b])
            hard_cvrs.append(float(not ok))
            soft_gaps.append(compute_soft_coherence_gap(p_list, batch["constraints"][b]))

            vwp = batch["valid_world_posteriors"][b]
            if vwp is not None:
                world_map = {tuple(w): float(pw) for w, pw in vwp}
                valid_hits.append(float(tuple(y_hat) in world_map))
                valid_masses.append(world_map.get(tuple(y_hat), 0.0))

            for q in range(n_q):
                pq = p_list[q]
                yt = y_true[q]
                yh = y_hat[q]
                marg_accs.append(float(yh == yt))
                oh = np.zeros_like(pq)
                oh[yt] = 1.0
                briers.append(float(np.sum((pq - oh) ** 2)))
                pred_m = int(np.argmax(pq))
                all_conf.append(float(pq[pred_m]))
                all_corr.append(float(pred_m == yt))

    ece, reliability = compute_ece(np.asarray(all_conf), np.asarray(all_corr))
    per_ex = {
        "joint_em": np.asarray(joint_ems, dtype=np.float64),
        "hard_cvr": np.asarray(hard_cvrs, dtype=np.float64),
        "soft_gap": np.asarray(soft_gaps, dtype=np.float64),
    }

    # Optional permutation invariance check on first example
    perm_flip = 0.0
    perm_l1 = 0.0
    if n_perm_eval > 0 and batches:
        rng = np.random.default_rng(seed + 17)
        b0_ex = {
            k: (v[:1] if isinstance(v, torch.Tensor) else [v[0]])
            for k, v in batches[0].items()
        }
        n_q = int(b0_ex["question_mask"][0].sum().item())
        if n_q > 1:
            base_a, base_p = predict_fn(b0_ex)
            flips, l1s = [], []
            for _ in range(n_perm_eval):
                perm = rng.permutation(n_q).tolist()
                inv = [0] * n_q
                for i, p_i in enumerate(perm):
                    inv[p_i] = i
                pa, pp = predict_fn(_permute_batch(b0_ex, perm))
                inv_t = torch.tensor(inv, dtype=torch.long)
                flips.append(float((pa[0, inv_t] != base_a[0, :n_q]).float().mean().item()))
                l1s.append(float((pp[0, inv_t] - base_p[0, :n_q]).abs().mean().item()))
            perm_flip = float(np.mean(flips))
            perm_l1 = float(np.mean(l1s))

    result: dict[str, Any] = {
        "method": name,
        "n_bundles": len(joint_ems),
        "joint_em": float(np.mean(joint_ems)) if joint_ems else 0.0,
        "hard_cvr": float(np.mean(hard_cvrs)) if hard_cvrs else 0.0,
        "soft_coherence_gap": float(np.mean(soft_gaps)) if soft_gaps else 0.0,
        "marginal_acc": float(np.mean(marg_accs)) if marg_accs else 0.0,
        "brier": float(np.mean(briers)) if briers else 0.0,
        "ece": ece,
        "reliability": reliability,
        "perm_flip_rate": perm_flip,
        "perm_l1_drift": perm_l1,
        "per_example": {k: v.tolist() for k, v in per_ex.items()},
    }
    if valid_hits:
        result["valid_world_hit"] = float(np.mean(valid_hits))
        result["valid_world_mass"] = float(np.mean(valid_masses))

    if b0_per_example is not None:
        result["vs_b0_ci"] = {
            "joint_em": paired_bootstrap_ci(per_ex["joint_em"], b0_per_example["joint_em"], n_bootstrap, seed),
            "hard_cvr": paired_bootstrap_ci(per_ex["hard_cvr"], b0_per_example["hard_cvr"], n_bootstrap, seed),
        }
    return result


@torch.no_grad()
def evaluate_exact_joint_distribution(
    method: str,
    model: torch.nn.Module | None,
    batches: Sequence[dict[str, Any]],
    device: str | torch.device = "cpu",
    max_states: int = 1024,
) -> dict[str, float]:
    """Compute exact joint KL D_KL(P* || P_theta), joint NLL, and total valid-world mass.

    Evaluates every bundle with `valid_world_posteriors` whose joint state space
    satisfies `prod(option_counts) <= max_states`.
    """
    if model is not None:
        model.eval()

    kls: list[float] = []
    nlls: list[float] = []
    valid_masses: list[float] = []

    for batch in batches:
        u = batch["unary_logits"].to(device)
        hd = batch["h_dec"].to(device)
        ho = batch["h_opt"].to(device)
        om = batch["option_mask"].to(device)
        qm = batch["question_mask"].to(device)
        bsz, q_max, _ = u.shape

        if method == "B0":
            b0_lp = masked_log_softmax(u, om, dim=-1)
        elif method == "M1":
            assert model is not None
            m1_lp = masked_log_softmax(model(u, hd, ho, om, qm), om, dim=-1)
        elif method == "M2":
            assert model is not None
            tu_m2, psi_m2, _ = model.forward_potentials(u, hd, ho, om, qm)
        elif method == "M2b":
            assert model is not None
            log_pi_m2b, wlp_m2b, _ = model.forward_mixture(u, hd, ho, om, qm)
        elif method == "M3":
            assert model is not None
        else:
            raise ValueError(f"Unsupported method for exact joint evaluation: {method!r}")

        for b in range(bsz):
            vwp = batch["valid_world_posteriors"][b]
            if vwp is None:
                continue
            opt_counts = batch["option_counts"][b]
            n_q = len(opt_counts)
            n_states = math.prod(opt_counts)
            if n_states > max_states:
                continue

            combos = list(itertools.product(*[range(c) for c in opt_counts]))
            if method == "B0":
                all_y = torch.tensor(combos, dtype=torch.long, device=device)  # [N, Q]
                lp_states = torch.zeros(n_states, dtype=u.dtype, device=device)
                for q in range(n_q):
                    lp_states = lp_states + b0_lp[b, q, all_y[:, q]]
                p_theta = torch.exp(lp_states).detach().cpu().numpy()
            elif method == "M1":
                all_y = torch.tensor(combos, dtype=torch.long, device=device)
                lp_states = torch.zeros(n_states, dtype=u.dtype, device=device)
                for q in range(n_q):
                    lp_states = lp_states + m1_lp[b, q, all_y[:, q]]
                p_theta = torch.exp(lp_states).detach().cpu().numpy()
            elif method == "M2":
                ex = exact_joint_inference(tu_m2[b], psi_m2[b], om[b], qm[b])
                combos = ex["combos"]
                p_theta = ex["state_probs"].detach().cpu().numpy()
            elif method == "M2b":
                all_y = torch.tensor(combos, dtype=torch.long, device=device)  # [N, Q]
                n_worlds = log_pi_m2b.shape[1]
                world_lp_states = torch.zeros((n_states, n_worlds), dtype=u.dtype, device=device)
                for q in range(n_q):
                    # wlp_m2b[b, :, q, :] is [M, C]; gather all_y[:, q] -> [N, M]
                    world_lp_states = world_lp_states + wlp_m2b[b, :, q, :][:, all_y[:, q]].transpose(0, 1)
                joint_lp = torch.logsumexp(log_pi_m2b[b].unsqueeze(0) + world_lp_states, dim=-1)
                p_theta = torch.exp(joint_lp).detach().cpu().numpy()
            else:  # M3
                all_y_pad = torch.zeros((n_states, q_max), dtype=torch.long, device=device)
                all_y_pad[:, :n_q] = torch.tensor(combos, dtype=torch.long, device=device)
                tf = model.forward_teacher_forced(
                    u[b : b + 1].expand(n_states, -1, -1),
                    hd[b : b + 1].expand(n_states, -1, -1),
                    ho[b : b + 1].expand(n_states, -1, -1, -1),
                    om[b : b + 1].expand(n_states, -1, -1),
                    qm[b : b + 1].expand(n_states, -1),
                    all_y_pad,
                    random_order=False,
                )
                ord_lp = masked_log_softmax(tf["ordered_logits"], tf["ordered_option_mask"], dim=-1)
                safe_t = tf["ordered_targets"].clamp(min=0, max=ord_lp.shape[-1] - 1)
                tok_lp = ord_lp.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                joint_lp = (tok_lp * tf["ordered_question_mask"].float()).sum(dim=-1)
                p_theta = torch.exp(joint_lp).detach().cpu().numpy()

            p_theta_map = {tuple(int(x) for x in c): float(p) for c, p in zip(combos, p_theta)}
            world_map = {tuple(int(x) for x in w): float(pw) for w, pw in vwp}
            valid_masses.append(float(sum(p_theta_map.get(w, 0.0) for w in world_map)))
            kl_val = 0.0
            nll_val = 0.0
            for w, p_true in world_map.items():
                if p_true > 0.0:
                    q_prob = max(p_theta_map.get(w, 0.0), 1e-12)
                    kl_val += p_true * math.log(p_true / q_prob)
                    nll_val -= p_true * math.log(q_prob)
            kls.append(kl_val)
            nlls.append(nll_val)

    return {
        "joint_kl": float(np.mean(kls)) if kls else float("nan"),
        "joint_nll": float(np.mean(nlls)) if nlls else float("nan"),
        "valid_dist_mass": float(np.mean(valid_masses)) if valid_masses else float("nan"),
        "n_evaluated": len(kls),
    }


@torch.no_grad()
def benchmark_latency_scaling(
    models: dict[str, torch.nn.Module],
    cfg: ExperimentConfig,
    d_model: int,
    device: str | torch.device = "cpu",
    q_grid: Sequence[int] = (4, 8, 16, 32, 64),
    c_per_q: int = 6,
    n_runs: int = 10,
) -> dict[str, dict[int, float]]:
    """Measure head-only forward+solve latency (ms / request) across Q in q_grid."""
    timings: dict[str, dict[int, float]] = {name: {} for name in models}
    for q_cnt in q_grid:
        u = torch.randn((1, q_cnt, c_per_q), device=device)
        hd = torch.randn((1, q_cnt, d_model), device=device)
        ho = torch.randn((1, q_cnt, c_per_q, d_model), device=device)
        om = torch.ones((1, q_cnt, c_per_q), dtype=torch.bool, device=device)
        qm = torch.ones((1, q_cnt), dtype=torch.bool, device=device)

        for name, mod in models.items():
            mod.eval()
            # Warmup
            if name == "M1":
                _ = mod(u, hd, ho, om, qm)
            elif name == "M2":
                tu, psi, _ = mod.forward_potentials(u, hd, ho, om, qm)
                _ = parallel_max_product_icm(tu, psi, om, qm, n_seeds=cfg.icm_seeds, n_sweeps=cfg.icm_sweeps, bp_iters=cfg.bp_iters, exact_threshold=0)
            elif name == "M2b":
                lp, wlp, marg = mod.forward_mixture(u, hd, ho, om, qm)
                _ = mixture_exact_candidate_decode(lp, wlp, marg, om, qm)
            elif name == "M3":
                _ = latent_beam_decode(mod, u, hd, ho, om, qm, beam_size=cfg.ar_beam_size)

            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_runs):
                if name == "M1":
                    _ = mod(u, hd, ho, om, qm)
                elif name == "M2":
                    tu, psi, _ = mod.forward_potentials(u, hd, ho, om, qm)
                    _ = parallel_max_product_icm(tu, psi, om, qm, n_seeds=cfg.icm_seeds, n_sweeps=cfg.icm_sweeps, bp_iters=cfg.bp_iters, exact_threshold=0)
                elif name == "M2b":
                    lp, wlp, marg = mod.forward_mixture(u, hd, ho, om, qm)
                    _ = mixture_exact_candidate_decode(lp, wlp, marg, om, qm)
                elif name == "M3":
                    _ = latent_beam_decode(mod, u, hd, ho, om, qm, beam_size=cfg.ar_beam_size)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            timings[name][int(q_cnt)] = (time.perf_counter() - t0) * 1000.0 / n_runs
    return timings


def format_summary_table(
    regime_results: dict[str, dict[str, dict[str, Any]]],
    methods: Sequence[str] = ("B0", "B1", "M1", "M2", "M2b", "M3"),
) -> str:
    """Format a crisp numeric summary table with paired bootstrap 95% CIs vs B0."""
    lines: list[str] = []
    for r_name, r_dict in regime_results.items():
        lines.append(f"\n=== {r_name} ===")
        lines.append(
            f"{'Method':<8} | {'JointEM':>7} | {'HardCVR':>7} | {'SoftGap':>7} | {'ECE':>6} | {'Brier':>6} | {'PermFlip':>8} | {'dJointEM 95% CI vs B0'}"
        )
        lines.append("-" * 88)
        for m in methods:
            if m not in r_dict:
                continue
            d = r_dict[m]
            ci_str = "ref"
            if "vs_b0_ci" in d:
                c = d["vs_b0_ci"]["joint_em"]
                ci_str = f"{c['mean_diff']:+.3f} [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}]"
            lines.append(
                f"{m:<8} | {d['joint_em']:7.3f} | {d['hard_cvr']:7.3f} | {d['soft_coherence_gap']:7.3f} | "
                f"{d['ece']:6.3f} | {d['brier']:6.3f} | {d['perm_flip_rate']:8.4f} | {ci_str}"
            )
    return "\n".join(lines)


def export_results_json(results: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    return out
