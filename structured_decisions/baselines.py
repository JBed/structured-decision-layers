"""Baselines: B0 Independent, B1 Temperature + Oracle Symbolic ILP (SciPy), B2 AR JSON."""

from __future__ import annotations

import json
import time
from typing import Any, Sequence

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp, minimize_scalar

from .heads import NEG_INF, masked_softmax
from .schemas import (
    DecisionBundle,
    EquivalenceConstraint,
    HierarchyConstraint,
    ImplicationConstraint,
    LogicalConstraint,
    MutexConstraint,
    QuestionSpec,
)


def predict_b0_independent(
    batch: dict[str, Any],
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """B0: Independent parallel marginals and per-question argmax."""
    unary = batch["unary_logits"] / float(temperature)
    opt_mask = batch["option_mask"]
    q_mask = batch["question_mask"]
    probs = masked_softmax(unary, opt_mask, dim=-1)
    assign = unary.masked_fill(~opt_mask, NEG_INF).argmax(dim=-1)
    assign = torch.where(q_mask, assign, torch.zeros_like(assign))
    return assign, probs


def fit_temperature_scaling(val_batches: Sequence[dict[str, Any]]) -> float:
    """Fit 1D scalar temperature minimizing validation negative log-likelihood."""
    all_u: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    all_om: list[torch.Tensor] = []
    all_qm: list[torch.Tensor] = []
    for batch in val_batches:
        all_u.append(batch["unary_logits"].detach().cpu())
        all_y.append(batch["labels"].detach().cpu())
        all_om.append(batch["option_mask"].detach().cpu())
        all_qm.append(batch["question_mask"].detach().cpu())

    def _nll(temp: float) -> float:
        total_nll = 0.0
        total_q = 0.0
        for u, y, om, qm in zip(all_u, all_y, all_om, all_qm):
            scaled = (u / temp).masked_fill(~om, NEG_INF)
            lsm = torch.log_softmax(scaled, dim=-1)
            safe_y = y.clamp(0, u.shape[-1] - 1)
            nll = -lsm.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
            total_nll += float((nll * qm.float()).sum().item())
            total_q += float(qm.float().sum().item())
        return total_nll / max(1.0, total_q)

    res = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def solve_oracle_symbolic_ilp(
    unary_logits: np.ndarray,
    questions: Sequence[QuestionSpec],
    constraints: Sequence[LogicalConstraint],
) -> tuple[list[int], bool]:
    """B1: Exact Integer Linear Program (HiGHS via scipy.optimize.milp) over logical constraints.

    Maximizes sum_{q,c} u_{q,c} * x_{q,c} subject to one-hot sum-to-1 and all hard constraints.
    """
    q_count = len(questions)
    offsets: list[int] = []
    n_vars = 0
    for q in questions:
        offsets.append(n_vars)
        n_vars += q.num_options

    def var_idx(q_i: int, opt_i: int) -> int:
        return offsets[q_i] + opt_i

    # Objective: minimize -sum u_{q,c} x_{q,c}
    c_obj = np.zeros(n_vars, dtype=np.float64)
    for qi, q in enumerate(questions):
        for ci in range(q.num_options):
            c_obj[var_idx(qi, ci)] = -float(unary_logits[qi, ci])

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    def add_row(entries: dict[int, float], lb: float, ub: float) -> None:
        r = np.zeros(n_vars, dtype=np.float64)
        for k, v in entries.items():
            r[k] += v
        rows.append(r)
        lbs.append(lb)
        ubs.append(ub)

    # 1. One-hot sum-to-1 for every question
    for qi, q in enumerate(questions):
        add_row({var_idx(qi, ci): 1.0 for ci in range(q.num_options)}, 1.0, 1.0)

    # 2. Logical constraints
    for con in constraints:
        if isinstance(con, HierarchyConstraint):
            for ch_opt, par_opt in con.mapping().items():
                # x[child, ch_opt] - x[parent, par_opt] <= 0
                add_row({var_idx(con.child_q, ch_opt): 1.0, var_idx(con.parent_q, par_opt): -1.0}, -np.inf, 0.0)
        elif isinstance(con, MutexConstraint):
            entries = {var_idx(q_i, con.positive_option): 1.0 for q_i in con.question_indices}
            lb = 1.0 if con.require_at_least_one else 0.0
            add_row(entries, lb, 1.0)
        elif isinstance(con, ImplicationConstraint):
            # x[ant, a] - x[cons, b] <= 0
            add_row(
                {var_idx(con.antecedent_q, con.antecedent_opt): 1.0, var_idx(con.consequent_q, con.consequent_opt): -1.0},
                -np.inf,
                0.0,
            )
        elif isinstance(con, EquivalenceConstraint):
            t_idx = var_idx(con.target_q, con.target_opt)
            clause_idxs = [var_idx(cq, copt) for cq, copt in con.lhs_clauses]
            m = len(clause_idxs)
            if con.mode == "and":
                # t <= a_i  for all i
                for a_idx in clause_idxs:
                    add_row({t_idx: 1.0, a_idx: -1.0}, -np.inf, 0.0)
                # t - sum(a_i) >= -(m - 1)
                ent = {t_idx: 1.0}
                for a_idx in clause_idxs:
                    ent[a_idx] = ent.get(a_idx, 0.0) - 1.0
                add_row(ent, -(m - 1.0), np.inf)
            else:
                # OR mode: t >= a_i for all i, and t <= sum(a_i)
                for a_idx in clause_idxs:
                    add_row({a_idx: 1.0, t_idx: -1.0}, -np.inf, 0.0)
                ent = {t_idx: 1.0}
                for a_idx in clause_idxs:
                    ent[a_idx] = ent.get(a_idx, 0.0) - 1.0
                add_row(ent, -np.inf, 0.0)

    a_mat = np.vstack(rows)
    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(a_mat, lbs, ubs),
    )
    if not res.success or res.x is None:
        fallback = [int(np.argmax(unary_logits[qi, : questions[qi].num_options])) for qi in range(q_count)]
        return fallback, False

    assignment: list[int] = []
    for qi, q in enumerate(questions):
        seg = res.x[offsets[qi] : offsets[qi] + q.num_options]
        assignment.append(int(np.argmax(seg)))
    return assignment, True


def predict_b1_oracle_ilp(
    batch: dict[str, Any],
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run B1 Oracle Symbolic ILP across every example in a collated batch."""
    _, probs = predict_b0_independent(batch, temperature=temperature)
    bsz, q_max, _ = batch["unary_logits"].shape
    out_assign = torch.zeros((bsz, q_max), dtype=torch.long, device=batch["unary_logits"].device)
    u_np = (batch["unary_logits"] / float(temperature)).detach().cpu().numpy()

    for b in range(bsz):
        qs = batch["questions"][b]
        cons = batch["constraints"][b]
        sol, _ = solve_oracle_symbolic_ilp(u_np[b], qs, cons)
        for q_i, val in enumerate(sol):
            out_assign[b, q_i] = val
    return out_assign, probs


class AutoregressiveJsonBaseline:
    """B2 (Optional Colab GPU anchor): Standard generative LLM decoding JSON token-by-token."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-3B-Instruct", device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float16
        self.lm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
        self.lm.eval()

    @torch.no_grad()
    def predict_bundle(self, bundle: DecisionBundle, max_new_tokens: int = 160) -> dict[str, Any]:
        schema_lines = [
            f'- "{q.qid}": one of {list(q.option_names)} ({q.instructions})'
            for q in bundle.questions
        ]
        prompt = (
            "Respond ONLY with a valid JSON object mapping each question id to one exact option name.\n"
            f"Context:\n{bundle.state}\n\nQuestions:\n" + "\n".join(schema_lines) + "\n\nJSON:\n{"
        )
        t0 = time.perf_counter()
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        gen = self.lm.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        n_out = int(gen.shape[1] - inputs["input_ids"].shape[1])
        text = "{" + self.tok.decode(gen[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        parsed: dict[str, Any] = {}
        try:
            end = text.rfind("}")
            parsed = json.loads(text[: end + 1] if end != -1 else text)
        except Exception:
            parsed = {}
        assignment = []
        for q in bundle.questions:
            val = str(parsed.get(q.qid, "")).strip()
            assignment.append(q.option_names.index(val) if val in q.option_names else 0)
        return {"assignment": assignment, "latency_ms": latency_ms, "output_tokens": n_out, "raw": text}
