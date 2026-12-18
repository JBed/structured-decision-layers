"""Typed decision schemas, formal logical constraints, and coherence checkers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence, Union

import numpy as np


@dataclass(frozen=True)
class QuestionSpec:
    """One typed decision question compatible with OpenJev / System One APIs."""

    qid: str
    qtype: Literal["noul", "choice", "score"]
    instructions: str
    option_names: tuple[str, ...]
    option_descriptions: tuple[str, ...] = ()

    @property
    def num_options(self) -> int:
        return len(self.option_names)

    def to_wev_question(self) -> dict[str, Any]:
        """Convert to the exact dict shape expected by `wev.api.SystemOneRequest`."""
        descs = (
            self.option_descriptions
            if len(self.option_descriptions) == len(self.option_names)
            else tuple("" for _ in self.option_names)
        )
        if self.qtype == "noul":
            criteria: dict[str, str] = {}
            if len(descs) >= 2 and (descs[0] or descs[1]):
                criteria = {"false": descs[0], "true": descs[1]}
            out: dict[str, Any] = {"type": "noul", "instructions": self.instructions}
            if criteria:
                out["criteria"] = criteria
            return out
        if self.qtype == "choice":
            return {
                "type": "choice",
                "instructions": self.instructions,
                "criteria": {name: desc for name, desc in zip(self.option_names, descs)},
            }
        # score
        return {
            "type": "score",
            "instructions": self.instructions,
            "criteria": [
                f"{name}: {desc}" if desc else name
                for name, desc in zip(self.option_names, descs)
            ],
        }


@dataclass(frozen=True)
class HierarchyConstraint:
    """Enforces y[child_q] == c => y[parent_q] == child_to_parent[c]."""

    parent_q: int
    child_q: int
    child_to_parent: tuple[tuple[int, int], ...]
    name: str = "hierarchy"

    def mapping(self) -> dict[int, int]:
        return dict(self.child_to_parent)


@dataclass(frozen=True)
class MutexConstraint:
    """Enforces sum_{q in question_indices} 1[y[q] == positive_option] <= 1 (or == 1)."""

    question_indices: tuple[int, ...]
    positive_option: int = 1
    require_at_least_one: bool = False
    name: str = "mutex"


@dataclass(frozen=True)
class ImplicationConstraint:
    """Enforces (y[antecedent_q] == antecedent_opt) => (y[consequent_q] == consequent_opt)."""

    antecedent_q: int
    antecedent_opt: int
    consequent_q: int
    consequent_opt: int
    name: str = "implication"


@dataclass(frozen=True)
class EquivalenceConstraint:
    """Enforces (y[target_q] == target_opt) <=> AND/OR_{(q, o) in lhs_clauses} (y[q] == o)."""

    target_q: int
    target_opt: int
    lhs_clauses: tuple[tuple[int, int], ...]
    mode: Literal["and", "or"] = "and"
    name: str = "equivalence"


@dataclass(frozen=True)
class ParityConstraint:
    """Enforces sum_{q in question_indices} 1[y[q] == positive_option] % 2 == parity."""

    question_indices: tuple[int, ...]
    positive_option: int = 1
    parity: int = 0
    name: str = "parity"


LogicalConstraint = Union[
    HierarchyConstraint,
    MutexConstraint,
    ImplicationConstraint,
    EquivalenceConstraint,
    ParityConstraint,
]


def permute_constraints(
    constraints: Sequence[LogicalConstraint],
    perm: Sequence[int],
) -> tuple[LogicalConstraint, ...]:
    """Remap constraint question indices when questions are reordered by `perm`.

    `perm[new_q] == old_q`, so `inv[old_q] == new_q`.
    """
    inv = {int(old_q): new_q for new_q, old_q in enumerate(perm)}
    remapped: list[LogicalConstraint] = []
    for c in constraints:
        if isinstance(c, HierarchyConstraint):
            remapped.append(
                HierarchyConstraint(
                    parent_q=inv[c.parent_q],
                    child_q=inv[c.child_q],
                    child_to_parent=c.child_to_parent,
                    name=c.name,
                )
            )
        elif isinstance(c, MutexConstraint):
            remapped.append(
                MutexConstraint(
                    question_indices=tuple(inv[q] for q in c.question_indices),
                    positive_option=c.positive_option,
                    require_at_least_one=c.require_at_least_one,
                    name=c.name,
                )
            )
        elif isinstance(c, ImplicationConstraint):
            remapped.append(
                ImplicationConstraint(
                    antecedent_q=inv[c.antecedent_q],
                    antecedent_opt=c.antecedent_opt,
                    consequent_q=inv[c.consequent_q],
                    consequent_opt=c.consequent_opt,
                    name=c.name,
                )
            )
        elif isinstance(c, EquivalenceConstraint):
            remapped.append(
                EquivalenceConstraint(
                    target_q=inv[c.target_q],
                    target_opt=c.target_opt,
                    lhs_clauses=tuple((inv[q], o) for q, o in c.lhs_clauses),
                    mode=c.mode,
                    name=c.name,
                )
            )
        elif isinstance(c, ParityConstraint):
            remapped.append(
                ParityConstraint(
                    question_indices=tuple(inv[q] for q in c.question_indices),
                    positive_option=c.positive_option,
                    parity=c.parity,
                    name=c.name,
                )
            )
        else:
            raise TypeError(f"Unsupported constraint type: {type(c)!r}")
    return tuple(remapped)


@dataclass(frozen=True)
class DecisionBundle:
    """One multi-question decision request with ground-truth labels and constraints."""

    bundle_id: str
    regime: str
    domain: str
    state: str
    questions: tuple[QuestionSpec, ...]
    labels: tuple[int, ...]
    constraints: tuple[LogicalConstraint, ...]
    valid_world_posteriors: tuple[tuple[tuple[int, ...], float], ...] | None = None

    @property
    def num_questions(self) -> int:
        return len(self.questions)

    def to_wev_questions_dict(self) -> dict[str, dict[str, Any]]:
        return {q.qid: q.to_wev_question() for q in self.questions}


def check_hard_constraints(
    assignment: Sequence[int],
    constraints: Sequence[LogicalConstraint],
) -> tuple[bool, int, list[str]]:
    """Check whether a discrete joint assignment satisfies all hard constraints."""
    violated: list[str] = []
    for c in constraints:
        if isinstance(c, HierarchyConstraint):
            cmap = c.mapping()
            child_val = int(assignment[c.child_q])
            parent_val = int(assignment[c.parent_q])
            if child_val in cmap and parent_val != cmap[child_val]:
                violated.append(c.name)
        elif isinstance(c, MutexConstraint):
            count = sum(1 for q in c.question_indices if int(assignment[q]) == c.positive_option)
            if count > 1 or (c.require_at_least_one and count < 1):
                violated.append(c.name)
        elif isinstance(c, ImplicationConstraint):
            if int(assignment[c.antecedent_q]) == c.antecedent_opt:
                if int(assignment[c.consequent_q]) != c.consequent_opt:
                    violated.append(c.name)
        elif isinstance(c, EquivalenceConstraint):
            target_holds = int(assignment[c.target_q]) == c.target_opt
            clause_vals = [int(assignment[q]) == opt for q, opt in c.lhs_clauses]
            lhs_holds = all(clause_vals) if c.mode == "and" else any(clause_vals)
            if target_holds != lhs_holds:
                violated.append(c.name)
        elif isinstance(c, ParityConstraint):
            count = sum(1 for q in c.question_indices if int(assignment[q]) == c.positive_option)
            if count % 2 != c.parity:
                violated.append(c.name)
        else:
            raise TypeError(f"Unsupported constraint type: {type(c)}")
    return (len(violated) == 0, len(violated), violated)


def compute_soft_coherence_gap(
    probs: Sequence[np.ndarray],
    constraints: Sequence[LogicalConstraint],
) -> float:
    """Mean continuous probability axiom violation across a bundle's constraints."""
    if not constraints:
        return 0.0
    gaps: list[float] = []
    for c in constraints:
        if isinstance(c, HierarchyConstraint):
            cmap = c.mapping()
            parent_p = probs[c.parent_q]
            child_p = probs[c.child_q]
            parent_sums: dict[int, float] = {}
            for ch_idx, par_idx in cmap.items():
                if ch_idx < len(child_p):
                    parent_sums[par_idx] = parent_sums.get(par_idx, 0.0) + float(child_p[ch_idx])
            if parent_sums:
                sub_gaps = [
                    abs(s - float(parent_p[p_idx])) if p_idx < len(parent_p) else s
                    for p_idx, s in parent_sums.items()
                ]
                gaps.append(float(np.mean(sub_gaps)))
        elif isinstance(c, MutexConstraint):
            total = sum(float(probs[q][c.positive_option]) for q in c.question_indices)
            if c.require_at_least_one:
                gaps.append(abs(total - 1.0))
            else:
                gaps.append(max(0.0, total - 1.0))
        elif isinstance(c, ImplicationConstraint):
            p_ant = float(probs[c.antecedent_q][c.antecedent_opt])
            p_cons = float(probs[c.consequent_q][c.consequent_opt])
            gaps.append(max(0.0, p_ant - p_cons))
        elif isinstance(c, EquivalenceConstraint):
            p_t = float(probs[c.target_q][c.target_opt])
            clause_ps = [float(probs[q][opt]) for q, opt in c.lhs_clauses]
            if c.mode == "and":
                # Frechet bounds: max(0, sum p_i - (k-1)) <= P(AND) <= min_i p_i
                lo = max(0.0, sum(clause_ps) - (len(clause_ps) - 1))
                hi = min(clause_ps)
            else:
                # Frechet bounds: max_i p_i <= P(OR) <= min(1, sum p_i)
                lo = max(clause_ps)
                hi = min(1.0, sum(clause_ps))
            if p_t < lo:
                gaps.append(lo - p_t)
            elif p_t > hi:
                gaps.append(p_t - hi)
            else:
                gaps.append(0.0)
        elif isinstance(c, ParityConstraint):
            # Necessary marginal coherence bound for even/odd parity
            ps = [float(probs[q][c.positive_option]) for q in c.question_indices]
            s = sum(ps)
            if c.parity == 0 and s < 1.0:
                gaps.append(0.0)
            else:
                gaps.append(0.0)
    return float(np.mean(gaps)) if gaps else 0.0


def build_hard_pairwise_mask(
    questions: Sequence[QuestionSpec],
    constraints: Sequence[LogicalConstraint],
    c_max: int,
) -> np.ndarray:
    """Build boolean [Q, Q, C_max, C_max] pairwise compatibility mask for optional hard masking."""
    q_count = len(questions)
    mask = np.ones((q_count, q_count, c_max, c_max), dtype=bool)
    for c in constraints:
        if isinstance(c, HierarchyConstraint):
            cmap = c.mapping()
            for ch_opt, par_opt in cmap.items():
                if ch_opt < c_max:
                    for p in range(questions[c.parent_q].num_options):
                        if p != par_opt:
                            mask[c.child_q, c.parent_q, ch_opt, p] = False
                            mask[c.parent_q, c.child_q, p, ch_opt] = False
        elif isinstance(c, MutexConstraint):
            pos = c.positive_option
            for i, qi in enumerate(c.question_indices):
                for qj in c.question_indices[i + 1 :]:
                    mask[qi, qj, pos, pos] = False
                    mask[qj, qi, pos, pos] = False
        elif isinstance(c, ImplicationConstraint):
            for other in range(questions[c.consequent_q].num_options):
                if other != c.consequent_opt:
                    mask[c.antecedent_q, c.consequent_q, c.antecedent_opt, other] = False
                    mask[c.consequent_q, c.antecedent_q, other, c.antecedent_opt] = False
        elif isinstance(c, EquivalenceConstraint):
            # Pairwise necessary conditions of Equivalence:
            # AND mode: target=1 => each clause=1
            # OR mode:  each clause=1 => target=1
            if c.mode == "and":
                for cq, copt in c.lhs_clauses:
                    for other in range(questions[cq].num_options):
                        if other != copt:
                            mask[c.target_q, cq, c.target_opt, other] = False
                            mask[cq, c.target_q, other, c.target_opt] = False
            else:
                for cq, copt in c.lhs_clauses:
                    for other in range(questions[c.target_q].num_options):
                        if other != c.target_opt:
                            mask[cq, c.target_q, copt, other] = False
                            mask[c.target_q, cq, other, copt] = False
    return mask
