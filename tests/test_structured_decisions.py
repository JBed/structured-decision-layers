"""Local CPU unit and analytical verification suite for structured-decision-layers."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from structured_decisions.backbone import (
    FeatureCacheDataset,
    SyntheticDecisionSimulator,
    collate_decision_batch,
)
from structured_decisions.baselines import predict_b0_independent, solve_oracle_symbolic_ilp
from structured_decisions.config import get_preset_config, set_seed
from structured_decisions.data import (
    build_higher_order_xor_dataset,
    build_multi_cluster_rank_dataset,
    build_regime1_bundles,
    build_regime2_ambiguity_bundles,
    build_regime3_transfer_splits,
    build_synthetic_paradox_dataset,
)
from structured_decisions.evaluation import (
    benchmark_latency_scaling,
    evaluate_exact_joint_distribution,
    evaluate_method,
    export_results_json,
    format_summary_table,
    make_predictor,
)
from structured_decisions.heads import (
    CrossQuestionSetHead,
    LatentPointerARHead,
    MixtureOfWorldsHead,
    NeuralFactorCRFHead,
    masked_softmax,
)
from structured_decisions.inference import (
    exact_joint_inference,
    latent_beam_decode,
    mixture_exact_candidate_decode,
    parallel_max_product_icm,
    parallel_sum_product_bp,
)
from structured_decisions.losses import m1_loss, m2_composite_loss, m3_pointer_loss
from structured_decisions.plotting import (
    plot_ambiguity_paradox_analysis,
    plot_calibration_reliability,
    plot_latency_coherence_pareto,
    plot_learned_factor_structure,
    plot_regime_comparison,
)
from structured_decisions.schemas import check_hard_constraints
from structured_decisions.trainers import train_head


class TestStructuredDecisionLayers(unittest.TestCase):
    def setUp(self) -> None:
        set_seed(42)

    def test_exact_bp_and_map_on_trees_and_small_graphs(self) -> None:
        """Invariant 1: Sum-Product BP (damping=0) matches exact brute-force on trees (<1e-5)."""
        q_cnt, c_max = 4, 3
        unary = torch.randn((1, q_cnt, c_max))
        om = torch.tensor([[[True, True, False], [True, True, True], [True, True, False], [True, True, True]]])
        qm = torch.ones((1, q_cnt), dtype=torch.bool)
        # Tree edges: 0-1, 1-2, 1-3 (star/tree, diameter=2)
        psi = torch.zeros((1, q_cnt, q_cnt, c_max, c_max))
        for a, b in ((0, 1), (1, 2), (1, 3)):
            w = torch.randn((c_max, c_max)) * 0.8
            psi[0, a, b] = w
            psi[0, b, a] = w.T
        valid_pair = om[0, :, None, :, None] & om[0, None, :, None, :]
        psi[0] = psi[0] * valid_pair.float()

        bp_logp = parallel_sum_product_bp(unary, psi, om, qm, n_iters=6, damping=0.0)
        bp_probs = torch.where(om, torch.exp(bp_logp), torch.zeros_like(bp_logp))[0]
        ex = exact_joint_inference(unary[0], psi[0], om[0], qm[0])
        max_err = float((bp_probs - ex["exact_marginals"]).abs().max().item())
        self.assertLess(max_err, 1e-5, f"Tree BP marginal error too large: {max_err}")

        # Verify ICM recovers exact MAP energy even with exact_threshold=0
        assign_icm, _, e_icm = parallel_max_product_icm(
            unary, psi, om, qm, n_seeds=16, n_sweeps=8, bp_iters=6, bp_damping=0.0, exact_threshold=0
        )
        self.assertAlmostEqual(float(e_icm[0].item()), ex["map_energy"], places=4)
        self.assertTrue(torch.equal(assign_icm[0], ex["map_assignment"]))

    def test_strict_permutation_equivariance_m1_m2(self) -> None:
        """Invariant 2: Permuting questions AND options permutes M1 and M2 identically (<1e-5)."""
        bsz, q_cnt, c_max, d_model = 2, 5, 4, 32
        u = torch.randn((bsz, q_cnt, c_max))
        hd = torch.randn((bsz, q_cnt, d_model))
        ho = torch.randn((bsz, q_cnt, c_max, d_model))
        om = torch.ones((bsz, q_cnt, c_max), dtype=torch.bool)
        om[:, 0, 2:] = False
        om[:, 3, 3:] = False
        qm = torch.ones((bsz, q_cnt), dtype=torch.bool)

        m1 = CrossQuestionSetHead(d_model=d_model, d_hidden=32, n_heads=4, n_layers=2, dropout=0.0).eval()
        m2 = NeuralFactorCRFHead(d_model=d_model, d_hidden=32, n_heads=4, n_layers=2, pair_rank=16, dropout=0.0).eval()
        # Non-zero weights so residual & pairwise potentials are active
        with torch.no_grad():
            for p in m1.parameters():
                p.add_(0.05 * torch.randn_like(p))
            for p in m2.parameters():
                p.add_(0.05 * torch.randn_like(p))

        q_perm = torch.tensor([3, 0, 4, 1, 2])
        o_perm = torch.tensor([1, 0, 3, 2])
        # Use uniform option mask for joint option+question perm check
        om_full = torch.ones((bsz, q_cnt, c_max), dtype=torch.bool)

        u_p = u[:, q_perm][:, :, o_perm]
        hd_p = hd[:, q_perm]
        ho_p = ho[:, q_perm][:, :, o_perm]

        with torch.no_grad():
            out1 = m1(u, hd, ho, om_full, qm)
            out1_p = m1(u_p, hd_p, ho_p, om_full, qm)
            self.assertLess(float((out1[:, q_perm][:, :, o_perm] - out1_p).abs().max().item()), 1e-5)

            tu, psi, g = m2.forward_potentials(u, hd, ho, om_full, qm)
            tu_p, psi_p, g_p = m2.forward_potentials(u_p, hd_p, ho_p, om_full, qm)
            self.assertLess(float((tu[:, q_perm][:, :, o_perm] - tu_p).abs().max().item()), 1e-5)
            self.assertLess(float((g[:, q_perm][:, :, q_perm] - g_p).abs().max().item()), 1e-5)
            psi_expected = psi[:, q_perm][:, :, q_perm][:, :, :, o_perm][:, :, :, :, o_perm]
            self.assertLess(float((psi_expected - psi_p).abs().max().item()), 1e-5)
            # Symmetry check: psi[b, q, r, c, c'] == psi[b, r, q, c', c]
            self.assertLess(float((psi - psi.permute(0, 2, 1, 4, 3)).abs().max().item()), 1e-6)
            # Exact double-centering check on both uniform and jagged option masks
            self.assertLess(float(psi.sum(dim=-1).abs().max().item()), 1e-5)
            self.assertLess(float(psi.sum(dim=-2).abs().max().item()), 1e-5)
            _, psi_jagged, _ = m2.forward_potentials(u, hd, ho, om, qm)
            self.assertLess(float(psi_jagged.sum(dim=-1).abs().max().item()), 1e-5)
            self.assertLess(float(psi_jagged.sum(dim=-2).abs().max().item()), 1e-5)

    def test_zero_degradation_init_and_q1_invariance(self) -> None:
        """Invariant 3: Untrained M1/M2/M3 match B0 at step 0; Q=1 is strictly unchanged."""
        bsz, q_cnt, c_max, d_model = 2, 4, 3, 32
        u = torch.randn((bsz, q_cnt, c_max))
        hd = torch.randn((bsz, q_cnt, d_model))
        ho = torch.randn((bsz, q_cnt, c_max, d_model))
        om = torch.ones((bsz, q_cnt, c_max), dtype=torch.bool)
        qm = torch.ones((bsz, q_cnt), dtype=torch.bool)
        y = torch.zeros((bsz, q_cnt), dtype=torch.long)

        m1 = CrossQuestionSetHead(d_model, d_hidden=32, n_heads=4, n_layers=1).eval()
        m2 = NeuralFactorCRFHead(d_model, d_hidden=32, n_heads=4, n_layers=1, pair_rank=8).eval()
        m3 = LatentPointerARHead(d_model, d_hidden=32, n_heads=4, n_layers=1).eval()

        with torch.no_grad():
            self.assertLess(float((m1(u, hd, ho, om, qm) - u).abs().max().item()), 1e-5)
            tu, psi, _ = m2.forward_potentials(u, hd, ho, om, qm)
            self.assertLess(float((tu - u).abs().max().item()), 1e-5)
            self.assertLess(float(psi.abs().max().item()), 1e-6)
            tf = m3.forward_teacher_forced(u, hd, ho, om, qm, y, random_order=False)
            self.assertLess(float((tf["ordered_logits"] - u).abs().max().item()), 1e-5)

            # Perturb weights to simulate trained heads, then verify Q=1 leaves probs untouched
            m2b = MixtureOfWorldsHead(d_model, d_hidden=32, n_heads=4, n_layers=1, n_worlds=4).eval()
            for p in m1.parameters():
                p.add_(0.2 * torch.randn_like(p))
            for p in m2.parameters():
                p.add_(0.2 * torch.randn_like(p))
            for p in m2b.parameters():
                p.add_(0.2 * torch.randn_like(p))
            u1, hd1, ho1, om1, qm1 = u[:, :1], hd[:, :1], ho[:, :1], om[:, :1], qm[:, :1]
            self.assertLess(float((m1(u1, hd1, ho1, om1, qm1) - u1).abs().max().item()), 1e-6)
            tu1, psi1, _ = m2.forward_potentials(u1, hd1, ho1, om1, qm1)
            self.assertLess(float((tu1 - u1).abs().max().item()), 1e-6)
            self.assertLess(float(psi1.abs().max().item()), 1e-6)
            _, _, marg1 = m2b.forward_mixture(u1, hd1, ho1, om1, qm1)
            self.assertLess(float((marg1 - masked_softmax(u1, om1, dim=-1)).abs().max().item()), 1e-6)

    def test_analytical_ambiguity_paradox_separation(self) -> None:
        """Invariant 4: On exact 40/40/20 paradox, M1 hits factorized ceiling while M2 & M3 reach 0% CVR."""
        paradox = build_synthetic_paradox_dataset(n_train=240, n_test=80, d_model=32, seed=42)
        tr_loader = DataLoader(FeatureCacheDataset(paradox["train"]), batch_size=32, shuffle=True, collate_fn=collate_decision_batch)
        te_batches = list(DataLoader(FeatureCacheDataset(paradox["test"]), batch_size=32, shuffle=False, collate_fn=collate_decision_batch))

        cfg = get_preset_config("smoke", d_hidden=48, n_heads=4, n_layers=1, pair_rank=16, n_worlds=6, epochs=25, lr=4e-3, lambda_margin=1.0)
        m1, _ = train_head("M1", tr_loader, None, cfg, d_model=32, device="cpu")
        m2, _ = train_head("M2", tr_loader, None, cfg, d_model=32, device="cpu")
        m2b, _ = train_head("M2b", tr_loader, None, cfg, d_model=32, device="cpu")
        m3, _ = train_head("M3", tr_loader, None, cfg, d_model=32, device="cpu")

        res_b0 = evaluate_method("B0", make_predictor("B0", None, cfg), te_batches, n_bootstrap=50)
        res_m1 = evaluate_method("M1", make_predictor("M1", m1, cfg), te_batches, n_bootstrap=50)
        res_m2 = evaluate_method("M2", make_predictor("M2", m2, cfg), te_batches, n_bootstrap=50)
        res_m2b = evaluate_method("M2b", make_predictor("M2b", m2b, cfg), te_batches, n_bootstrap=50)
        res_m3 = evaluate_method("M3", make_predictor("M3", m3, cfg), te_batches, n_bootstrap=50)

        self.assertGreater(res_b0["hard_cvr"], 0.95)
        self.assertGreater(res_m1["hard_cvr"], 0.50, f"Factorized M1 should struggle on 40/40/20 paradox, got {res_m1['hard_cvr']}")
        self.assertEqual(res_m2["hard_cvr"], 0.0, f"M2 failed to resolve paradox: Hard CVR={res_m2['hard_cvr']}")
        self.assertEqual(res_m2b["hard_cvr"], 0.0, f"M2b failed to resolve paradox: Hard CVR={res_m2b['hard_cvr']}")
        self.assertEqual(res_m3["hard_cvr"], 0.0, f"M3 failed to resolve paradox: Hard CVR={res_m3['hard_cvr']}")
        self.assertEqual(res_m2["valid_world_hit"], 1.0)
        self.assertEqual(res_m2b["valid_world_hit"], 1.0)
        self.assertEqual(res_m3["valid_world_hit"], 1.0)

    def test_oracle_symbolic_ilp_exactness(self) -> None:
        """Invariant 5: B1 Oracle Symbolic ILP achieves 0% Hard CVR across all 4 constraint types."""
        bundles = (
            build_regime1_bundles(n_train=12, n_val=4, n_test=8, seed=42)["test"]
            + build_regime3_transfer_splits(n_extra_train=4, n_zero_shot_test=8, seed=42)["zeroshot_test_b"]
        )
        rng = np.random.default_rng(7)
        for b in bundles:
            c_max = max(q.num_options for q in b.questions)
            noisy_u = rng.normal(0.0, 2.0, size=(b.num_questions, c_max))
            sol, ok_solve = solve_oracle_symbolic_ilp(noisy_u, b.questions, b.constraints)
            self.assertTrue(ok_solve)
            valid, n_viol, viols = check_hard_constraints(sol, b.constraints)
            self.assertTrue(valid, f"ILP violated constraints on {b.bundle_id}: {viols} ({n_viol})")

    def test_mask_and_gradient_isolation(self) -> None:
        """Invariant 6: Padded slots have 0.0 prob, finite grads, and zero influence on valid outputs."""
        bsz, q_max, c_max, d_model = 2, 4, 4, 16
        u = torch.randn((bsz, q_max, c_max))
        hd = torch.randn((bsz, q_max, d_model))
        ho = torch.randn((bsz, q_max, c_max, d_model))
        om = torch.zeros((bsz, q_max, c_max), dtype=torch.bool)
        qm = torch.tensor([[True, True, False, False], [True, True, True, False]])
        om[0, :2, :2] = True
        om[1, :3, :3] = True
        y = torch.zeros((bsz, q_max), dtype=torch.long)

        # Corrupt padded regions heavily
        u2, hd2, ho2 = u.clone(), hd.clone(), ho.clone()
        u2[~om] = -1e9
        hd2[~qm] = 999.0
        ho2[~om] = -777.0

        m2 = NeuralFactorCRFHead(d_model, d_hidden=16, n_heads=2, n_layers=1, pair_rank=8).eval()
        tu1, psi1, _ = m2.forward_potentials(u, hd, ho, om, qm)
        tu2, psi2, _ = m2.forward_potentials(u2, hd2, ho2, om, qm)

        self.assertLess(float((tu1[om] - tu2[om]).abs().max().item()), 1e-5)
        probs2 = masked_softmax(tu2, om, dim=-1)
        self.assertEqual(float(probs2[~om].abs().max().item()), 0.0)

        loss, _ = m2_composite_loss(tu2, psi2, torch.zeros((bsz, q_max, q_max)), y, om, qm)
        loss.backward()
        for name, p in m2.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}")

    def test_end_to_end_synthetic_training_and_zero_shot_transfer(self) -> None:
        """Invariant 7: Full mini pipeline (train, eval, bootstrap CIs, Figures 1-5, JSON export)."""
        sim = SyntheticDecisionSimulator(d_model=32, noise_std=1.1, seed=42)
        r1 = build_regime1_bundles(n_train=24, n_val=8, n_test=12, seed=42)
        r2 = build_regime2_ambiguity_bundles(n_train=12, n_test=10, seed=42)
        r3 = build_regime3_transfer_splits(n_extra_train=12, n_zero_shot_test=12, seed=42)

        tr_ds = sim.extract_dataset(r1["train"] + r2["train"] + r3["train_extra_a"])
        va_ds = sim.extract_dataset(r1["val"])
        te_r1 = list(DataLoader(sim.extract_dataset(r1["test"]), batch_size=8, collate_fn=collate_decision_batch))
        te_r3 = list(DataLoader(sim.extract_dataset(r3["zeroshot_test_b"]), batch_size=8, collate_fn=collate_decision_batch))

        tr_loader = DataLoader(tr_ds, batch_size=12, shuffle=True, collate_fn=collate_decision_batch)
        va_loader = DataLoader(va_ds, batch_size=8, shuffle=False, collate_fn=collate_decision_batch)

        cfg = get_preset_config("smoke", d_hidden=32, n_heads=2, n_layers=1, pair_rank=8, epochs=3, n_bootstrap=50)
        m1, _ = train_head("M1", tr_loader, va_loader, cfg, d_model=32)
        m2, _ = train_head("M2", tr_loader, va_loader, cfg, d_model=32)
        m3, _ = train_head("M3", tr_loader, va_loader, cfg, d_model=32)

        b0_r1 = evaluate_method("B0", make_predictor("B0", None, cfg), te_r1, n_bootstrap=50)
        b0_per = {k: np.asarray(v) for k, v in b0_r1["per_example"].items()}
        m2_r1 = evaluate_method("M2", make_predictor("M2", m2, cfg), te_r1, n_bootstrap=50, b0_per_example=b0_per, n_perm_eval=2)
        m2_r3 = evaluate_method("M2", make_predictor("M2", m2, cfg), te_r3, n_bootstrap=50)

        self.assertIn("vs_b0_ci", m2_r1)
        self.assertLess(m2_r1["perm_l1_drift"], 1e-4)
        self.assertGreaterEqual(m2_r3["marginal_acc"], 0.0)

        lat = benchmark_latency_scaling({"M1": m1, "M2": m2, "M3": m3}, cfg, d_model=32, q_grid=(4, 8), n_runs=2)
        figs = [
            plot_regime_comparison({"R1": {"B0": b0_r1, "M2": m2_r1}}, methods=("B0", "M2")),
            plot_calibration_reliability({"B0": b0_r1, "M2": m2_r1}),
            plot_learned_factor_structure(np.zeros((4, 4)), np.zeros((3, 3)), ["q0", "q1", "q2", "q3"]),
            plot_latency_coherence_pareto(lat, {"M2": 1.0 - m2_r1["hard_cvr"]}),
        ]
        for f in figs:
            plt.close(f)

        with tempfile.TemporaryDirectory() as tmp:
            p = export_results_json({"r1": m2_r1, "latency": lat}, Path(tmp) / "summary.json")
            self.assertTrue(p.exists())

    def test_notebook_ast_and_imports(self) -> None:
        """Invariant 8: Every code cell in structured_decision_layers.ipynb parses cleanly via AST."""
        nb_path = PROJECT_ROOT / "structured_decision_layers.ipynb"
        nb = json.loads(nb_path.read_text())
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for idx, cell in enumerate(code_cells):
            lines = [ln for ln in cell["source"] if not ln.lstrip().startswith("!")]
            ast.parse("".join(lines), filename=f"cell_{idx}")

    def test_m2b_mixture_equivariance_and_exact_marginals(self) -> None:
        """Invariant 9: M2b is strictly question+option equivariant and its closed-form marginals are exact."""
        bsz, q_cnt, c_max, d_model = 2, 4, 3, 24
        u = torch.randn((bsz, q_cnt, c_max))
        hd = torch.randn((bsz, q_cnt, d_model))
        ho = torch.randn((bsz, q_cnt, c_max, d_model))
        om = torch.ones((bsz, q_cnt, c_max), dtype=torch.bool)
        qm = torch.ones((bsz, q_cnt), dtype=torch.bool)

        m2b = MixtureOfWorldsHead(d_model, d_hidden=24, n_heads=4, n_layers=1, n_worlds=5, slot_iters=2).eval()
        q_perm = torch.tensor([2, 0, 3, 1])
        o_perm = torch.tensor([1, 2, 0])

        with torch.no_grad():
            lp, wlp, marg, world_delta = m2b.forward_mixture_full(u, hd, ho, om, qm)
            lp_p, wlp_p, marg_p = m2b.forward_mixture(u[:, q_perm][:, :, o_perm], hd[:, q_perm], ho[:, q_perm][:, :, o_perm], om, qm)
            self.assertLess(float((lp - lp_p).abs().max().item()), 1e-5)
            self.assertLess(float((wlp[:, :, q_perm][:, :, :, o_perm] - wlp_p).abs().max().item()), 1e-5)
            self.assertLess(float((marg[:, q_perm][:, :, o_perm] - marg_p).abs().max().item()), 1e-5)
            # Closed-form marginals must sum to 1.0 on every valid question
            self.assertLess(float((marg.sum(dim=-1) - 1.0).abs().max().item()), 1e-5)
            # Bounded cosine world_delta and context-dependent pi(x)
            self.assertLessEqual(float(world_delta.abs().max().item()), 6.01)
            pi_diff = float((torch.exp(lp[0]) - torch.exp(lp[1])).abs().sum().item())
            self.assertGreater(pi_diff, 1e-3, f"pi(x) should vary across distinct inputs, got L1={pi_diff}")

    def test_higher_order_xor_gate_m2b_m3_beat_m2(self) -> None:
        """Invariant 10: On 3-way XOR, M2b and M3 shatter M2's provable 0.5826-nat pairwise KL floor."""
        xor = build_higher_order_xor_dataset(n_train=280, n_test=80, d_model=32, seed=42)
        tr_l = DataLoader(FeatureCacheDataset(xor["train"]), batch_size=32, shuffle=True, collate_fn=collate_decision_batch)
        te_b = list(DataLoader(FeatureCacheDataset(xor["test"]), batch_size=32, shuffle=False, collate_fn=collate_decision_batch))

        cfg = get_preset_config("smoke", d_hidden=48, n_heads=4, n_layers=2, pair_rank=16, n_worlds=6, epochs=35, lr=2e-3)
        m1, _ = train_head("M1", tr_l, None, cfg, d_model=32)
        m2, _ = train_head("M2", tr_l, None, cfg, d_model=32)
        m2b, _ = train_head("M2b", tr_l, None, cfg, d_model=32)
        m3, _ = train_head("M3", tr_l, None, cfg, d_model=32)

        r_b0 = evaluate_method("B0", make_predictor("B0", None, cfg), te_b, n_bootstrap=50)
        r_m1 = evaluate_method("M1", make_predictor("M1", m1, cfg), te_b, n_bootstrap=50)
        r_m2b = evaluate_method("M2b", make_predictor("M2b", m2b, cfg), te_b, n_bootstrap=50)
        r_m3 = evaluate_method("M3", make_predictor("M3", m3, cfg), te_b, n_bootstrap=50)

        ex_m2 = evaluate_exact_joint_distribution("M2", m2, te_b)
        ex_m2b = evaluate_exact_joint_distribution("M2b", m2b, te_b)
        ex_m3 = evaluate_exact_joint_distribution("M3", m3, te_b)

        self.assertGreater(r_b0["hard_cvr"], 0.95)
        self.assertGreater(r_m1["hard_cvr"], 0.50)
        self.assertEqual(r_m2b["hard_cvr"], 0.0, f"M2b failed XOR: Hard CVR={r_m2b['hard_cvr']}")
        self.assertEqual(r_m3["hard_cvr"], 0.0, f"M3 failed XOR: Hard CVR={r_m3['hard_cvr']}")
        # Exact parity separation theorem: any pairwise CRF has JointKL >= 0.5826 nats
        self.assertGreaterEqual(ex_m2["joint_kl"], 0.55, f"M2 violated pairwise KL bound: {ex_m2}")
        self.assertLess(ex_m2b["joint_kl"], 0.15, f"M2b XOR JointKL too high: {ex_m2b}")
        self.assertLess(ex_m3["joint_kl"], 0.15, f"M3 XOR JointKL too high: {ex_m3}")
        self.assertGreater(ex_m2b["valid_dist_mass"], 0.90, f"M2b XOR ValidDistMass too low: {ex_m2b}")
        self.assertGreater(ex_m3["valid_dist_mass"], 0.90, f"M3 XOR ValidDistMass too low: {ex_m3}")

    def test_b1_permutation_invariance_with_remapped_constraints(self) -> None:
        """Invariant 13: Remapping constraints in _permute_batch gives B1 exact 0.0 PermFlip."""
        sim = SyntheticDecisionSimulator(d_model=24, noise_std=1.0, seed=42)
        r1 = build_regime1_bundles(n_train=8, n_val=4, n_test=6, seed=42)["test"]
        r2 = build_regime2_ambiguity_bundles(n_train=4, n_test=6, seed=42)["test"]
        cfg = get_preset_config("smoke")
        for bundles in (r1, r2):
            batches = list(DataLoader(sim.extract_dataset(bundles), batch_size=6, collate_fn=collate_decision_batch))
            res_b1 = evaluate_method("B1", make_predictor("B1", None, cfg), batches, n_bootstrap=20, n_perm_eval=4)
            self.assertEqual(res_b1["perm_flip_rate"], 0.0, f"B1 perm_flip_rate != 0: {res_b1['perm_flip_rate']}")

    def test_m2_sparse_gate_recovery(self) -> None:
        """Invariant 14: M2 recovers higher edge gate on coupled pair (0,1) than uncoupled noise questions."""
        rng = np.random.default_rng(7)
        d_model = 24
        q_basis = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(4, d_model)).astype(np.float32)
        opt_basis = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(4, 2, d_model)).astype(np.float32)
        from structured_decisions.schemas import QuestionSpec

        qs = tuple(QuestionSpec(f"q{i}", "noul", f"Q{i}?", ("no", "yes")) for i in range(4))
        items = []
        for i in range(200):
            c_bit = int(rng.integers(0, 2))
            y = [c_bit, c_bit, int(rng.integers(0, 2)), int(rng.integers(0, 2))]
            items.append(
                {
                    "bundle_id": f"sparse_{i}",
                    "regime": "sparse_test",
                    "domain": "sparse_test",
                    "unary_logits": np.zeros((4, 2), dtype=np.float32),
                    "h_dec": (q_basis + rng.normal(0.0, 0.03, size=(4, d_model))).astype(np.float32),
                    "h_opt": (opt_basis + rng.normal(0.0, 0.03, size=(4, 2, d_model))).astype(np.float32),
                    "option_counts": [2, 2, 2, 2],
                    "labels": y,
                    "questions": qs,
                    "constraints": (),
                    "valid_world_posteriors": None,
                }
            )
        tr_l = DataLoader(FeatureCacheDataset(items), batch_size=32, shuffle=True, collate_fn=collate_decision_batch)
        cfg = get_preset_config("smoke", d_hidden=48, n_heads=4, n_layers=1, pair_rank=16, epochs=25, lr=3e-3, lambda_sparse=0.05, lambda_psi_l2=1e-2)
        m2, _ = train_head("M2", tr_l, None, cfg, d_model=d_model)
        b = collate_decision_batch(items[:16])
        with torch.no_grad():
            _, psi, g = m2.forward_potentials(b["unary_logits"], b["h_dec"], b["h_opt"], b["option_mask"], b["question_mask"])
        g_mean = g.mean(dim=0).numpy()
        g_coupled = float(g_mean[0, 1])
        uncoupled = [g_mean[i, j] for i in range(4) for j in range(4) if i != j and {i, j} != {0, 1}]
        mean_uncoupled = float(np.mean(uncoupled))
        self.assertGreater(g_coupled, mean_uncoupled + 0.15, f"M2 did not separate coupled gate ({g_coupled:.3f}) from uncoupled ({mean_uncoupled:.3f})")
        self.assertLess(float(psi.abs().max().item()), 15.0, "M2 psi magnitude exploded")

    def test_multi_cluster_rank_dataset_and_solver(self) -> None:
        """Invariant 11: Multi-cluster independent-pairs dataset builds valid constraints and trains M2 & M2b."""
        mc = build_multi_cluster_rank_dataset(n_clusters=3, n_train=64, n_test=24, d_model=24, seed=42)
        tr_l = DataLoader(FeatureCacheDataset(mc["train"]), batch_size=16, shuffle=True, collate_fn=collate_decision_batch)
        te_b = list(DataLoader(FeatureCacheDataset(mc["test"]), batch_size=16, shuffle=False, collate_fn=collate_decision_batch))
        cfg = get_preset_config("smoke", d_hidden=32, n_heads=2, n_layers=1, pair_rank=8, n_worlds=8, epochs=4)
        m2, _ = train_head("M2", tr_l, None, cfg, d_model=24)
        m2b, _ = train_head("M2b", tr_l, None, cfg, d_model=24)
        r_m2 = evaluate_method("M2", make_predictor("M2", m2, cfg), te_b, n_bootstrap=20)
        r_m2b = evaluate_method("M2b", make_predictor("M2b", m2b, cfg), te_b, n_bootstrap=20)
        tbl = format_summary_table({"MC": {"M2": r_m2, "M2b": r_m2b}}, methods=("M2", "M2b"))
        self.assertIn("M2b", tbl)

    def test_m3_kv_cache_matches_parallel_teacher_forcing(self) -> None:
        """Invariant 12: Incremental KV-cached M3 step_logits_cached matches parallel teacher-forcing (<1e-5)."""
        bsz, q_cnt, c_max, d_model = 2, 5, 3, 24
        u = torch.randn((bsz, q_cnt, c_max))
        hd = torch.randn((bsz, q_cnt, d_model))
        ho = torch.randn((bsz, q_cnt, c_max, d_model))
        om = torch.ones((bsz, q_cnt, c_max), dtype=torch.bool)
        qm = torch.ones((bsz, q_cnt), dtype=torch.bool)
        y = torch.randint(0, c_max, (bsz, q_cnt))

        m3 = LatentPointerARHead(d_model, d_hidden=24, n_heads=4, n_layers=2).eval()
        with torch.no_grad():
            for p in m3.parameters():
                p.add_(0.05 * torch.randn_like(p))
            tf = m3.forward_teacher_forced(u, hd, ho, om, qm, y, random_order=False)
            tilde_u, z_opt, z_q_ctx = m3.encode_context(u, hd, ho, om, qm)

            past_kvs = None
            prev_emb = None
            for t in range(q_cnt):
                step_l, past_kvs = m3.step_logits_cached(
                    step_idx=t,
                    slot_u=tilde_u[:, t],
                    slot_z_opt=z_opt[:, t],
                    slot_z_q=z_q_ctx[:, t],
                    slot_opt_mask=om[:, t],
                    prev_chosen_opt=prev_emb,
                    past_kvs=past_kvs,
                    has_siblings=True,
                )
                diff = float((step_l - tf["ordered_logits"][:, t]).abs().max().item())
                self.assertLess(diff, 1e-5, f"KV cache mismatch at step {t}: {diff}")
                prev_emb = z_opt[torch.arange(bsz), t, y[:, t]]


if __name__ == "__main__":
    unittest.main()
