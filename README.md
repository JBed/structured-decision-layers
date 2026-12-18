# Structured Coordination Layers on Frozen Decision Models

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JBed/structured-decision-layers/blob/main/structured_decision_layers.ipynb)

Modular Python/PyTorch research package and Google Colab L4 GPU notebook investigating lightweight **Inter-Question Structured Coordination Layers** attached directly onto frozen open-weights System-One decision models (`alanhuangya/OpenJev-4B` / `alanhuangya/OpenJev-1.7B` via `wev-ai`).

Instead of paying for autoregressive JSON text generation or retraining a decision model from scratch, we reuse the frozen backbone's single-pass shared-trunk prefill, per-question `<decide>` embeddings, per-option `</opt>` embeddings, and temperature-calibrated unary logits to coordinate related answers in **~1–4 ms with zero generated text tokens**.

## Experimental Matrix

| Method | Backbone Pass | Text Tokens | Order-Invariant? | Joint Multimodal Modes? | Zero-Shot Unseen Schemas? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B0`: IndependentBase** | 1× | 0 | Yes | No | Yes |
| **`B1`: OracleSymbolicILP** | 1× | 0 | Yes | Hard rules only | Requires hand-coded rules |
| **`B2`: AutoregressiveJson** | 1× + decode | 30–250+ | No | Yes | Yes |
| **`M1`: CrossQuestionSetHead** | 1× | 0 | **Yes** | No (factorized) | **Yes** |
| **`M2`: NeuralFactorCRFHead** | **1×** | **0** | **Yes** | **Yes (Pairwise Energy + Vectorized ICM)** | **Yes** |
| **`M2b`: MixtureOfWorldsHead** | **1×** | **0** | **Yes** | **Yes (Exact $k$-way Mixture + Slot Attention)** | **Yes** |
| **`M3`: LatentPointerARHead** | **1×** | **0** | Approx. | **Yes (KV-Cached Higher-Order Beam)** | **Yes** |

## Directory Layout

```text
structured-decision-layers/
├── structured_decision_layers.ipynb   # Self-contained Colab L4 GPU orchestration notebook
├── pyproject.toml                     # Package metadata & optional [gpu] / [dev] extras
├── requirements.txt                   # Colab/GPU + local dependencies
├── structured_decisions/
│   ├── __init__.py                    # Lightweight metadata & public exports
│   ├── config.py                      # ExperimentConfig, PRESETS (smoke/fast/deep), seeding, GPU/bf16 detect
│   ├── schemas.py                     # QuestionSpec, LogicalConstraint (Hierarchy/Mutex/Implication/Equivalence)
│   ├── data.py                        # Regime 1 (Real-text triage), Regime 2 (Ambiguity paradox), Regime 3 (Zero-shot transfer)
│   ├── backbone.py                    # FrozenDecisionExtractor (OpenJev-4B hybrid + 1.7B packed), FeatureCacheDataset, Simulator
│   ├── heads.py                       # SharedOptionBottleneck, CrossQuestionSetHead (M1), NeuralFactorCRFHead (M2), LatentPointerARHead (M3)
│   ├── inference.py                   # Parallel damped Sum/Max-Product BP, exact small-graph MAP, multi-seed ICM, latent beam decode
│   ├── losses.py                      # M1 CE+Brier, M2 sibling-dropout Pseudolikelihood + Hamming-margin + BP Brier + sparsity, M3 pointer CE
│   ├── baselines.py                   # B0 Independent, B1 Temperature + OracleSymbolicILP (scipy.optimize.milp), B2 AR JSON helper
│   ├── trainers.py                    # Cached-feature training loops with cosine schedule & early stopping
│   ├── evaluation.py                  # Joint EM, Hard CVR, Soft Coherence Gap, ECE, Brier, Q=1 fidelity, Delta_perm, latency, bootstrap CIs
│   └── plotting.py                    # Figures 1–5
└── tests/
    └── test_structured_decisions.py   # Local CPU analytical & invariant verification suite (no GPU required)
```

## Running on Google Colab (NVIDIA L4 GPU, 22 GB VRAM)

1. Open `structured_decision_layers.ipynb` in Google Colab and select **Runtime → Change runtime type → L4 GPU** *(auto-falls back to `alanhuangya/OpenJev-1.7B` on T4 16 GB)*.
2. Choose `PRESET` in Cell 2 (`"smoke"` ~3–5 min with `OpenJev-1.7B`, `"fast"` ~15–25 min with `OpenJev-4B`, or `"deep"` ~45–60 min with multi-seed CIs + optional `B2` AR JSON baseline) and click **Runtime → Run all**.

## Running Local CPU Verification Tests

```bash
uv run --with torch --with numpy --with scipy --with scikit-learn --with matplotlib \
  python -m unittest discover -s tests -v
```
