"""Frozen OpenJev decision-model hidden-state extractor, feature cache, and CPU simulator."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .schemas import DecisionBundle

PAD_LOGIT = -1e9


class FeatureCacheDataset(Dataset):
    """In-memory dataset of cached frozen decision-model representations."""

    def __init__(self, records: Sequence[dict[str, Any]]):
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Compact fp16 hidden states on disk
        packed = []
        for r in self.records:
            item = dict(r)
            item["h_dec"] = np.asarray(r["h_dec"], dtype=np.float16)
            item["h_opt"] = np.asarray(r["h_opt"], dtype=np.float16)
            item["unary_logits"] = np.asarray(r["unary_logits"], dtype=np.float32)
            packed.append(item)
        torch.save(packed, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "FeatureCacheDataset":
        records = torch.load(path, map_location="cpu", weights_only=False)
        for r in records:
            r["h_dec"] = np.asarray(r["h_dec"], dtype=np.float32)
            r["h_opt"] = np.asarray(r["h_opt"], dtype=np.float32)
            r["unary_logits"] = np.asarray(r["unary_logits"], dtype=np.float32)
        return cls(records)


def collate_decision_batch(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Right-pad variable-Q and variable-C_q cached decision examples into a batch dict."""
    bsz = len(items)
    q_max = max(len(it["option_counts"]) for it in items)
    c_max = max(max(it["option_counts"]) for it in items)
    d_model = int(items[0]["h_dec"].shape[-1])

    unary = torch.full((bsz, q_max, c_max), PAD_LOGIT, dtype=torch.float32)
    h_dec = torch.zeros((bsz, q_max, d_model), dtype=torch.float32)
    h_opt = torch.zeros((bsz, q_max, c_max, d_model), dtype=torch.float32)
    option_mask = torch.zeros((bsz, q_max, c_max), dtype=torch.bool)
    question_mask = torch.zeros((bsz, q_max), dtype=torch.bool)
    labels = torch.zeros((bsz, q_max), dtype=torch.long)

    for b, it in enumerate(items):
        q_cnt = len(it["option_counts"])
        question_mask[b, :q_cnt] = True
        h_dec_arr = torch.as_tensor(it["h_dec"], dtype=torch.float32)
        h_dec[b, :q_cnt] = h_dec_arr[:q_cnt]
        h_opt_arr = torch.as_tensor(it["h_opt"], dtype=torch.float32)
        u_arr = torch.as_tensor(it["unary_logits"], dtype=torch.float32)

        for q, c_cnt in enumerate(it["option_counts"]):
            option_mask[b, q, :c_cnt] = True
            unary[b, q, :c_cnt] = u_arr[q, :c_cnt]
            h_opt[b, q, :c_cnt] = h_opt_arr[q, :c_cnt]
            labels[b, q] = int(it["labels"][q])

    return {
        "unary_logits": unary,
        "h_dec": h_dec,
        "h_opt": h_opt,
        "option_mask": option_mask,
        "question_mask": question_mask,
        "labels": labels,
        "option_counts": [list(it["option_counts"]) for it in items],
        "questions": [it["questions"] for it in items],
        "constraints": [it["constraints"] for it in items],
        "valid_world_posteriors": [it.get("valid_world_posteriors") for it in items],
        "bundle_ids": [it["bundle_id"] for it in items],
        "domains": [it.get("domain", "unknown") for it in items],
        "regimes": [it.get("regime", "unknown") for it in items],
    }


class FrozenDecisionExtractor:
    """Extracts frozen <decide>, </opt> hidden states and calibrated unary logits from OpenJev.

    Handles BOTH:
    - Hybrid backbones (e.g. `alanhuangya/OpenJev-4B` on Qwen3.5-4B-Base with Gated DeltaNet
      linear_attention layers) via shared-prefix `DynamicCache` (`rows_of`), AND
    - Non-hybrid backbones (e.g. `alanhuangya/OpenJev-1.7B` on Qwen3-1.7B-Base) via packed
      block-causal `hidden_batch`.
    """

    def __init__(
        self,
        model_id: str,
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ):
        import wev

        self.model_id = model_id
        self.wd = wev.load(model_id, device=device, dtype=dtype)
        self.model = self.wd.model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = self.model.device
        self.d_model = int(self.model.lm.config.hidden_size)
        self.hybrid = bool(getattr(self.model, "hybrid", False))
        self.temperature = float(getattr(self.model, "temperature", 1.0))

    @torch.no_grad()
    def extract_bundle(self, bundle: DecisionBundle) -> dict[str, Any]:
        """Run one frozen single-pass forward and return cached numpy arrays + timing."""
        from wev.api import SystemOneRequest
        from wev.model import PREFIX_MIN_SAVED, rows_of

        t0 = time.perf_counter()
        req = SystemOneRequest(
            state=bundle.state,
            questions=bundle.to_wev_questions_dict(),
            model=self.wd.name,
        )
        enc, _meta = self.wd.encode(req)

        h_dec_list: list[torch.Tensor] = []
        h_opt_list: list[torch.Tensor] = []
        unary_list: list[torch.Tensor] = []

        with self.model._lock:
            if self.hybrid:
                s_ids, s_pos, branches = rows_of(enc)
                q_count = len(branches)
                use_prefix = (len(enc["decide_idx"]) - 1) * enc["seg"].count(0) > PREFIX_MIN_SAVED
                if use_prefix:
                    from transformers import DynamicCache

                    with self.model._autocast():
                        cache = self.model.lm(
                            input_ids=torch.tensor([s_ids], device=self.device),
                            position_ids=torch.tensor([s_pos], device=self.device),
                            past_key_values=DynamicCache(config=self.model.lm.config),
                            use_cache=True,
                        ).past_key_values
                        if q_count > 1:
                            cache.reorder_cache(torch.zeros(q_count, dtype=torch.long, device=self.device))
                        n_branch = max(len(r["ids"]) for r in branches)
                        ids = torch.full((q_count, n_branch), self.model.pad_id, dtype=torch.long, device=self.device)
                        pos = torch.zeros((q_count, n_branch), dtype=torch.long, device=self.device)
                        att = torch.zeros((q_count, len(s_ids) + n_branch), dtype=torch.long, device=self.device)
                        att[:, : len(s_ids)] = 1
                        for i, r in enumerate(branches):
                            ids[i, : len(r["ids"])] = torch.tensor(r["ids"], device=self.device)
                            pos[i, : len(r["pos"])] = torch.tensor(r["pos"], device=self.device)
                            att[i, len(s_ids) : len(s_ids) + len(r["ids"])] = 1
                        h = self.model.lm(
                            input_ids=ids,
                            position_ids=pos,
                            attention_mask=att,
                            past_key_values=cache,
                            use_cache=True,
                        ).last_hidden_state.float()

                    for i, r in enumerate(branches):
                        hd = h[i, r["decide"]]
                        ho = h[i, torch.tensor(r["opts"], device=self.device)]
                        raw_z = self.model.head(hd, ho) / self.temperature
                        u = F.log_softmax(raw_z.float(), dim=-1)
                        h_dec_list.append(hd.cpu())
                        h_opt_list.append(ho.cpu())
                        unary_list.append(u.cpu())
                else:
                    # Mirror wev.model.DecisionModel.forward_rows_batch for short states
                    rows = [(s_ids + r["ids"], s_pos + r["pos"]) for r in branches]
                    n_max = max(len(r_ids) for r_ids, _ in rows)
                    ids = torch.full((q_count, n_max), self.model.pad_id, dtype=torch.long, device=self.device)
                    pos = torch.zeros((q_count, n_max), dtype=torch.long, device=self.device)
                    att = torch.zeros((q_count, n_max), dtype=torch.long, device=self.device)
                    for i, (r_ids, r_pos) in enumerate(rows):
                        ids[i, : len(r_ids)] = torch.tensor(r_ids, device=self.device)
                        pos[i, : len(r_pos)] = torch.tensor(r_pos, device=self.device)
                        att[i, : len(r_ids)] = 1
                    with self.model._autocast():
                        h = self.model.lm(
                            input_ids=ids,
                            position_ids=pos,
                            attention_mask=att,
                            use_cache=False,
                        ).last_hidden_state.float()

                    s_len = len(s_ids)
                    for i, r in enumerate(branches):
                        hd = h[i, s_len + r["decide"]]
                        ho = h[i, torch.tensor([s_len + o for o in r["opts"]], device=self.device)]
                        raw_z = self.model.head(hd, ho) / self.temperature
                        u = F.log_softmax(raw_z.float(), dim=-1)
                        h_dec_list.append(hd.cpu())
                        h_opt_list.append(ho.cpu())
                        unary_list.append(u.cpu())
            else:
                hs = self.model.hidden_batch([enc])[0]
                for d_idx, o_idxs in zip(enc["decide_idx"], enc["opt_idx"]):
                    hd = hs[d_idx]
                    ho = hs[torch.tensor(o_idxs, device=self.device)]
                    raw_z = self.model.head(hd, ho) / self.temperature
                    u = F.log_softmax(raw_z.float(), dim=-1)
                    h_dec_list.append(hd.cpu())
                    h_opt_list.append(ho.cpu())
                    unary_list.append(u.cpu())

        latency_ms = (time.perf_counter() - t0) * 1000.0
        q_count = len(h_dec_list)
        opt_counts = [int(ho.shape[0]) for ho in h_opt_list]
        c_max = max(opt_counts)

        h_dec_np = np.stack([hd.numpy() for hd in h_dec_list], axis=0).astype(np.float32)
        h_opt_np = np.zeros((q_count, c_max, self.d_model), dtype=np.float32)
        unary_np = np.full((q_count, c_max), PAD_LOGIT, dtype=np.float32)
        for q, (ho, u) in enumerate(zip(h_opt_list, unary_list)):
            c = opt_counts[q]
            h_opt_np[q, :c] = ho.numpy()
            unary_np[q, :c] = u.numpy()

        return {
            "bundle_id": bundle.bundle_id,
            "regime": bundle.regime,
            "domain": bundle.domain,
            "unary_logits": unary_np,
            "h_dec": h_dec_np,
            "h_opt": h_opt_np,
            "option_counts": opt_counts,
            "labels": list(bundle.labels),
            "questions": bundle.questions,
            "constraints": bundle.constraints,
            "valid_world_posteriors": bundle.valid_world_posteriors,
            "backbone_ms": latency_ms,
        }

    def extract_dataset(self, bundles: Sequence[DecisionBundle]) -> FeatureCacheDataset:
        return FeatureCacheDataset([self.extract_bundle(b) for b in bundles])

    def verify_matches_wev_predict(self, bundle: DecisionBundle, atol: float = 2e-3) -> float:
        """Assert extracted calibrated unary probabilities match `wev.WebDecide.predict`."""
        rec = self.extract_bundle(bundle)
        pred = self.wd.predict(bundle.state, bundle.to_wev_questions_dict())
        max_diff = 0.0
        for q_idx, qspec in enumerate(bundle.questions):
            c = qspec.num_options
            p_ext = np.exp(rec["unary_logits"][q_idx, :c])
            ans = pred["answers"][qspec.qid]
            if qspec.qtype == "noul":
                p_wev = np.array([1.0 - ans["noul"], ans["noul"]], dtype=np.float32)
            elif qspec.qtype == "choice":
                p_wev = np.array([ans["probabilities"][k] for k in qspec.option_names], dtype=np.float32)
            else:
                p_wev = np.array([ans["probabilities"][str(i)] for i in range(c)], dtype=np.float32)
            max_diff = max(max_diff, float(np.max(np.abs(p_ext - p_wev))))
        if max_diff > atol:
            raise AssertionError(f"Extractor probability mismatch vs wev.predict: max_diff={max_diff:.5f} > {atol}")
        return max_diff


class SyntheticDecisionSimulator:
    """Fast CPU simulator producing OpenJev-shaped frozen hidden states with realistic branch noise."""

    def __init__(self, d_model: int = 64, noise_std: float = 1.15, seed: int = 42):
        self.d_model = d_model
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)
        self._concept_vecs: dict[str, np.ndarray] = {}

    def _vec(self, key: str) -> np.ndarray:
        if key not in self._concept_vecs:
            v = self.rng.normal(0.0, 1.0, size=(self.d_model,)).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-8
            self._concept_vecs[key] = v
        return self._concept_vecs[key]

    def extract_bundle(self, bundle: DecisionBundle) -> dict[str, Any]:
        q_count = bundle.num_questions
        opt_counts = [q.num_options for q in bundle.questions]
        c_max = max(opt_counts)

        # Shared context vector encoding the true joint state lightly
        ctx_vec = np.zeros((self.d_model,), dtype=np.float32)
        for q, y in zip(bundle.questions, bundle.labels):
            ctx_vec += self._vec(f"{bundle.domain}:{q.qid}:{q.option_names[y]}")
        ctx_vec /= np.linalg.norm(ctx_vec) + 1e-8

        h_dec = np.zeros((q_count, self.d_model), dtype=np.float32)
        h_opt = np.zeros((q_count, c_max, self.d_model), dtype=np.float32)
        unary = np.full((q_count, c_max), PAD_LOGIT, dtype=np.float32)

        for qi, q in enumerate(bundle.questions):
            c = q.num_options
            q_vec = self._vec(f"q:{bundle.domain}:{q.qid}")
            h_dec[qi] = 0.6 * q_vec + 0.4 * ctx_vec + self.rng.normal(0.0, 0.08, size=self.d_model)
            raw = self.rng.normal(0.0, self.noise_std, size=(c,)).astype(np.float32)
            raw[bundle.labels[qi]] += 1.45  # realistic imperfect base accuracy (~70-80%)
            log_p = raw - np.log(np.sum(np.exp(raw - np.max(raw)))) - np.max(raw)
            unary[qi, :c] = log_p
            for ci in range(c):
                o_vec = self._vec(f"{bundle.domain}:{q.qid}:{q.option_names[ci]}")
                h_opt[qi, ci] = 0.75 * o_vec + 0.25 * ctx_vec + self.rng.normal(0.0, 0.06, size=self.d_model)

        return {
            "bundle_id": bundle.bundle_id,
            "regime": bundle.regime,
            "domain": bundle.domain,
            "unary_logits": unary,
            "h_dec": h_dec,
            "h_opt": h_opt,
            "option_counts": opt_counts,
            "labels": list(bundle.labels),
            "questions": bundle.questions,
            "constraints": bundle.constraints,
            "valid_world_posteriors": bundle.valid_world_posteriors,
            "backbone_ms": 1.0,
        }

    def extract_dataset(self, bundles: Sequence[DecisionBundle]) -> FeatureCacheDataset:
        return FeatureCacheDataset([self.extract_bundle(b) for b in bundles])
