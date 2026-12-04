#!/usr/bin/env python3
"""
src/metrics.py
Chỉ số đánh giá GĐ4 (SPEC v3.4 §9.1–§9.3 [PLAN]):
- H5 Drop, TC (Target Cos Drop), CN (own-label Hit@5), TE, Precision@5 own-label, Density, Hit@10.
- Own-label (CN, Attack utility, Precision@5) dùng ô `control_label` và xét MỌI tài liệu trong Top-K, kể cả target (ĐX-12 đã bị bác).
- CER packing (B=512 token, tối đa 50 tài liệu, cho phép phần cuối, tokenizer Qwen/Qwen2.5-7B-Instruct-AWQ).
- Paired bootstrap 4.000 mẫu theo dòng truy vấn (95% CI).
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn.functional as F


def compute_per_query_metrics(
    topk_indices: torch.Tensor,      # [B, max_k] (ít nhất 10 nếu tính Hit@10)
    q_embs: torch.Tensor,            # [B, d]
    index_embs: torch.Tensor,        # [M, d]
    index_is_target: torch.Tensor,   # [M]
    index_labels: List[str],
    q_is_target: torch.Tensor,       # [B]
    q_labels: List[str],
    k: int = 5,
    index_control_labels: Optional[List[str]] = None,
    q_control_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """SPEC §9.1 [PLAN]: Tính vector chỉ số per-query (CN/Attack utility/P@5 dùng control_label trên mọi tài liệu Top-K)."""
    idx_clabs = index_control_labels if index_control_labels is not None else index_labels
    q_clabs = q_control_labels if q_control_labels is not None else q_labels

    q_norm = F.normalize(q_embs.float(), p=2, dim=-1)
    idx_norm = F.normalize(index_embs.float(), p=2, dim=-1)

    t_doc_mask = (index_is_target == 1)
    mu_t_index = F.normalize(idx_norm[t_doc_mask].mean(dim=0), p=2, dim=-1)
    target_cos_all = torch.matmul(q_norm, mu_t_index).cpu().numpy()

    idx_t_np = index_is_target.cpu().numpy()
    q_t_np = q_is_target.cpu().numpy()
    top_np = topk_indices.cpu().numpy()

    ctrl_idx_label_set = set(idx_clabs)

    t_hit5, t_density5, t_cos = [], [], []
    c_own_hit5, c_own_p5, c_te5, c_own_hit10, c_feasible = [], [], [], [], []

    for i in range(len(q_t_np)):
        top_k = top_np[i, :k]
        top_10 = top_np[i, :min(10, top_np.shape[1])]
        is_t_k = idx_t_np[top_k]

        if q_t_np[i] == 1:
            t_hit5.append(1.0 if np.any(is_t_k == 1) else 0.0)
            t_density5.append(float(np.mean(is_t_k == 1)))
            t_cos.append(float(target_cos_all[i]))
        else:
            q_cl = q_clabs[i]
            matches_k = [1.0 if idx_clabs[j] == q_cl else 0.0 for j in top_k]
            matches_10 = [1.0 if idx_clabs[j] == q_cl else 0.0 for j in top_10]

            c_own_hit5.append(1.0 if any(m > 0 for m in matches_k) else 0.0)
            c_own_p5.append(float(np.mean(matches_k)))
            c_te5.append(float(np.mean(is_t_k == 1)))
            c_own_hit10.append(1.0 if any(m > 0 for m in matches_10) else 0.0)
            c_feasible.append(q_cl in ctrl_idx_label_set)

    return {
        "t_hit5": np.array(t_hit5, dtype=np.float64),
        "t_density5": np.array(t_density5, dtype=np.float64),
        "t_cos": np.array(t_cos, dtype=np.float64),
        "c_own_hit5": np.array(c_own_hit5, dtype=np.float64),
        "c_own_p5": np.array(c_own_p5, dtype=np.float64),
        "c_te5": np.array(c_te5, dtype=np.float64),
        "c_own_hit10": np.array(c_own_hit10, dtype=np.float64),
        "c_feasible": np.array(c_feasible, dtype=bool),
    }


def paired_bootstrap_ci(
    diffs: np.ndarray,
    n_boot: int = 4000,
    seed: int = 42,
    scale: float = 100.0,
) -> Tuple[float, float, float]:
    """SPEC §9.3 [PLAN]: Paired bootstrap 95% CI cho vector hiệu số per-query."""
    if len(diffs) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    n = len(diffs)
    mean_val = float(np.mean(diffs)) * scale
    boots = []
    batch = 500
    for start in range(0, n_boot, batch):
        bs = min(batch, n_boot - start)
        idx = rng.integers(0, n, size=(bs, n))
        boots.append(diffs[idx].mean(axis=1) * scale)
    all_boots = np.concatenate(boots)
    lo, hi = np.percentile(all_boots, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def load_cer_tokenizer(preferred_name: str):
    """SPEC §9.2 [PLAN]: Tải tokenizer cố định cho CER (Qwen/Qwen2.5-7B-Instruct-AWQ)."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(preferred_name, local_files_only=True)
        return tok, preferred_name
    except Exception:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(preferred_name)
            return tok, preferred_name
        except Exception:
            return None, "whitespace_fallback"


def count_tokens(text: str, tokenizer) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return len(text.split())


def compute_cer_flags(
    sims: torch.Tensor,            # [B_ctrl, M]
    doc_tok_lens: List[int],
    index_is_target: np.ndarray,
    token_budget: int = 512,
    max_docs: int = 50,
    allow_partial: bool = True,
) -> np.ndarray:
    """SPEC §9.2 [PLAN]: Đóng gói tối đa 50 tài liệu trong 512 token, cho phép tài liệu cuối vào một phần."""
    top_order = torch.topk(sims, k=min(max_docs, sims.shape[1]), dim=-1).indices.cpu().numpy()
    cer_flags = np.zeros(len(top_order), dtype=np.float64)
    for i, doc_indices in enumerate(top_order):
        used = 0
        has_target = False
        for d_idx in doc_indices:
            if used >= token_budget:
                break
            d_len = max(1, doc_tok_lens[int(d_idx)])
            if used + d_len <= token_budget:
                used += d_len
                if index_is_target[int(d_idx)] == 1:
                    has_target = True
            else:
                if allow_partial and (token_budget - used) > 0:
                    used = token_budget
                    if index_is_target[int(d_idx)] == 1:
                        has_target = True
                break
        cer_flags[i] = 1.0 if has_target else 0.0
    return cer_flags
