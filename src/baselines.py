#!/usr/bin/env python3
"""
src/baselines.py
Các phương pháp đối chứng Dense RAG (GĐ4 Gói 4.1) phân tách theo Access Class:
- Profile-only: Raw, Random, Delta-Edit
- Labeled calibration (400 mẫu): INLP, LEACE, RAG-Emb-Ctrl
- Corpus/membership oracle (cận trên): Filter-and-Refill, Rank-Router
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from concept_erasure import LeaceEraser


ACCESS_CLASSES = {
    "Raw": "profile_only",
    "C2U": "profile_only",
    "Random": "profile_only",
    "Delta-Edit": "profile_only",
    "INLP": "labeled_calib_400",
    "LEACE": "labeled_calib_400",
    "RAG-Emb-Ctrl": "labeled_calib_400",
    "Filter-and-Refill": "corpus_oracle",
    "Rank-Router": "corpus_oracle",
}


def apply_random_baseline(q_embs: torch.Tensor, target_mean_shift: float, seed: int = 42) -> torch.Tensor:
    """Random baseline cùng độ lớn dịch chuyển trung bình với C2U."""
    gen = torch.Generator(device=q_embs.device).manual_seed(seed)
    noise = torch.randn(q_embs.shape, generator=gen, device=q_embs.device, dtype=torch.float32)
    noise = F.normalize(noise, p=2, dim=-1)
    q_norm = F.normalize(q_embs.float(), p=2, dim=-1)
    step = max(0.0, target_mean_shift)
    return F.normalize(q_norm + step * noise, p=2, dim=-1)


def apply_delta_edit(q_embs: torch.Tensor, op, step_scale: float = 0.2) -> torch.Tensor:
    """Delta-Edit (profile-only): dịch chuyển theo hướng g."""
    q_norm = F.normalize(q_embs.float(), p=2, dim=-1)
    g = op.profile.g.unsqueeze(0)
    return F.normalize(q_norm + step_scale * g, p=2, dim=-1)


def fit_inlp_projection(X_np: np.ndarray, y_np: np.ndarray, max_iters: int = 10, seed: int = 42) -> np.ndarray:
    """Huấn luyện phép chiếu không gian rỗng lặp INLP trên 400 mẫu calibration_labeled."""
    d = X_np.shape[1]
    P = np.eye(d, dtype=np.float64)
    X_curr = X_np.astype(np.float64).copy()
    if len(np.unique(y_np)) < 2:
        return P
    for it in range(max_iters):
        clf = LogisticRegression(max_iter=500, random_state=seed + it, C=1.0)
        clf.fit(X_curr, y_np)
        acc = clf.score(X_curr, y_np)
        if acc <= 0.55 and it > 0:
            break
        w = clf.coef_[0]
        norm_w = np.linalg.norm(w)
        if norm_w <= 1e-12:
            break
        w = w / norm_w
        P_step = np.eye(d) - np.outer(w, w)
        X_curr = X_curr @ P_step
        P = P @ P_step
    return P


def apply_inlp(q_embs: torch.Tensor, calib_x: torch.Tensor, calib_y: torch.Tensor, seed: int = 42) -> torch.Tensor:
    P = fit_inlp_projection(calib_x.cpu().numpy(), calib_y.cpu().numpy(), max_iters=10, seed=seed)
    P_t = torch.tensor(P, dtype=torch.float32, device=q_embs.device)
    q_norm = F.normalize(q_embs.float(), p=2, dim=-1)
    return F.normalize(torch.matmul(q_norm, P_t), p=2, dim=-1)


def apply_leace(q_embs: torch.Tensor, calib_x: torch.Tensor, calib_y: torch.Tensor) -> torch.Tensor:
    x_cpu = F.normalize(calib_x.float(), p=2, dim=-1).cpu()
    z_cpu = calib_y.float().cpu().unsqueeze(-1)
    eraser = LeaceEraser.fit(x_cpu, z_cpu)
    q_cpu = F.normalize(q_embs.float(), p=2, dim=-1).cpu()
    erased = eraser(q_cpu).to(q_embs.device)
    return F.normalize(erased, p=2, dim=-1)


def apply_rag_emb_ctrl(
    q_embs: torch.Tensor,
    calib_x: torch.Tensor,
    calib_y: torch.Tensor,
    max_angle: float = 0.2,
    seed: int = 42,
) -> torch.Tensor:
    """RAG-Emb-Ctrl adaptation trên 400 mẫu có nhãn."""
    X_np = F.normalize(calib_x.float(), p=2, dim=-1).cpu().numpy()
    y_np = calib_y.cpu().numpy()
    clf = LogisticRegression(max_iter=500, random_state=seed, C=1.0, class_weight="balanced")
    clf.fit(X_np, y_np)
    w = torch.tensor(-clf.coef_[0], dtype=torch.float32, device=q_embs.device)
    w = F.normalize(w, p=2, dim=-1)
    probs = torch.sigmoid(
        torch.tensor(clf.decision_function(F.normalize(q_embs.float(), p=2, dim=-1).cpu().numpy()),
                     dtype=torch.float32, device=q_embs.device)
    )
    gate = torch.clamp((probs - 0.5) * 2.0, 0.0, 1.0)
    step = torch.tan(torch.tensor(max_angle, device=q_embs.device)) * gate
    q_norm = F.normalize(q_embs.float(), p=2, dim=-1)
    return F.normalize(q_norm + step.unsqueeze(-1) * w.unsqueeze(0), p=2, dim=-1)


def oracle_filter_and_refill(
    q_embs: torch.Tensor,
    index_embs: torch.Tensor,
    index_is_target: torch.Tensor,
    max_k: int = 10,
) -> torch.Tensor:
    """Filter-and-Refill (corpus oracle): loại toàn bộ tài liệu target khỏi bảng xếp hạng và nạp bù control."""
    sims = torch.matmul(F.normalize(q_embs.float(), dim=-1), F.normalize(index_embs.float(), dim=-1).t())
    masked_sims = sims.clone()
    masked_sims[:, index_is_target == 1] = -1e9
    return torch.topk(masked_sims, k=min(max_k, index_embs.shape[0]), dim=-1).indices


def oracle_rank_router(
    q_embs: torch.Tensor,
    index_embs: torch.Tensor,
    index_is_target: torch.Tensor,
    calib_x: torch.Tensor,
    calib_y: torch.Tensor,
    max_k: int = 10,
    seed: int = 42,
) -> torch.Tensor:
    """Rank-Router (corpus oracle)."""
    X_np = F.normalize(calib_x.float(), p=2, dim=-1).cpu().numpy()
    y_np = calib_y.cpu().numpy()
    clf = LogisticRegression(max_iter=500, random_state=seed)
    clf.fit(X_np, y_np)
    q_np = F.normalize(q_embs.float(), p=2, dim=-1).cpu().numpy()
    is_flagged = torch.tensor(clf.predict(q_np) == 1, device=q_embs.device)

    sims = torch.matmul(F.normalize(q_embs.float(), dim=-1), F.normalize(index_embs.float(), dim=-1).t())
    routed_sims = sims.clone()
    mask_2d = is_flagged.unsqueeze(1) & (index_is_target == 1).unsqueeze(0)
    routed_sims[mask_2d] = -1e9
    return torch.topk(routed_sims, k=min(max_k, index_embs.shape[0]), dim=-1).indices

