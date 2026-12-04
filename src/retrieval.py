#!/usr/bin/env python3
"""
src/retrieval.py
Tiện ích truy xuất & nạp cache/checkpoint dùng chung cho GĐ4–GĐ5 (Plan v3 / SPEC v3.4):
- Phân giải đường dẫn cache (.pt) và checkpoint ACR (.pt) theo tên ngắn hoặc tên đầy đủ.
- Nạp dữ liệu theo stage ('selection' / 'confirmation'), chặn tuyệt đối truy cập 'test' ở GĐ4–GĐ5 (SPEC §0.2 quy tắc 5).
- Đọc gate_quantile_space đã khóa từ configs/dense_lock.yaml (SPEC §9.6).
- Xếp hạng dense Top-K.
"""

import os
import json
import yaml
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn.functional as F


ENCODER_SHORT_MAP = {
    "all-MiniLM-L6-v2": "minilm",
    "minilm": "minilm",
    "bge-base-en-v1.5": "bge",
    "bge": "bge",
    "e5-base-v2": "e5",
    "e5": "e5",
    "Qwen3-Embedding-0.6B": "qwen3",
    "qwen3": "qwen3",
}

ENCODER_CANONICAL_MAP = {
    "minilm": "all-MiniLM-L6-v2",
    "all-minilm-l6-v2": "all-MiniLM-L6-v2",
    "bge": "bge-base-en-v1.5",
    "bge-base-en-v1.5": "bge-base-en-v1.5",
    "e5": "e5-base-v2",
    "e5-base-v2": "e5-base-v2",
    "qwen3": "Qwen3-Embedding-0.6B",
    "qwen3-embedding-0.6b": "Qwen3-Embedding-0.6B",
}


def load_jsonl(filepath: str) -> List[Dict[str, Any]]:
    with open(filepath, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# SPEC §0.2 quy tắc 5 [PLAN]
def normalize_stage_name(stage: str, allow_test: bool = False) -> str:
    """Chuẩn hóa tên stage và raise ValueError nếu gọi 'test' ở GĐ4–GĐ5."""
    st = stage.lower().strip()
    if st in ("selection", "val"):
        return "selection"
    if st in ("confirm", "confirmation"):
        return "confirm"
    if st == "test":
        if allow_test:
            return "test"
        raise ValueError("Vi phạm SPEC §0.2 quy tắc 5: không được đánh giá trên stage='test' ở GĐ4–GĐ5!")
    raise ValueError(f"Stage không hợp lệ: {stage}")


# SPEC §9.6 [PLAN]
def load_locked_gate_quantile_space(lock_path: str = "configs/dense_lock.yaml") -> str:
    """Đọc gate_quantile_space từ configs/dense_lock.yaml; thiếu file hoặc thiếu trường thì raise."""
    if not os.path.exists(lock_path):
        raise FileNotFoundError(
            f"Chưa tìm thấy file khóa '{lock_path}'. Phải chạy evaluate_dense trước để chọn và khóa gate_quantile_space (SPEC §9.6)!"
        )
    with open(lock_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    val = cfg.get("gate_quantile_space")
    if val not in ("query", "doc"):
        raise ValueError(f"Giá trị gate_quantile_space trong '{lock_path}' không hợp lệ: {val}")
    return val


def resolve_cache_path(cache_dir: str, split_name: str, encoder_key: str) -> Optional[str]:
    """Tìm file cache .pt theo tên ngắn hoặc tên đầy đủ."""
    short = ENCODER_SHORT_MAP.get(encoder_key, ENCODER_SHORT_MAP.get(encoder_key.lower(), encoder_key))
    canonical = ENCODER_CANONICAL_MAP.get(encoder_key.lower(), encoder_key)
    candidates = [
        os.path.join(cache_dir, f"{split_name}_{short}.pt"),
        os.path.join(cache_dir, f"{split_name}_{canonical.replace('/', '_')}.pt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def resolve_transforms_cache_path(transforms_cache_dir: str, split_name: str, encoder_key: str) -> Optional[str]:
    """Tìm file transform cache .pt tạo bởi NB4a."""
    short = ENCODER_SHORT_MAP.get(encoder_key, ENCODER_SHORT_MAP.get(encoder_key.lower(), encoder_key))
    p = os.path.join(transforms_cache_dir, f"{split_name}_{short}_transforms.pt")
    return p if os.path.exists(p) else None


def resolve_ckpt_path(ckpt_dir: str, split_name: str, encoder_key: str, suffix: str = "") -> Optional[str]:
    """Tìm checkpoint ACR .pt tương ứng với split và encoder."""
    short = ENCODER_SHORT_MAP.get(encoder_key, ENCODER_SHORT_MAP.get(encoder_key.lower(), encoder_key))
    canonical = ENCODER_CANONICAL_MAP.get(encoder_key.lower(), encoder_key)
    suf = f"_{suffix.lstrip('_')}" if suffix else ""
    candidates = [
        os.path.join(ckpt_dir, f"acr_{split_name}_{short}{suf}.pt"),
        os.path.join(ckpt_dir, f"acr_{split_name}_{canonical.replace('/', '_')}{suf}.pt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def load_acr_weights(ckpt_path: str, device: str = "cpu") -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
    """Nạp ma trận A (đã chuẩn hóa hàng), head W và tau từ checkpoint ACR."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "A" in ckpt:
        A = ckpt["A"].float().to(device)
        W = ckpt["W"].float().to(device) if "W" in ckpt else None
        tau = float(ckpt.get("config", {}).get("tau", 0.1))
    elif "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
        A = F.normalize(sd["A_raw"].float().to(device), p=2, dim=-1)
        W = sd["W"].float().to(device) if "W" in sd else None
        tau = float(ckpt.get("tau", 0.1))
    else:
        raise KeyError(f"Checkpoint {ckpt_path} không có key 'A' hoặc 'model_state_dict'")
    return A, W, tau


def get_stage_data(
    cache: Dict[str, Any],
    stage: str,
    allow_test: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, List[str], List[str]]:
    """
    SPEC §0.2 quy tắc 5 [PLAN]: Trả về (q_embs, q_is_target, q_labels, q_ids).
    Raise ValueError nếu gọi với stage='test' khi allow_test=False.
    """
    norm_stage = normalize_stage_name(stage, allow_test=allow_test)
    if norm_stage == "selection":
        prefix = "val_q"
        alt = "val"
    elif norm_stage == "confirm":
        prefix = "confirm_q"
        alt = "confirm"
    else:
        prefix = "test_q"
        alt = "test"

    ids_key = f"{prefix}_ids" if f"{prefix}_ids" in cache else f"{alt}_row_ids"
    lbl_key = f"{prefix}_labels" if f"{prefix}_labels" in cache else f"{alt}_label"
    tgt_key = f"{prefix}_is_target" if f"{prefix}_is_target" in cache else f"{alt}_is_target"

    return (
        cache[f"{prefix}_embs"].float(),
        cache[tgt_key].long(),
        list(cache[lbl_key]),
        list(cache[ids_key]),
    )


def get_stage_control_labels(
    cache: Dict[str, Any],
    stage: str,
    allow_test: bool = False,
) -> List[str]:
    """SPEC §6.2 & §9.1: Lấy danh sách control_label cho truy vấn của stage."""
    norm_stage = normalize_stage_name(stage, allow_test=allow_test)
    if norm_stage == "selection":
        keys = ("val_q_control_labels", "val_control_label")
    elif norm_stage == "confirm":
        keys = ("confirm_q_control_labels", "confirm_control_label")
    else:
        keys = ("test_q_control_labels", "test_control_label")
    for k in keys:
        if k in cache:
            return list(cache[k])
    raise KeyError(f"Cache .pt thiếu trường control_label ({keys}). Hãy chạy lại encode_cache.py sau C-01!")


def get_index_control_labels(cache: Dict[str, Any]) -> List[str]:
    """SPEC §6.2 & §9.1: Lấy danh sách control_label cho index_corpus."""
    for k in ("index_control_labels", "index_control_label"):
        if k in cache:
            return list(cache[k])
    raise KeyError("Cache .pt thiếu trường 'index_control_labels'. Hãy chạy lại encode_cache.py sau C-01!")


def dense_topk_indices(q_embs: torch.Tensor, index_embs: torch.Tensor, max_k: int = 10) -> torch.Tensor:
    """Xếp hạng cosine và trả về Top-max_k indices."""
    sims = torch.matmul(F.normalize(q_embs.float(), dim=-1), F.normalize(index_embs.float(), dim=-1).t())
    return torch.topk(sims, k=min(max_k, index_embs.shape[0]), dim=-1).indices
