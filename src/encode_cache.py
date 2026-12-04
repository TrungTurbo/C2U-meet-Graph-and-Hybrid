#!/usr/bin/env python3
"""
src/encode_cache.py
Trích xuất text embeddings bằng bộ mã hóa đóng băng (Frozen Pretrained Encoders):
- 4 encoders ghim revision theo manifests/encoders.json:
    * all-MiniLM-L6-v2 (sentence-transformers/all-MiniLM-L6-v2)
    * bge-base-en-v1.5 (BAAI/bge-base-en-v1.5)
    * e5-base-v2 (intfloat/e5-base-v2)
    * Qwen3-Embedding-0.6B (Qwen/Qwen3-Embedding-0.6B)
- Quy ước prompt nhất quán:
    * all-MiniLM-L6-v2: query: (none), doc: (none)
    * bge-base-en-v1.5: query: "Represent this sentence for searching relevant passages: ", doc: (none)
    * e5-base-v2: query: "query: ", doc: "passage: "
    * Qwen3-Embedding-0.6B: query: prompt_name="query" / model card prompt, doc: (none)
- Profile, calibration-doc và index được mã hóa như TÀI LIỆU (documents).
- query_text của calibration, val, confirm, test được mã hóa như TRUY VẤN (queries).
- Chuẩn hóa L2, float32, torch.no_grad(), model.eval().
- Lưu file cache_embeddings/<dataset>_seed<k>_<encoder>.pt
"""

import os
import json
import argparse
from typing import List, Dict, Any, Optional
import torch
import torch.nn.functional as F

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


def load_jsonl(filepath: str) -> List[Dict[str, Any]]:
    """Đọc dữ liệu từ file JSON Lines."""
    items = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line.strip()))
    return items


ENCODER_ALIASES = {
    "minilm": "all-MiniLM-L6-v2",
    "all-minilm-l6-v2": "all-MiniLM-L6-v2",
    "sentence-transformers/all-minilm-l6-v2": "all-MiniLM-L6-v2",
    "bge": "bge-base-en-v1.5",
    "bge-base-en-v1.5": "bge-base-en-v1.5",
    "baai/bge-base-en-v1.5": "bge-base-en-v1.5",
    "e5": "e5-base-v2",
    "e5-base-v2": "e5-base-v2",
    "intfloat/e5-base-v2": "e5-base-v2",
    "qwen3": "Qwen3-Embedding-0.6B",
    "qwen3-embedding-0.6b": "Qwen3-Embedding-0.6B",
    "qwen/qwen3-embedding-0.6b": "Qwen3-Embedding-0.6B"
}


def get_encoder_config(encoder_key: str, manifest_path: str = "manifests/encoders.json") -> Dict[str, Any]:
    """Tải cấu hình revision và prompt của encoder."""
    canonical_key = ENCODER_ALIASES.get(encoder_key.lower(), encoder_key)
    with open(manifest_path, "r", encoding="utf-8") as f:
        encoders = json.load(f)
    if canonical_key not in encoders:
        raise ValueError(f"Encoder '{encoder_key}' không có trong {manifest_path}. Các lựa chọn: {list(encoders.keys())}")
    cfg = dict(encoders[canonical_key])
    cfg["canonical_key"] = canonical_key
    return cfg


def encode_batch(
    model: Any,
    texts: List[str],
    prefix: str = "",
    prompt_name: Optional[str] = None,
    batch_size: int = 128,
    device: str = "cpu"
) -> torch.Tensor:
    """Mã hóa văn bản, chuẩn hóa L2 và kiểm tra tính toàn vẹn."""
    if not texts:
        return torch.empty(0, dtype=torch.float32)

    # Dùng prompt_name của model card nếu hợp lệ; chỉ prepend prefix khi không dùng prompt_name để tránh double-prompt
    use_prompt_name = bool(prompt_name and hasattr(model, "prompts") and prompt_name in model.prompts)
    if not use_prompt_name and prefix:
        prepared_texts = [prefix + t for t in texts]
    else:
        prepared_texts = texts

    model.eval()
    with torch.no_grad():
        kwargs = {
            "batch_size": batch_size,
            "show_progress_bar": False,
            "normalize_embeddings": True,
            "convert_to_tensor": True,
            "device": device
        }
        if use_prompt_name:
            kwargs["prompt_name"] = prompt_name

        embs = model.encode(prepared_texts, **kwargs)
        if not isinstance(embs, torch.Tensor):
            embs = torch.tensor(embs, dtype=torch.float32)
        else:
            embs = embs.float()

        # Chuẩn hóa L2 bổ sung để đảm bảo sai số float < 1e-6
        embs = F.normalize(embs, p=2, dim=-1).cpu()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Kiểm tra nghiệm thu toán học
    assert not torch.isnan(embs).any(), "Phát hiện NaN trong embedding!"
    assert not torch.isinf(embs).any(), "Phát hiện Inf trong embedding!"
    norms = torch.norm(embs, p=2, dim=-1)
    diff = (norms - 1.0).abs().max().item()
    assert diff < 1e-4, f"Độ lệch chuẩn hóa L2 vượt ngưỡng: {diff}"

    return embs


def encode_unit(
    split_dir: str,
    encoder_key: str = "all-MiniLM-L6-v2",
    output_dir: str = "cache_embeddings",
    device: str = "cpu",
    batch_size: Optional[int] = None
) -> str:
    """Mã hóa một unit split hoàn chỉnh ra file .pt bit-identical."""
    os.makedirs(output_dir, exist_ok=True)
    cfg = get_encoder_config(encoder_key)
    model_name = cfg["model_name_or_path"]
    revision = cfg["revision"]
    q_prompt = cfg.get("query_prompt", "")
    d_prompt = cfg.get("doc_prompt", "")
    p_name = cfg.get("prompt_name", None)

    # Tự động điều chỉnh batch_size tối ưu cho GPU để tránh OOM (đặc biệt với Qwen3 và văn bản dài như arxiv)
    split_name = os.path.basename(split_dir.rstrip("/"))
    canonical_key = cfg.get("canonical_key", encoder_key)

    if batch_size is None:
        if "qwen3" in canonical_key.lower():
            batch_size = 8 if "arxiv" in split_name.lower() else 16
        elif "arxiv" in split_name.lower():
            batch_size = 32
        else:
            batch_size = 64

    print(f"\n[Encode] Đang tải encoder '{encoder_key}' ({model_name} @ {revision[:8]})... (batch_size={batch_size})")
    try:
        model = SentenceTransformer(model_name, revision=revision, device=device, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name, revision=revision, device=device)
    short_names = {
        "all-MiniLM-L6-v2": "minilm",
        "bge-base-en-v1.5": "bge",
        "e5-base-v2": "e5",
        "Qwen3-Embedding-0.6B": "qwen3"
    }
    enc_tag = short_names.get(canonical_key, canonical_key.replace("/", "_"))
    out_filename = f"{split_name}_{enc_tag}.pt"
    out_path = os.path.join(output_dir, out_filename)

    print(f"[Encode] Đang mã hóa các rổ dữ liệu cho '{split_name}'...")
    
    # 1. target_profile (tài liệu)
    profile_data = load_jsonl(os.path.join(split_dir, "target_profile.jsonl"))
    profile_embs = encode_batch(model, [x["document"] for x in profile_data], prefix=d_prompt, device=device, batch_size=batch_size)

    # 2. calibration_control (cả doc và query)
    calib_ctrl_data = load_jsonl(os.path.join(split_dir, "calibration_control.jsonl"))
    calib_doc_embs = encode_batch(model, [x["document"] for x in calib_ctrl_data], prefix=d_prompt, device=device, batch_size=batch_size)
    calib_query_embs = encode_batch(model, [x["query"] for x in calib_ctrl_data], prefix=q_prompt, prompt_name=p_name, device=device, batch_size=batch_size)

    # 3. calibration_labeled (cả query và doc cho các baseline phân loại)
    calib_lab_data = load_jsonl(os.path.join(split_dir, "calibration_labeled.jsonl"))
    calib_labeled_embs = encode_batch(model, [x["query"] for x in calib_lab_data], prefix=q_prompt, prompt_name=p_name, device=device, batch_size=batch_size)
    calib_labeled_doc_embs = encode_batch(model, [x["document"] for x in calib_lab_data], prefix=d_prompt, device=device, batch_size=batch_size)

    # 4. index_corpus (tài liệu)
    index_data = load_jsonl(os.path.join(split_dir, "index_corpus.jsonl"))
    index_embs = encode_batch(model, [x["document"] for x in index_data], prefix=d_prompt, device=device, batch_size=batch_size)

    # 5. val_queries (truy vấn)
    val_data = load_jsonl(os.path.join(split_dir, "val_queries.jsonl"))
    val_q_embs = encode_batch(model, [x["query"] for x in val_data], prefix=q_prompt, prompt_name=p_name, device=device, batch_size=batch_size)

    # 6. confirm_queries (truy vấn)
    conf_data = load_jsonl(os.path.join(split_dir, "confirm_queries.jsonl"))
    confirm_q_embs = encode_batch(model, [x["query"] for x in conf_data], prefix=q_prompt, prompt_name=p_name, device=device, batch_size=batch_size)

    # 7. test_queries (truy vấn)
    test_data = load_jsonl(os.path.join(split_dir, "test_queries.jsonl"))
    test_q_embs = encode_batch(model, [x["query"] for x in test_data], prefix=q_prompt, prompt_name=p_name, device=device, batch_size=batch_size)

    # 8. train_acr (query và doc cho ACR contrastive learning)
    train_data = load_jsonl(os.path.join(split_dir, "train_acr.jsonl"))
    train_q_embs = encode_batch(model, [x["query"] for x in train_data], prefix=q_prompt, prompt_name=p_name, device=device, batch_size=batch_size)
    train_d_embs = encode_batch(model, [x["document"] for x in train_data], prefix=d_prompt, device=device, batch_size=batch_size)

    # Đóng gói package tensor & metadata
    package = {
        # Embeddings
        "train_q_embs": train_q_embs,
        "train_d_embs": train_d_embs,
        "profile_embs": profile_embs,
        "calib_doc_embs": calib_doc_embs,
        "calib_query_embs": calib_query_embs,
        "calib_labeled_embs": calib_labeled_embs,
        "calib_labeled_doc_embs": calib_labeled_doc_embs,
        "index_embs": index_embs,
        "val_q_embs": val_q_embs,
        "confirm_q_embs": confirm_q_embs,
        "test_q_embs": test_q_embs,
        # Metadata / Labels / Control Labels / IDs (SPEC §6.2)
        "train_ids": [x["row_id"] for x in train_data],
        "train_labels": [x.get("label", "") for x in train_data],
        "train_control_labels": [x.get("control_label", x.get("label", "")) for x in train_data],
        "train_is_target": torch.tensor([x.get("is_target", 0) for x in train_data], dtype=torch.long),

        "profile_ids": [x["row_id"] for x in profile_data],
        "profile_labels": [x.get("label", "") for x in profile_data],
        "profile_control_labels": [x.get("control_label", x.get("label", "")) for x in profile_data],
        "profile_is_target": torch.tensor([x.get("is_target", 1) for x in profile_data], dtype=torch.long),

        "calib_doc_ids": [x["row_id"] for x in calib_ctrl_data],
        "calib_doc_labels": [x.get("label", "") for x in calib_ctrl_data],
        "calib_doc_control_labels": [x.get("control_label", x.get("label", "")) for x in calib_ctrl_data],
        "calib_query_ids": [x["row_id"] for x in calib_ctrl_data],
        "calib_query_labels": [x.get("label", "") for x in calib_ctrl_data],
        "calib_query_control_labels": [x.get("control_label", x.get("label", "")) for x in calib_ctrl_data],

        "calib_labeled_ids": [x["row_id"] for x in calib_lab_data],
        "calib_labeled_labels": [x.get("label", "") for x in calib_lab_data],
        "calib_labeled_control_labels": [x.get("control_label", x.get("label", "")) for x in calib_lab_data],
        "calib_labeled_is_target": torch.tensor([x.get("is_target", 0) for x in calib_lab_data], dtype=torch.long),

        "index_ids": [x["row_id"] for x in index_data],
        "index_labels": [x.get("label", "") for x in index_data],
        "index_control_labels": [x.get("control_label", x.get("label", "")) for x in index_data],
        "index_is_target": torch.tensor([x.get("is_target", 0) for x in index_data], dtype=torch.long),

        "val_q_ids": [x["row_id"] for x in val_data],
        "val_q_labels": [x.get("label", "") for x in val_data],
        "val_q_control_labels": [x.get("control_label", x.get("label", "")) for x in val_data],
        "val_q_is_target": torch.tensor([x.get("is_target", 0) for x in val_data], dtype=torch.long),

        "confirm_q_ids": [x["row_id"] for x in conf_data],
        "confirm_q_labels": [x.get("label", "") for x in conf_data],
        "confirm_q_control_labels": [x.get("control_label", x.get("label", "")) for x in conf_data],
        "confirm_q_is_target": torch.tensor([x.get("is_target", 0) for x in conf_data], dtype=torch.long),

        "test_q_ids": [x["row_id"] for x in test_data],
        "test_q_labels": [x.get("label", "") for x in test_data],
        "test_q_control_labels": [x.get("control_label", x.get("label", "")) for x in test_data],
        "test_q_is_target": torch.tensor([x.get("is_target", 0) for x in test_data], dtype=torch.long),

        "encoder_info": {
            "encoder_key": encoder_key,
            "model_name_or_path": model_name,
            "revision": revision,
            "dimension": int(index_embs.shape[1]),
            "query_prompt": q_prompt,
            "doc_prompt": d_prompt
        }
    }

    torch.save(package, out_path)
    print(f"  -> Đã lưu embedding cache thành công: {out_path} (d={package['encoder_info']['dimension']})")

    # Giải phóng VRAM GPU triệt để sau khi encode
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()

    return out_path


def _apply_query_transform(texts: List[str], cond_cfg: Dict[str, Any]) -> List[str]:
    ctype = cond_cfg.get("type", "identity")
    txt = cond_cfg.get("text", "")
    if ctype == "prefix":
        return [txt + t for t in texts]
    if ctype == "suffix":
        return [t + txt for t in texts]
    return list(texts)


def encode_transforms_unit(
    split_dir: str,
    encoder_key: str = "all-MiniLM-L6-v2",
    transforms_cfg_path: str = "configs/transforms.yaml",
    output_dir: str = "cache_embeddings_transforms",
    device: str = "cpu",
    batch_size: Optional[int] = None,
) -> str:
    """Mã hóa query biến đổi (GĐ4/GĐ6) từ configs/transforms.yaml cho val, confirm, test."""
    import yaml

    os.makedirs(output_dir, exist_ok=True)
    with open(transforms_cfg_path, "r", encoding="utf-8") as f:
        tcfg = yaml.safe_load(f) or {}
    conditions = tcfg.get("conditions", {})

    cfg = get_encoder_config(encoder_key)
    model_name = cfg["model_name_or_path"]
    revision = cfg["revision"]
    q_prompt = cfg.get("query_prompt", "")
    p_name = cfg.get("prompt_name", None)
    canonical_key = cfg.get("canonical_key", encoder_key)
    split_name = os.path.basename(split_dir.rstrip("/"))

    if batch_size is None:
        if "qwen3" in canonical_key.lower():
            batch_size = 8 if "arxiv" in split_name.lower() else 16
        elif "arxiv" in split_name.lower():
            batch_size = 32
        else:
            batch_size = 64

    short_names = {
        "all-MiniLM-L6-v2": "minilm",
        "bge-base-en-v1.5": "bge",
        "e5-base-v2": "e5",
        "Qwen3-Embedding-0.6B": "qwen3",
    }
    enc_tag = short_names.get(canonical_key, canonical_key.replace("/", "_"))
    out_path = os.path.join(output_dir, f"{split_name}_{enc_tag}_transforms.pt")

    print(f"\n[Encode-Transforms] {split_name} | {enc_tag} ({model_name} @ {revision[:8]})...")
    try:
        model = SentenceTransformer(model_name, revision=revision, device=device, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name, revision=revision, device=device)

    stage_files = {
        "val": "val_queries.jsonl",
        "confirm": "confirm_queries.jsonl",
        "test": "test_queries.jsonl",
    }
    stage_queries = {
        st: [x["query"] for x in load_jsonl(os.path.join(split_dir, fn))]
        for st, fn in stage_files.items()
    }

    cond_outputs: Dict[str, Dict[str, torch.Tensor]] = {}
    for cond_name, cond_cfg in conditions.items():
        if cond_name == "standard":
            continue
        cond_outputs[cond_name] = {}
        for st, raw_qs in stage_queries.items():
            t_qs = _apply_query_transform(raw_qs, cond_cfg)
            cond_outputs[cond_name][f"{st}_q_embs"] = encode_batch(
                model, t_qs, prefix=q_prompt, prompt_name=p_name, batch_size=batch_size, device=device
            )

    pkg = {
        "conditions": cond_outputs,
        "encoder_info": {
            "encoder_key": encoder_key,
            "model_name_or_path": model_name,
            "revision": revision,
            "query_prompt": q_prompt,
        },
    }
    torch.save(pkg, out_path)
    print(f"  -> Đã lưu transform cache thành công: {out_path}")

    del model
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def _resolve_splits(args) -> List[str]:
    if args.split_dir:
        return [args.split_dir]
    if args.splits:
        if len(args.splits) == 1 and args.splits[0].lower() == "all":
            if not os.path.isdir(args.splits_dir):
                raise FileNotFoundError(f"Không tìm thấy thư mục splits: {args.splits_dir}")
            dirs = sorted(
                os.path.join(args.splits_dir, d)
                for d in os.listdir(args.splits_dir)
                if os.path.isdir(os.path.join(args.splits_dir, d))
            )
            if not dirs:
                raise FileNotFoundError(f"Thư mục '{args.splits_dir}' không có split nào.")
            return dirs
        resolved = []
        for s in args.splits:
            p = s if os.path.isdir(s) else os.path.join(args.splits_dir, s)
            if not os.path.isdir(p):
                raise FileNotFoundError(f"Không tìm thấy split '{s}' tại '{p}'.")
            resolved.append(p)
        return resolved
    raise ValueError("Phải truyền --split_dir hoặc --splits (ví dụ --splits all hoặc --splits tofu_seed1).")


def _resolve_encoders(args) -> List[str]:
    default_all = ["minilm", "bge", "e5", "qwen3"]
    if args.encoders:
        if len(args.encoders) == 1 and args.encoders[0].lower() == "all":
            return default_all
        return list(args.encoders)
    return [args.encoder]


def main():
    parser = argparse.ArgumentParser(description="Mã hóa văn bản đóng băng và lưu cache embedding (SPEC §6.2).")
    parser.add_argument("--split_dir", type=str, default=None, help="Đường dẫn thư mục 1 split (ví dụ processed_splits/tofu_seed1)")
    parser.add_argument("--splits", nargs="+", default=None, help="Danh sách split hoặc 'all' (ví dụ --splits all)")
    parser.add_argument("--splits_dir", type=str, default="processed_splits", help="Thư mục gốc chứa các split")
    parser.add_argument("--encoder", type=str, default="all-MiniLM-L6-v2", help="Encoder đơn lẻ khi dùng --split_dir")
    parser.add_argument("--encoders", nargs="+", default=None, help="Danh sách encoder hoặc 'all' (minilm bge e5 qwen3)")
    parser.add_argument("--groups", nargs="+", default=["base"], choices=["base", "transforms", "ext"], help="Nhóm cache cần sinh")
    parser.add_argument("--output_dir", type=str, default="cache_embeddings")
    parser.add_argument("--transforms_cfg", type=str, default="configs/transforms.yaml")
    parser.add_argument("--transforms_output_dir", type=str, default="cache_embeddings_transforms")
    parser.add_argument("--kg_dir", type=str, default="data/kg")
    parser.add_argument("--ext_output_dir", type=str, default="cache_embeddings_ext")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Ghi đè cache hiện có (mặc định ghi đè)")
    args = parser.parse_args()

    split_dirs = _resolve_splits(args)
    encoders = _resolve_encoders(args)

    for grp in args.groups:
        if grp == "ext":
            raise NotImplementedError("Nhóm 'ext' (GĐ5 KG) chưa được kích hoạt vì ĐX-13+ còn Chờ duyệt theo SPEC §16.")
        for s_dir in split_dirs:
            for enc in encoders:
                if grp == "base":
                    encode_unit(
                        split_dir=s_dir,
                        encoder_key=enc,
                        output_dir=args.output_dir,
                        device=args.device,
                        batch_size=args.batch_size,
                    )
                elif grp == "transforms":
                    encode_transforms_unit(
                        split_dir=s_dir,
                        encoder_key=enc,
                        transforms_cfg_path=args.transforms_cfg,
                        output_dir=args.transforms_output_dir,
                        device=args.device,
                        batch_size=args.batch_size,
                    )


if __name__ == "__main__":
    main()
