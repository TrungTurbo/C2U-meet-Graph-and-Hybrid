#!/usr/bin/env python3
"""
src/train_acr.py
Huấn luyện Offline Từ điển Nguyên tử ACR (Gói 2.3):
- Dữ liệu: Cache embeddings (train_q_embs, train_d_embs) từ GĐ1.
- Tự động xác định số lượng nguyên tử N theo Mục A.1.
- Optimizer AdamW (lr=1e-3), ReduceLROnPlateau (factor=0.5, patience=1 theo val total loss).
- Early stopping (patience=2), hỗ trợ max_epochs=1 (mốc tái lập A.6) hoặc max_epochs=10.
- Lưu checkpoint checkpoints/acr_<dataset>_seed<k>_<encoder>.pt với A đã chuẩn hóa hàng.
- Báo cáo đầy đủ 3 thành phần loss, triplet accuracy và mean alignment cosine.
"""

import os
import sys

# Đảm bảo import được các module cùng thư mục src dù gọi từ thư mục nào
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import argparse
import random
import hashlib
import re
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

try:
    from acr_model import ACRModel, ACRLoss, get_dictionary_size_N
    from acr_dataset import create_acr_dataloaders
except ImportError:
    from src.acr_model import ACRModel, ACRLoss, get_dictionary_size_N
    from src.acr_dataset import create_acr_dataloaders


def compute_file_sha256(filepath: str) -> str:
    """Tính SHA256 của file."""
    if not os.path.exists(filepath):
        return ""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int = 42):
    """Cố định seed trên toàn bộ thư viện phục vụ tính tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def parse_cache_name(cache_path: str) -> tuple:
    """Phân tích tên file cache thành (split_name, dataset_name, seed_tag, encoder_tag), hỗ trợ cả arxiv_multi."""
    base_name = os.path.splitext(os.path.basename(cache_path))[0]
    m = re.match(r"^(?P<dataset>.+?)_(?P<seed>seed\d+)_(?P<enc>.+)$", base_name)
    if m:
        dataset_name = m.group("dataset")
        seed_tag = m.group("seed")
        encoder_raw = m.group("enc")
    else:
        parts = base_name.split("_")
        dataset_name = parts[0]
        seed_tag = parts[1] if len(parts) > 1 else "seed1"
        encoder_raw = "_".join(parts[2:]) if len(parts) > 2 else "minilm"

    enc_aliases = {
        "all-MiniLM-L6-v2": "minilm",
        "bge-base-en-v1.5": "bge",
        "e5-base-v2": "e5",
        "Qwen3-Embedding-0.6B": "qwen3",
    }
    encoder_tag = enc_aliases.get(encoder_raw, encoder_raw)
    split_name = f"{dataset_name}_{seed_tag}"
    return split_name, dataset_name, seed_tag, encoder_tag


def train_single_unit(
    cache_path: str,
    output_dir: str = "checkpoints",
    max_epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    seed: int = 42,
    ckpt_suffix: str = ""
) -> str:
    """Huấn luyện ACR cho một unit embedding cache hoàn chỉnh."""
    os.makedirs(output_dir, exist_ok=True)
    set_seed(seed)

    print(f"\n" + "=" * 65)
    print(f"[ACR Train] Đang tải cache embedding: {cache_path}")
    print("=" * 65)

    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    q_embs = data["train_q_embs"].float()
    d_embs = data["train_d_embs"].float()
    d = q_embs.shape[1]

    # Phân tích tên split và encoder từ tên file cache (hỗ trợ cả arxiv_multi_seed<k>)
    split_name, dataset_name, seed_tag, encoder_tag = parse_cache_name(cache_path)

    N = get_dictionary_size_N(dataset_name, d)
    print(f"  - Split: {split_name} | Encoder: {encoder_tag}")
    print(f"  - Chiều biểu diễn d: {d}")
    print(f"  - Số lượng nguyên tử N: {N}")
    print(f"  - Thiết bị: {device}, Số lượng cặp huấn luyện: {len(q_embs)}")

    # Tạo DataLoader
    train_loader, val_loader, train_ds, val_ds = create_acr_dataloaders(
        q_embs=q_embs,
        d_embs=d_embs,
        val_ratio=0.1,
        batch_size=batch_size,
        seed=seed,
        device=device
    )

    model = ACRModel(d=d, N=N, tau=0.1).to(device)
    criterion = ACRLoss(mr=0.3, lambda_align=1.0, lambda_ent=0.02).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve_count = 0
    history = []

    # SHA256 file dữ liệu gốc
    split_dir = os.path.join("processed_splits", split_name)
    train_jsonl_path = os.path.join(split_dir, "train_acr.jsonl")
    train_sha256 = compute_file_sha256(train_jsonl_path)

    def _evaluate_loader(loader) -> dict:
        model.eval()
        totals = {"total": 0.0, "tri": 0.0, "align": 0.0, "ent": 0.0, "acc": 0.0, "align_cos": 0.0}
        n_batches = 0
        with torch.no_grad():
            for q_b, pos_b, neg_b in loader:
                outputs = model(q_b, pos_b, neg_b)
                loss_dict = criterion(outputs, q_b, pos_b, neg_b)
                totals["total"] += loss_dict["total_loss"].item()
                totals["tri"] += loss_dict["loss_tri"].item()
                totals["align"] += loss_dict["loss_align"].item()
                totals["ent"] += loss_dict["loss_ent"].item()
                totals["acc"] += loss_dict["triplet_acc"].item()
                totals["align_cos"] += loss_dict["mean_align_cos"].item()
                n_batches += 1
        return {k: v / max(1, n_batches) for k, v in totals.items()}

    # SPEC §7.4 [PLAN]: Epoch 0 = đánh giá trước khi huấn luyện, ghi vào history[0]
    train_ds.set_epoch(0)
    train_summary_0 = _evaluate_loader(train_loader)
    val_summary_0 = _evaluate_loader(val_loader)
    init_lr = optimizer.param_groups[0]["lr"]
    print(
        f"  Epoch [00/{max_epochs:02d}] (Pre-train) "
        f"Train Loss: {train_summary_0['total']:.4f} (tri={train_summary_0['tri']:.4f}, align={train_summary_0['align']:.4f}, ent={train_summary_0['ent']:.4f}) | "
        f"Val Loss: {val_summary_0['total']:.4f} (tri={val_summary_0['tri']:.4f}, acc={val_summary_0['acc']*100:.1f}%, align_cos={val_summary_0['align_cos']:.3f}) | "
        f"LR: {init_lr:.1e}"
    )
    history.append({
        "epoch": 0,
        "train": train_summary_0,
        "val": val_summary_0,
        "lr": init_lr,
    })

    for epoch in range(1, max_epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        train_totals = {"total": 0.0, "tri": 0.0, "align": 0.0, "ent": 0.0, "acc": 0.0, "align_cos": 0.0}
        n_train_batches = 0

        for q_b, pos_b, neg_b in train_loader:
            optimizer.zero_grad()
            outputs = model(q_b, pos_b, neg_b)
            loss_dict = criterion(outputs, q_b, pos_b, neg_b)
            loss = loss_dict["total_loss"]
            loss.backward()
            optimizer.step()

            train_totals["total"] += loss.item()
            train_totals["tri"] += loss_dict["loss_tri"].item()
            train_totals["align"] += loss_dict["loss_align"].item()
            train_totals["ent"] += loss_dict["loss_ent"].item()
            train_totals["acc"] += loss_dict["triplet_acc"].item()
            train_totals["align_cos"] += loss_dict["mean_align_cos"].item()
            n_train_batches += 1

        train_summary = {k: v / max(1, n_train_batches) for k, v in train_totals.items()}
        val_summary = _evaluate_loader(val_loader)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"  Epoch [{epoch:02d}/{max_epochs:02d}] "
            f"Train Loss: {train_summary['total']:.4f} (tri={train_summary['tri']:.4f}, align={train_summary['align']:.4f}, ent={train_summary['ent']:.4f}) | "
            f"Val Loss: {val_summary['total']:.4f} (tri={val_summary['tri']:.4f}, acc={val_summary['acc']*100:.1f}%, align_cos={val_summary['align_cos']:.3f}) | "
            f"LR: {current_lr:.1e}"
        )

        history.append({
            "epoch": epoch,
            "train": train_summary,
            "val": val_summary,
            "lr": current_lr
        })

        scheduler.step(val_summary["total"])

        # Theo dõi checkpoint tốt nhất theo val total loss trong các epoch huấn luyện (1..max_epochs)
        if val_summary["total"] < best_val_loss:
            best_val_loss = val_summary["total"]
            best_epoch = epoch
            no_improve_count = 0
            best_state = {
                "A_normalized": model.get_normalized_dictionary().detach().cpu(),
                "W": model.W.detach().cpu()
            }
        else:
            no_improve_count += 1
            if no_improve_count >= 2:
                print(f"  -> Dừng sớm (Early Stopping) tại epoch {epoch} vì Val Loss không giảm sau 2 epoch liên tiếp.")
                break

    # Nghiệm thu chuẩn: A có hàng chuẩn 1
    A_final = best_state["A_normalized"]
    norms = torch.norm(A_final, p=2, dim=-1)
    diff = (norms - 1.0).abs().max().item()
    assert diff < 1e-4, f"Lỗi: Các hàng của A chưa đạt chuẩn đơn vị! Max diff = {diff}"
    assert not torch.isnan(A_final).any(), "Phát hiện NaN trong A!"

    # Lưu checkpoint
    suffix = f"_{ckpt_suffix.lstrip('_')}" if ckpt_suffix else ""
    ckpt_filename = f"acr_{dataset_name}_{seed_tag}_{encoder_tag}{suffix}.pt"
    ckpt_path = os.path.join(output_dir, ckpt_filename)

    checkpoint_data = {
        "A": A_final,
        "W": best_state["W"],
        "config": {
            "dataset": dataset_name,
            "seed_tag": seed_tag,
            "encoder_tag": encoder_tag,
            "d": d,
            "N": N,
            "tau": 0.1,
            "mr": 0.3,
            "lambda_align": 1.0,
            "lambda_ent": 0.02,
            "lr": lr,
            "epoch0_val_loss": val_summary_0["total"],
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "train_acr_sha256": train_sha256
        },
        "history": history
    }
    torch.save(checkpoint_data, ckpt_path)
    print(f"  -> Đã lưu checkpoint thành công: {ckpt_path} (Best Epoch: {best_epoch}, Val Loss: {best_val_loss:.4f})")
    return ckpt_path


def _resolve_cache_paths(args) -> list:
    if args.cache_path:
        if not os.path.exists(args.cache_path):
            raise FileNotFoundError(f"Không tìm thấy cache file: {args.cache_path}")
        return [args.cache_path]
    if args.units:
        if len(args.units) == 1 and args.units[0].lower() == "all":
            if not os.path.isdir(args.cache_dir):
                raise FileNotFoundError(f"Không tìm thấy thư mục cache: {args.cache_dir}")
            paths = sorted(
                os.path.join(args.cache_dir, fn)
                for fn in os.listdir(args.cache_dir)
                if fn.endswith(".pt") and not fn.endswith("_transforms.pt")
            )
            if not paths:
                raise FileNotFoundError(f"Không có file cache .pt nào trong {args.cache_dir}")
            return paths
        paths = []
        for u in args.units:
            if os.path.exists(u):
                paths.append(u)
            else:
                fname = u if u.endswith(".pt") else f"{u}.pt"
                p = os.path.join(args.cache_dir, fname)
                if not os.path.exists(p):
                    raise FileNotFoundError(f"Không tìm thấy unit '{u}' tại '{p}'")
                paths.append(p)
        return paths
    raise ValueError("Phải truyền --cache_path hoặc --units (ví dụ --units all hoặc --units tofu_seed1_minilm).")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện ACR offline theo chuẩn Giai đoạn 2 (SPEC §7)")
    parser.add_argument("--cache_path", type=str, default=None, help="Đường dẫn 1 file cache .pt từ GĐ1")
    parser.add_argument("--units", nargs="+", default=None, help="Danh sách unit (vd tofu_seed1_minilm) hoặc 'all'")
    parser.add_argument("--cache_dir", "--cache-dir", dest="cache_dir", type=str, default="cache_embeddings")
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", type=str, default="checkpoints")
    parser.add_argument("--max_epochs", "--max-epochs", dest="max_epochs", type=int, default=10, help="Số epoch tối đa (1 cho mốc tái lập, 10 cho đầy đủ)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt_suffix", "--tag", dest="ckpt_suffix", type=str, default="", help="Hậu tố tùy chọn cho tên checkpoint (ví dụ ep1)")
    parser.add_argument("--overwrite", action="store_true", help="Ghi đè checkpoint hiện có")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    cache_paths = _resolve_cache_paths(args)
    print(f"[Train ACR] Số unit cần huấn luyện: {len(cache_paths)} | max_epochs={args.max_epochs} | tag='{args.ckpt_suffix}'")

    for cp in cache_paths:
        train_single_unit(
            cache_path=cp,
            output_dir=args.output_dir,
            max_epochs=args.max_epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            ckpt_suffix=args.ckpt_suffix,
        )


if __name__ == "__main__":
    main()
