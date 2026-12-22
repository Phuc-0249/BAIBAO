"""
Script đánh giá COCOeval thống nhất cho cả 2 nhóm (IP102 Detection).
Xuất kết quả chuẩn JSON vào: {out_dir}/{exp_name}_{model}_{seed}.json

Ví dụ chạy:
    python eval_coco.py \
        --gt /content/drive/MyDrive/IP102_Unified_Paper/01_data/test.json \
        --pred /content/preds_hybrid_retinanet_seed42.json \
        --exp_name hybrid_loss \
        --model retinanet \
        --seed 42 \
        --out_dir /content/drive/MyDrive/IP102_Unified_Paper/04_logs_metrics
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, Any

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate_coco(
    gt_path: str,
    pred_path: str,
    exp_name: str,
    model_name: str,
    seed: int,
    out_dir: str,
) -> Dict[str, Any]:
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"Không tìm thấy file Ground Truth: {gt_path}")
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"Không tìm thấy file dự đoán: {pred_path}")

    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    if not isinstance(preds, list):
        raise ValueError("File dự đoán phải là list các dict theo định dạng COCO results.")

    coco_gt = COCO(gt_path)

    if len(preds) == 0:
        print("[Cảnh báo] File dự đoán rỗng! Toàn bộ chỉ số sẽ được ghi nhận là 0.0.")
        metrics = {
            "mAP_50_95": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "APs": 0.0,
            "APm": 0.0,
            "APl": 0.0,
            "AR1": 0.0,
            "AR10": 0.0,
            "AR100": 0.0,
            "ARs": 0.0,
            "ARm": 0.0,
            "ARl": 0.0,
        }
    else:
        coco_dt = coco_gt.loadRes(preds)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats
        metrics = {
            "mAP_50_95": round(float(stats[0]) * 100, 4),
            "AP50": round(float(stats[1]) * 100, 4),
            "AP75": round(float(stats[2]) * 100, 4),
            "APs": round(float(stats[3]) * 100, 4),
            "APm": round(float(stats[4]) * 100, 4),
            "APl": round(float(stats[5]) * 100, 4),
            "AR1": round(float(stats[6]) * 100, 4),
            "AR10": round(float(stats[7]) * 100, 4),
            "AR100": round(float(stats[8]) * 100, 4),
            "ARs": round(float(stats[9]) * 100, 4),
            "ARm": round(float(stats[10]) * 100, 4),
            "ARl": round(float(stats[11]) * 100, 4),
        }

    result = {
        "exp_name": exp_name,
        "model": model_name,
        "seed": seed,
        "gt_file": os.path.basename(gt_path),
        "num_predictions": len(preds),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "metrics_percent": metrics,
    }

    os.makedirs(out_dir, exist_ok=True)
    out_filename = f"{exp_name}_{model_name}_seed{seed}.json"
    out_path = os.path.join(out_dir, out_filename)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Đã lưu kết quả đánh giá tại: {out_path}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standardized COCOeval script for IP102")
    parser.add_argument("--gt", type=str, required=True, help="Đường dẫn val.json hoặc test.json")
    parser.add_argument("--pred", type=str, required=True, help="Đường dẫn file dự đoán COCO (.json)")
    parser.add_argument("--exp_name", type=str, required=True, help="Tên thí nghiệm (vd: baseline, sam_mask, hybrid_loss, full)")
    parser.add_argument("--model", type=str, required=True, help="Tên detector (vd: retinanet, fasterrcnn)")
    parser.add_argument("--seed", type=int, required=True, help="Seed (42, 123, hoặc 2026)")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/content/drive/MyDrive/IP102_Unified_Paper/04_logs_metrics",
        help="Thư mục lưu file JSON kết quả",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_coco(
        gt_path=args.gt,
        pred_path=args.pred,
        exp_name=args.exp_name,
        model_name=args.model,
        seed=args.seed,
        out_dir=args.out_dir,
    )