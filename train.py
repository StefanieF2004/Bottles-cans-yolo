"""
Тренирање на YOLO модел (fine-tuning од претрениран модел) за 3 класи:
    0 pet_bottle, 1 aluminium_can, 2 glass_bottle

Тренира за една или повеќе големини на слика (задачата бара споредба 640 vs 832)
и за секое тренирање снима training_config.json со сè што треба за извештајот
(модел, imgsz, epochs, batch, хардвер, верзија на датасет ...).

Најдобро на Google Colab (GPU). Пример:
    python train.py --data datasets/bottles_cans/data.yaml --model yolo26n.pt --imgsz 640 832 --epochs 100

На лаптоп без GPU (бавно, само за проба):
    python train.py --imgsz 640 --epochs 5 --batch 8 --device cpu
"""
import argparse
import json
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def hardware_info(device: str) -> str:
    import torch

    if torch.cuda.is_available() and device != "cpu":
        return f"GPU: {torch.cuda.get_device_name(0)}"
    return f"CPU: {platform.processor() or platform.machine()}"


def main():
    ap = argparse.ArgumentParser(description="Тренирање YOLO за шишиња и лименки")
    ap.add_argument("--data", type=Path, default=HERE / "datasets" / "bottles_cans" / "data.yaml")
    ap.add_argument("--model", default="yolo26n.pt",
                    help="претрениран модел: yolo26n.pt (најбрз), yolo26s.pt (попрецизен), yolo11n.pt ...")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 832], help="една или повеќе големини, пр. 640 832")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16, help="-1 = автоматски според GPU меморијата")
    ap.add_argument("--patience", type=int, default=30, help="рано стопирање ако нема подобрување")
    ap.add_argument("--device", default=None, help="0 за GPU, cpu за процесор (празно = автоматски)")
    ap.add_argument("--workers", type=int, default=4, help="на Windows ако има грешка стави 0")
    ap.add_argument("--project", type=Path, default=HERE / "runs")
    ap.add_argument("--dataset-version", default=None, help="пр. 'Bottles and cans 2 v3' (за извештајот)")
    args = ap.parse_args()

    from ultralytics import YOLO, __version__ as ul_version

    data_cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    ds_version = args.dataset_version
    if ds_version is None and isinstance(data_cfg.get("roboflow"), dict):
        rf = data_cfg["roboflow"]
        ds_version = f"{rf.get('workspace')}/{rf.get('project')} v{rf.get('version')}"

    (HERE / "models").mkdir(exist_ok=True)
    summary = []
    for imgsz in args.imgsz:
        name = f"{Path(args.model).stem}_{imgsz}"
        print(f"\n===== Тренирање {name} =====")
        model = YOLO(args.model)
        t0 = time.time()
        model.train(
            data=str(args.data),
            imgsz=imgsz,
            epochs=args.epochs,
            batch=args.batch,
            patience=args.patience,
            device=args.device,
            workers=args.workers,
            project=str(args.project),
            name=name,
            exist_ok=True,
            seed=0,
            plots=True,
            # Аугментации кои помагаат за отпадоци на под/трева (се различни агли и осветлување)
            fliplr=0.5,
            flipud=0.0,
            degrees=10.0,
            hsv_v=0.4,
            mosaic=1.0,
            close_mosaic=10,
        )
        minutes = (time.time() - t0) / 60
        run_dir = Path(model.trainer.save_dir)
        best = run_dir / "weights" / "best.pt"

        # валидација на val split со најдобрите тежини
        m = YOLO(str(best)).val(data=str(args.data), imgsz=imgsz, split="val", plots=False, verbose=False)
        result = {
            "run": name,
            "model": args.model,
            "imgsz": imgsz,
            "epochs_requested": args.epochs,
            "epochs_trained": int(getattr(model.trainer, "epoch", args.epochs - 1)) + 1,
            "batch": model.trainer.batch_size if hasattr(model.trainer, "batch_size") else args.batch,
            "patience": args.patience,
            "hardware": hardware_info(str(args.device)),
            "training_minutes": round(minutes, 1),
            "dataset": str(args.data),
            "dataset_version": ds_version,
            "classes": data_cfg["names"],
            "ultralytics_version": ul_version,
            "date": datetime.now().isoformat(timespec="minutes"),
            "val_precision": round(float(m.box.mp), 4),
            "val_recall": round(float(m.box.mr), 4),
            "val_mAP50": round(float(m.box.map50), 4),
            "val_mAP50_95": round(float(m.box.map), 4),
            "weights": str(best),
        }
        (run_dir / "training_config.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.copy(best, HERE / "models" / f"{name}_best.pt")
        summary.append(result)
        print(json.dumps(result, indent=2, ensure_ascii=False))

    # споредбена табела
    lines = ["# Споредба на тренирањата (val split)", "",
             "| Run | imgsz | epochs | batch | hardware | min | P | R | mAP50 | mAP50-95 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['run']} | {r['imgsz']} | {r['epochs_trained']} | {r['batch']} | {r['hardware']} | "
                     f"{r['training_minutes']} | {r['val_precision']} | {r['val_recall']} | {r['val_mAP50']} | {r['val_mAP50_95']} |")
    text = "\n".join(lines)
    (HERE / "reports").mkdir(exist_ok=True)
    (HERE / "reports" / "training_comparison.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    best_run = max(summary, key=lambda r: r["val_mAP50_95"])
    shutil.copy(best_run["weights"], HERE / "models" / "best.pt")
    print(f"\n[OK] Најдобар: {best_run['run']} -> копиран во models/best.pt")
    print("Следен чекор: python evaluate.py --weights models/*_best.pt")


if __name__ == "__main__":
    main()
