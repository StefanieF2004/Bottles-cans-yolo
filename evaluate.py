"""
Евалуација на истренираниот модел на TEST делот од датасетот (кој не е користен при тренирање).

Што прави:
  1. Ultralytics метрики: precision, recall, mAP50, mAP50-95 по класа и вкупно
     + confusion matrix слика (во runs/eval/...).
  2. Сопствено броење на прагот на доверба (--conf) како во примерот од задачата:
     вистински објекти, детектирани, промашени (missed), лажни детекции,
     погрешни класи (пр. glass_bottle -> pet_bottle) + confusion matrix.
  3. Ги снима сликите со грешки (зелено = точно, црвено = грешка, сино = промашен) за
     визуелна проверка и за "examples of failed detections" во извештајот.

Може да споредиш повеќе модели (пр. 640 vs 832):
    python evaluate.py --weights models/yolo26n_640_best.pt models/yolo26n_832_best.pt --conf 0.4
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_labels(img_path: Path, w: int, h: int):
    parts = list(img_path.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    lp = Path(*parts).with_suffix(".txt")
    out = []
    if lp.exists():
        for line in lp.read_text().splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c = int(float(v[0]))
            if len(v) == 5:
                x, y, bw, bh = map(float, v[1:5])
            else:  # полигон
                xs, ys = list(map(float, v[1::2])), list(map(float, v[2::2]))
                x, y, bw, bh = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)
            out.append((c, [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
    return out


def box_iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gts, preds, iou_thr):
    """Greedy поврзување (без оглед на класа), по доверба. Враќа листа на парови."""
    used = set()
    pairs = []  # (gt_cls or None, pred_cls or None, gt_box, pred_box, conf)
    for pc, conf, pb in sorted(preds, key=lambda p: -p[1]):
        best_j, best_iou = -1, iou_thr
        for j, (gc, gb) in enumerate(gts):
            if j in used:
                continue
            i = box_iou(gb, pb)
            if i >= best_iou:
                best_j, best_iou = j, i
        if best_j >= 0:
            used.add(best_j)
            pairs.append((gts[best_j][0], pc, gts[best_j][1], pb, conf))
        else:
            pairs.append((None, pc, None, pb, conf))
    for j, (gc, gb) in enumerate(gts):
        if j not in used:
            pairs.append((gc, None, gb, None, 0.0))
    return pairs


def save_confusion_png(cm, labels, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Предвидено (predicted)")
    ax.set_ylabel("Вистинско (true)")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_one(weights: Path, data_yaml: Path, split: str, conf: float, iou_thr: float, imgsz, out_root: Path):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if imgsz is None:
        imgsz = (getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 640)
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg["names"] if isinstance(cfg["names"], list) else [cfg["names"][k] for k in sorted(cfg["names"])]
    nc = len(names)
    out = out_root / f"{weights.stem}_{split}"
    (out / "errors").mkdir(parents=True, exist_ok=True)

    # ---------- 1. стандардни Ultralytics метрики ----------
    print(f"\n===== {weights.name} | split={split} | imgsz={imgsz} =====")
    m = model.val(data=str(data_yaml), split=split, imgsz=imgsz, plots=True,
                  project=str(out_root), name=f"{weights.stem}_{split}_ultralytics", exist_ok=True, verbose=False)
    per_class = []
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        per_class.append({"class": names[int(c)], "precision": round(float(p), 4), "recall": round(float(r), 4),
                          "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)})
    overall = {"class": "ВКУПНО (all)", "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
               "mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4)}
    speed = m.speed  # ms по слика

    # ---------- 2. броење на конкретен праг ----------
    img_dir = Path(cfg.get("path", data_yaml.parent)) / cfg[split]
    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
    cm = np.zeros((nc + 1, nc + 1), dtype=int)  # последен ред/колона = background
    rows = []
    totals = {"actual": 0, "detected": 0, "correct": 0, "missed": 0, "false": 0, "misclassified": 0}
    for res in model.predict([str(p) for p in images], conf=conf, imgsz=imgsz, stream=True, verbose=False):
        img_path = Path(res.path)
        h, w = res.orig_shape
        gts = read_labels(img_path, w, h)
        preds = [(int(c), float(s), b.tolist()) for c, s, b in
                 zip(res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.xyxy.cpu().numpy())]
        pairs = match(gts, preds, iou_thr)
        r = {"image": img_path.name, "actual": len(gts), "detected": len(preds), "correct": 0,
             "missed": 0, "false": 0, "misclassified": 0, "details": []}
        for gc, pc, gb, pb, s in pairs:
            gi = nc if gc is None else gc
            pi = nc if pc is None else pc
            cm[gi, pi] += 1
            if gc is not None and pc is not None:
                if gc == pc:
                    r["correct"] += 1
                else:
                    r["misclassified"] += 1
                    r["details"].append(f"{names[gc]} означено како {names[pc]}")
            elif gc is None:
                r["false"] += 1
            else:
                r["missed"] += 1
        for k in totals:
            totals[k] += r[k]
        rows.append(r)

        if r["missed"] or r["false"] or r["misclassified"]:
            img = res.orig_img.copy()
            for gc, pc, gb, pb, s in pairs:
                if pb is not None:
                    ok = gc is not None and gc == pc
                    col = (0, 200, 0) if ok else (0, 0, 255)
                    x1, y1, x2, y2 = map(int, pb)
                    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                    txt = f"{names[pc]} {s:.2f}" + ("" if ok else (f" (true: {names[gc]})" if gc is not None else " (FALSE)"))
                    cv2.putText(img, txt, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                else:
                    x1, y1, x2, y2 = map(int, gb)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 120, 0), 2)
                    cv2.putText(img, f"MISSED {names[gc]}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 2)
            cv2.imwrite(str(out / "errors" / img_path.name), img)

    labels = names + ["background"]
    save_confusion_png(cm, labels, out / "confusion_matrix_conf.png", f"{weights.stem}, conf={conf}, IoU={iou_thr}")

    # по-класа P/R на избраниот праг
    at_conf = []
    for c in range(nc):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        at_conf.append({"class": names[c], "TP": int(tp), "FP": int(fp), "FN": int(fn),
                        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0})

    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["image", "actual", "detected", "correct", "missed", "false", "misclassified", "details"])
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "details": "; ".join(r["details"])})

    report = {"weights": str(weights), "split": split, "imgsz": imgsz, "conf_threshold": conf, "iou_threshold": iou_thr,
              "num_images": len(images), "ultralytics_per_class": per_class, "ultralytics_overall": overall,
              "at_conf_per_class": at_conf, "counting_totals": totals, "confusion_matrix": cm.tolist(),
              "confusion_labels": labels, "speed_ms_per_image": speed}
    (out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [f"## {weights.name} (imgsz={imgsz}, split={split}, {len(images)} слики)", "",
          "### Метрики (Ultralytics, mAP е независен од прагот)", "",
          "| Класа | Precision | Recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
    for r in per_class + [overall]:
        md.append(f"| {r['class']} | {r['precision']} | {r['recall']} | {r['mAP50']} | {r['mAP50_95']} |")
    md += ["", f"### Броење на праг на доверба conf = {conf} (IoU >= {iou_thr})", "",
           "| Класа | TP | FP | FN | Precision | Recall |", "|---|---|---|---|---|---|"]
    for r in at_conf:
        md.append(f"| {r['class']} | {r['TP']} | {r['FP']} | {r['FN']} | {r['precision']} | {r['recall']} |")
    md += ["", "```",
           f"Вистински објекти (actual):   {totals['actual']}",
           f"Детектирани (detected):       {totals['detected']}",
           f"Точни (correct):              {totals['correct']}",
           f"Промашени (missed):           {totals['missed']}",
           f"Лажни детекции (false):       {totals['false']}",
           f"Погрешна класа (misclass.):   {totals['misclassified']}", "```", "",
           "### Confusion matrix (редови = вистинско, колони = предвидено)", "",
           "| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for i, l in enumerate(labels):
        md.append(f"| **{l}** | " + " | ".join(str(v) for v in cm[i]) + " |")
    md += ["", f"Брзина: {speed.get('inference', 0):.1f} ms/слика inference на овој хардвер.",
           f"Слики со грешки: `{out / 'errors'}`  |  Ultralytics графици: `{Path(m.save_dir)}`", ""]
    text = "\n".join(md)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return report, text


def main():
    ap = argparse.ArgumentParser(description="Евалуација на test split")
    ap.add_argument("--weights", nargs="+", default=[str(HERE / "models" / "best.pt")],
                    help="една или повеќе .pt датотеки (дозволено и models/*_best.pt)")
    ap.add_argument("--data", type=Path, default=HERE / "datasets" / "bottles_cans" / "data.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--conf", type=float, default=0.4, help="праг на доверба (истиот како во апликацијата)")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU за да се смета детекцијата за точна")
    ap.add_argument("--imgsz", type=int, default=None, help="празно = истата големина како при тренирање")
    ap.add_argument("--out", type=Path, default=HERE / "reports" / "eval")
    args = ap.parse_args()

    weights = []
    for w in args.weights:  # PowerShell не ги проширува * сам
        weights += [Path(p) for p in sorted(glob.glob(w))] or [Path(w)]
    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    if args.split not in cfg:
        raise SystemExit(f"[ГРЕШКА] data.yaml нема '{args.split}' split. Направи test split во Roboflow (70/20/10).")

    args.out.mkdir(parents=True, exist_ok=True)
    texts, summary = [], []
    for w in weights:
        rep, text = evaluate_one(w, args.data, args.split, args.conf, args.iou, args.imgsz, args.out)
        texts.append(text)
        o = rep["ultralytics_overall"]
        summary.append(f"| {w.name} | {rep['imgsz']} | {o['precision']} | {o['recall']} | {o['mAP50']} | {o['mAP50_95']} | "
                       f"{rep['speed_ms_per_image'].get('inference', 0):.1f} |")
    full = ["# Евалуација на test split", "",
            "| Модел | imgsz | P | R | mAP50 | mAP50-95 | ms/слика |", "|---|---|---|---|---|---|---|"] + summary + [""] + texts
    (args.out / "evaluation_report.md").write_text("\n".join(full), encoding="utf-8")
    print(f"\n[OK] Целосен извештај: {args.out / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()
