"""
Статистика и контрола на квалитет на датасетот (за извештајот).

Брои: слики по split, објекти по класа, слики без објекти (background / hard negatives),
многу мали кутии и сомнителни/дуплирани кутии. Резултатот се снима во reports/dataset_stats.md.

    python check_dataset.py --data datasets/bottles_cans/data.yaml
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Цели од задачата (број на слики што содржат класа)
TARGETS = {"pet_bottle": (600, 900), "aluminium_can": (600, 900), "glass_bottle": (500, 800)}
BG_TARGET = (150, 250)


def label_path_for(img: Path) -> Path:
    parts = list(img.parts)
    # .../images/xxx.jpg -> .../labels/xxx.txt
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "datasets" / "bottles_cans" / "data.yaml")
    ap.add_argument("--out", type=Path, default=HERE / "reports")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", args.data.parent))
    names = cfg["names"] if isinstance(cfg["names"], list) else [cfg["names"][k] for k in sorted(cfg["names"])]

    stats = {}
    images_with_class = Counter()
    total_bg = 0
    warnings = []
    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        img_dir = root / cfg[split]
        imgs = [p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT]
        objs = Counter()
        bg = 0
        small = 0
        for img in imgs:
            lp = label_path_for(img)
            boxes = []
            if lp.exists():
                for line in lp.read_text().splitlines():
                    v = line.split()
                    if len(v) < 5:
                        continue
                    c = int(float(v[0]))
                    xywh = list(map(float, v[1:5])) if len(v) == 5 else None
                    if xywh is None:  # полигон -> bbox
                        xs, ys = list(map(float, v[1::2])), list(map(float, v[2::2]))
                        xywh = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
                    boxes.append((c, xywh))
            if not boxes:
                bg += 1
            for c in {b[0] for b in boxes}:
                images_with_class[names[c] if c < len(names) else str(c)] += 1
            for i, (c, b) in enumerate(boxes):
                objs[names[c] if c < len(names) else str(c)] += 1
                if b[2] * b[3] < 0.0005:
                    small += 1
                for c2, b2 in boxes[i + 1:]:
                    if iou(b, b2) > 0.9:
                        warnings.append(f"{split}/{img.name}: можна дупла кутија ({names[c]} / {names[c2]})")
        total_bg += bg
        stats[split] = {"images": len(imgs), "background_images": bg, "objects": dict(objs), "tiny_boxes": small}

    total_imgs = sum(s["images"] for s in stats.values())
    lines = ["# Статистика на датасетот", "", f"Датасет: `{args.data}`", "",
             "| Split | Слики | % | Background слики | " + " | ".join(names) + " |",
             "|---|---|---|---|" + "---|" * len(names)]
    for split, s in stats.items():
        pct = 100 * s["images"] / total_imgs if total_imgs else 0
        lines.append(f"| {split} | {s['images']} | {pct:.0f}% | {s['background_images']} | "
                     + " | ".join(str(s["objects"].get(n, 0)) for n in names) + " |")
    tot_objs = Counter()
    for s in stats.values():
        tot_objs.update(s["objects"])
    lines.append(f"| **вкупно** | {total_imgs} | 100% | {total_bg} | " + " | ".join(str(tot_objs.get(n, 0)) for n in names) + " |")

    lines += ["", "## Споредба со целите од задачата", ""]
    for n, (lo, hi) in TARGETS.items():
        have = images_with_class.get(n, 0)
        mark = "OK" if have >= lo else f"фалат уште ~{lo - have}"
        lines.append(f"- {n}: {have} слики (цел {lo}-{hi}) -> {mark}")
    mark = "OK" if total_bg >= BG_TARGET[0] else f"фалат уште ~{BG_TARGET[0] - total_bg}"
    lines.append(f"- background / hard negative: {total_bg} (цел {BG_TARGET[0]}-{BG_TARGET[1]}) -> {mark}")

    if tot_objs:
        mx, mn = max(tot_objs.values()), min(tot_objs.get(n, 0) for n in names)
        if mn == 0 or mx / max(mn, 1) > 2:
            lines.append(f"\n**ВНИМАНИЕ:** класите не се балансирани ({dict(tot_objs)}). "
                         "Додади повеќе слики од класата со најмалку објекти.")
    if "test" not in stats:
        lines.append("\n**ВНИМАНИЕ:** нема test split. Направи нова верзија во Roboflow со ~70/20/10.")
    if warnings:
        lines += ["", "## Сомнителни анотации (провери ги рачно)", ""] + [f"- {w}" for w in warnings[:50]]

    text = "\n".join(lines)
    print(text)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dataset_stats.md").write_text(text, encoding="utf-8")
    (args.out / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Снимено во {args.out / 'dataset_stats.md'}")


if __name__ == "__main__":
    main()
