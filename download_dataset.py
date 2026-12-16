"""
Преземање на датасетот од Roboflow во YOLO формат.

API клучот НЕ се пишува во кодот. Се чита од променливата на околина
ROBOFLOW_API_KEY (или од датотеката .env во оваа папка).

Пример:
    python download_dataset.py --workspace bottles-and-cans --project bottles-and-cans-2 --version 1

Ако веќе имаш симнато ZIP од Roboflow (Export -> YOLOv8 / YOLO11 / YOLO26),
наместо ова користи:
    python download_dataset.py --zip C:\\Users\\Stefi\\Downloads\\Bottles-and-cans-2.v1i.yolov8.zip
"""
import argparse
import os
import sys
import zipfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXPECTED_CLASSES = ["pet_bottle", "aluminium_can", "glass_bottle"]


def load_dotenv(path: Path) -> None:
    """Многу едноставно читање на .env (KEY=VALUE), без дополнителни пакети."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def fix_data_yaml(dataset_dir: Path) -> Path:
    """Roboflow пишува релативни патеки (../train/images) што често не работат.
    Ги препишуваме со апсолутна патека за да работи и на Windows и на Colab."""
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        sys.exit(f"[ГРЕШКА] Не најдов data.yaml во {dataset_dir}")
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))

    splits = {}
    for key, candidates in {
        "train": ["train/images", "images/train"],
        "val": ["valid/images", "val/images", "images/val", "images/valid"],
        "test": ["test/images", "images/test"],
    }.items():
        for c in candidates:
            if (dataset_dir / c).is_dir():
                splits[key] = c
                break

    if "train" not in splits or "val" not in splits:
        sys.exit("[ГРЕШКА] Датасетот нема train и valid папки. Провери го export-от од Roboflow.")
    if "test" not in splits:
        print("[ВНИМАНИЕ] Нема test split! За евалуација ти треба test дел (10%).\n"
              "  Во Roboflow: Generate -> Train/Test Split -> постави ~70/20/10 и направи нова верзија.")

    names = data.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]

    # Roboflow ги подредува класите по азбучен ред (aluminium_can, glass_bottle, pet_bottle).
    # Задачата бара 0 pet_bottle, 1 aluminium_can, 2 glass_bottle -> ги пренумерираме labels.
    if names != EXPECTED_CLASSES and sorted(n.lower() for n in names) == sorted(EXPECTED_CLASSES):
        remap = {i: EXPECTED_CLASSES.index(n.lower()) for i, n in enumerate(names)}
        n_files = 0
        for split_dir in splits.values():
            lbl_dir = dataset_dir / split_dir.replace("images", "labels")
            for txt in lbl_dir.glob("*.txt"):
                out_lines = []
                for line in txt.read_text().splitlines():
                    v = line.split()
                    if v:
                        v[0] = str(remap[int(float(v[0]))])
                        out_lines.append(" ".join(v))
                txt.write_text("\n".join(out_lines) + ("\n" if out_lines else ""))
                n_files += 1
        print(f"[OK] Класите се пренумерирани по редоследот од задачата ({n_files} label датотеки): {EXPECTED_CLASSES}")
        names = list(EXPECTED_CLASSES)

    new = {"path": str(dataset_dir.resolve()).replace("\\", "/"), **splits,
           "nc": len(names), "names": names}
    for k in ("roboflow",):
        if k in data:
            new[k] = data[k]
    data_yaml.write_text(yaml.safe_dump(new, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print(f"[OK] data.yaml е поправен: {data_yaml}")
    print(f"     класи: {names}")
    if names != EXPECTED_CLASSES:
        print(f"[ВНИМАНИЕ] Задачата бара точно овие 3 класи: {EXPECTED_CLASSES}\n"
              f"  Твојот датасет има: {names}\n"
              "  Во Roboflow преименувај ги/спои ги класите (Classes -> Rename / Modify Classes),\n"
              "  направи нова верзија и симни ја повторно.")
    return data_yaml


def from_roboflow(workspace: str, project: str, version: int, fmt: str, out: Path) -> Path:
    load_dotenv(HERE / ".env")
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit("[ГРЕШКА] Нема ROBOFLOW_API_KEY.\n"
                 "  Направи датотека .env (копирај ја .env.example) и стави го клучот таму,\n"
                 "  или во PowerShell:  $env:ROBOFLOW_API_KEY=\"твојот_клуч\"")
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    ds = rf.workspace(workspace).project(project).version(version).download(fmt, location=str(out), overwrite=True)
    return Path(ds.location)


def from_zip(zip_path: Path, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)
    # понекогаш zip-от има уште една папка внатре
    if not (out / "data.yaml").exists():
        inner = [p.parent for p in out.rglob("data.yaml")]
        if inner:
            return inner[0]
    return out


def main():
    ap = argparse.ArgumentParser(description="Преземи го датасетот од Roboflow")
    ap.add_argument("--workspace", default="bottles-and-cans", help="ID на workspace во Roboflow")
    ap.add_argument("--project", default="bottles-and-cans-2", help="ID на проектот (од URL-то)")
    ap.add_argument("--version", type=int, default=1, help="број на верзијата во Roboflow")
    ap.add_argument("--format", default="yolov8", help="формат за export (yolov8 работи за сите Ultralytics модели)")
    ap.add_argument("--zip", type=Path, help="наместо API: патека до веќе симнат ZIP од Roboflow")
    ap.add_argument("--out", type=Path, default=HERE / "datasets" / "bottles_cans")
    args = ap.parse_args()

    if args.zip:
        ds_dir = from_zip(args.zip, args.out)
    else:
        ds_dir = from_roboflow(args.workspace, args.project, args.version, args.format, args.out)

    data_yaml = fix_data_yaml(ds_dir)
    print("\nСледен чекор:")
    print(f"  python check_dataset.py --data \"{data_yaml}\"")


if __name__ == "__main__":
    main()
