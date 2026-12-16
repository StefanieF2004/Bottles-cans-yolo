"""
Вадење слики од видеа (чекор 3 од задачата): ~1 кадар во секунда, со автоматско
отфрлање на премногу заматени, премногу темни и речиси исти (дупликат) кадри.
Потоа сликите рачно ги прегледуваш и ги качуваш во Roboflow.

    python extract_frames.py --videos C:\\Videos\\hodnik.mp4 C:\\Videos\\dvor.mp4 --fps 1
    python extract_frames.py --videos C:\\Videos\\ --fps 1      # сите видеа во папка
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp"}


def ahash(img, size=16):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size, size), interpolation=cv2.INTER_AREA)
    return (g > g.mean()).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("extracted_frames"))
    ap.add_argument("--fps", type=float, default=1.0, help="колку кадри во секунда да се земат")
    ap.add_argument("--blur", type=float, default=60.0, help="минимална острина (Laplacian var); помало = заматено")
    ap.add_argument("--dark", type=float, default=35.0, help="минимална просечна осветленост 0-255")
    ap.add_argument("--dup", type=int, default=12, help="макс. разлика во hash за да се смета дупликат")
    ap.add_argument("--max-side", type=int, default=1280, help="намали ги сликите (Roboflow и така ги намалува)")
    args = ap.parse_args()

    videos = []
    for v in args.videos:
        videos += sorted(p for p in v.rglob("*") if p.suffix.lower() in VID_EXT) if v.is_dir() else [v]

    args.out.mkdir(parents=True, exist_ok=True)
    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, round(src_fps / args.fps))
        kept = blur = dark = dup = 0
        last_hash = None
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if cv2.Laplacian(gray, cv2.CV_64F).var() < args.blur:
                    blur += 1
                elif gray.mean() < args.dark:
                    dark += 1
                else:
                    hsh = ahash(frame)
                    if last_hash is not None and np.count_nonzero(hsh != last_hash) <= args.dup:
                        dup += 1
                    else:
                        last_hash = hsh
                        h, w = frame.shape[:2]
                        s = args.max_side / max(h, w)
                        if s < 1:
                            frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                        # името го содржи видеото -> полесно да ги држиш кадрите од едно видео во ист split
                        cv2.imwrite(str(args.out / f"{vid.stem}_{i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        kept += 1
            i += 1
        cap.release()
        print(f"{vid.name}: зачувани {kept}, заматени {blur}, темни {dark}, дупликати {dup}")
    print(f"\n[OK] Сликите се во {args.out.resolve()}. Прегледај ги рачно пред да ги качиш во Roboflow.")


if __name__ == "__main__":
    main()
