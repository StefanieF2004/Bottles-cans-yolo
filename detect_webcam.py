"""
Апликација во реално време: детекција и броење на PET шишиња, лименки и стаклени шишиња
од веб-камера (или од видео датотека).

    python detect_webcam.py                          # models/best.pt, камера 0
    python detect_webcam.py --weights models/yolo26n_832_best.pt --conf 0.5
    python detect_webcam.py --source 1               # друга (USB) камера
    python detect_webcam.py --source test_video.mp4  # видео наместо камера

Тастери (кликни на прозорецот прво):
    q / ESC  - излез (чисто ја затвора камерата)
    + / -    - зголеми / намали ги СИТЕ прагови на доверба за 0.05

Посебен праг по класа (стандардно: PET 0.80, лименка 0.95, стакло 0.90):
    python detect_webcam.py --source 1 --class-conf pet_bottle=0.8,aluminium_can=0.95,glass_bottle=0.9
    s        - screenshot во screenshots/
    l        - вклучи/исклучи CSV лог (logs/)
    r        - вклучи/исклучи снимање видео (recordings/)
    p / SPACE - пауза
    h        - скриј/покажи помош
"""
import argparse
import csv
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent

# Бои (BGR) и убави имиња по класа
STYLE = {
    "pet_bottle": ((255, 170, 0), "PET bottle"),
    "aluminium_can": ((60, 60, 230), "Can"),
    "glass_bottle": ((60, 200, 60), "Glass bottle"),
}
PANEL_LABELS = [("pet_bottle", "PET bottles"), ("aluminium_can", "Cans"), ("glass_bottle", "Glass")]


def style_for(name: str, idx: int):
    if name in STYLE:
        return STYLE[name]
    rng = np.random.default_rng(idx)
    return tuple(int(v) for v in rng.integers(80, 255, 3)), name


def draw_label(img, text, x, y, color):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y = max(th + base + 2, y)
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


class MjpegReader:
    """Чита MJPEG стрим (DroidCam / IP Webcam) директно преку HTTP, кога OpenCV не успева."""
    def __init__(self, url):
        self.url = url
        self._connect()

    def _connect(self):
        import requests
        url = self.url
        self.buf = b""
        try:
            self.r = requests.get(url, stream=True, timeout=5)
            self.it = self.r.iter_content(chunk_size=4096)
            self.ok = self.r.status_code == 200
        except Exception as e:
            print(f"[ГРЕШКА] HTTP: {e}")
            self.ok = False

    def isOpened(self):
        return self.ok

    def read(self):
        for attempt in range(5):
            ok, frame = self._read_once()
            if ok:
                return ok, frame
            print(f"[INFO] Стримот прекина, повторно поврзување ({attempt + 1}/5)...")
            self.release()
            time.sleep(3)
            self._connect()
        return False, None

    def _read_once(self):
        if not self.ok:
            return False, None
        try:
            while True:
                a = self.buf.find(b"\xff\xd8")
                b = self.buf.find(b"\xff\xd9", a + 2) if a != -1 else -1
                if a != -1 and b != -1:
                    jpg, self.buf = self.buf[a:b + 2], self.buf[b + 2:]
                    frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        return True, frame
                    continue
                self.buf += next(self.it)
                if len(self.buf) > 5_000_000:
                    self.buf = self.buf[-1_000_000:]
        except Exception as e:
            print(f"[ГРЕШКА] Читање од стримот: {type(e).__name__}: {e} | примени бајти: {self.buf[:120]!r}")
            return False, None

    def release(self):
        try:
            self.r.close()
        except Exception:
            pass


def open_source(src: str, width: int, height: int):
    if src.isdigit():
        idx = int(src)
        # На Windows DirectShow се отвора побрзо и посигурно
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") and __import__("os").name == "nt" \
            else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        if src.startswith("http"):
            # DroidCam прифаќа само една врска, затоа одиме директно преку HTTP
            cap = MjpegReader(src)
        else:
            cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"[ГРЕШКА] Не можам да ја отворам камерата/видеото '{src}'. "
                         "Пробај --source 1, затвори Zoom/Teams/Camera апликација, или провери дозволи за камера во Windows.")
    return cap


def main():
    ap = argparse.ArgumentParser(description="Детекција и броење во реално време")
    ap.add_argument("--weights", default=str(HERE / "models" / "best.pt"))
    ap.add_argument("--source", default="0", help="број на камера (0, 1, ...) или патека до видео")
    ap.add_argument("--conf", type=float, default=0.4,
                    help="праг за класите што не се наведени во --class-conf")
    ap.add_argument("--class-conf", default="pet_bottle=0.85,aluminium_can=0.92,glass_bottle=0.8",
                    help="посебен праг по класа, пр. pet_bottle=0.8,aluminium_can=0.95,glass_bottle=0.9 "
                         "(празно \"\" = ист праг --conf за сите)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=None, help="празно = истата големина како при тренирање")
    ap.add_argument("--device", default=None, help="cpu, 0 (GPU) ... празно = автоматски")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--smooth", type=int, default=5,
                    help="броењето е медијана од последните N кадри (помалку треперење). 1 = без")
    ap.add_argument("--log", action="store_true", help="почни веднаш со CSV лог")
    args = ap.parse_args()

    from ultralytics import YOLO

    if not Path(args.weights).exists():
        raise SystemExit(f"[ГРЕШКА] Не постои {args.weights}. Стави ја истренираната best.pt во папката models/.")
    model = YOLO(args.weights)
    imgsz = args.imgsz or (getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 640)
    names = model.names  # {0: 'pet_bottle', ...}
    print(f"[OK] Модел: {args.weights} | класи: {list(names.values())} | imgsz={imgsz}")

    cap = open_source(args.source, args.width, args.height)
    win = "Bottles & Cans detector  (q = quit, +/- = conf, s = screenshot, h = help)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    # праг по класа: {class_id: праг}
    base_conf = {i: args.conf for i in names}
    name_to_id = {n: i for i, n in names.items()}
    for item in filter(None, (x.strip() for x in args.class_conf.split(","))):
        try:
            k, v = item.split("=")
            base_conf[name_to_id[k.strip()]] = float(v)
        except (ValueError, KeyError):
            raise SystemExit(f"[ГРЕШКА] Неважечко --class-conf '{item}'. Класите се: {list(names.values())}")
    offset = 0.0  # +/- ги поместува сите прагови заедно

    def thr(i):
        return min(0.99, max(0.05, base_conf[i] + offset))

    print("[OK] Прагови: " + ", ".join(f"{names[i]}={thr(i):.2f}" for i in names))
    history = deque(maxlen=max(1, args.smooth))
    fps_ema = None
    paused, show_help = False, True
    log_file = log_writer = None
    video_writer = None
    frame = None
    t_prev = time.perf_counter()

    def toggle_log():
        nonlocal log_file, log_writer
        if log_file:
            log_file.close()
            log_file = log_writer = None
            print("[LOG] исклучен")
            return
        (HERE / "logs").mkdir(exist_ok=True)
        path = HERE / "logs" / f"detections_{datetime.now():%Y%m%d_%H%M%S}.csv"
        log_file = open(path, "w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["time", "fps", "conf_threshold"] + [n for n, _ in PANEL_LABELS] + ["total", "detections"])
        print(f"[LOG] снимам во {path}")

    if args.log:
        toggle_log()

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("[INFO] Крај на видеото или камерата престана да праќа слика.")
                    break

                # моделот се пушта со најнискиот праг, па филтрираме посебно за секоја класа
                res = model.predict(frame, conf=min(thr(i) for i in names), iou=args.iou, imgsz=imgsz, device=args.device, verbose=False)[0]
                counts = Counter()
                dets = []
                vis = frame.copy()
                for box, c, s in zip(res.boxes.xyxy.cpu().numpy().astype(int),
                                     res.boxes.cls.cpu().numpy().astype(int),
                                     res.boxes.conf.cpu().numpy()):
                    if s < thr(int(c)):
                        continue
                    name = names[int(c)]
                    color, pretty = style_for(name, int(c))
                    counts[name] += 1
                    dets.append(f"{name}:{s:.2f}")
                    x1, y1, x2, y2 = box
                    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
                    draw_label(vis, f"{pretty} {s:.0%}", x1, y1, color)

                # измазнување на броењето (медијана од последните N кадри)
                history.append(counts)
                smooth = {n: int(np.median([h.get(n, 0) for h in history])) for n in names.values()}
                total = sum(smooth.values())

                now = time.perf_counter()
                fps = 1.0 / max(now - t_prev, 1e-6)
                t_prev = now
                fps_ema = fps if fps_ema is None else 0.9 * fps_ema + 0.1 * fps

                # ---- долен панел со броење (како во примерот од задачата) ----
                h, w = vis.shape[:2]
                panel_h = 80
                canvas = np.zeros((h + panel_h, w, 3), dtype=np.uint8)
                canvas[:h] = vis
                canvas[h:] = (35, 35, 35)
                x = 15
                for key, label in PANEL_LABELS:
                    color, _ = style_for(key, 0)
                    txt = f"{label}: {smooth.get(key, 0)}"
                    cv2.circle(canvas, (x + 8, h + 28), 8, color, -1)
                    cv2.putText(canvas, txt, (x + 22, h + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                    x += cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0] + 55
                cv2.putText(canvas, f"Total: {total}", (15, h + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
                status = f"FPS: {fps_ema:.1f}  conf " + " ".join(f"{style_for(names[i], i)[1].split()[0]}:{thr(i):.2f}" for i in names)
                if log_writer:
                    status += "   [LOG]"
                if video_writer:
                    status += "   [REC]"
                cv2.putText(canvas, status, (max(200, w - 15 - cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]), h + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)
                if show_help:
                    cv2.putText(canvas, "q quit | +/- conf | s screenshot | l log | r record | p pause | h help",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

                if log_writer:
                    log_writer.writerow([datetime.now().isoformat(timespec="milliseconds"), f"{fps_ema:.1f}", " ".join(f"{names[i]}={thr(i):.2f}" for i in names)]
                                        + [smooth.get(k, 0) for k, _ in PANEL_LABELS] + [total, " ".join(dets)])
                if video_writer:
                    video_writer.write(canvas)
                cv2.imshow(win, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:  # затворен со X
                break
            if key in (ord("+"), ord("=")):
                offset = min(0.5, round(offset + 0.05, 2))
                print("[CONF] " + ", ".join(f"{names[i]}={thr(i):.2f}" for i in names))
            elif key in (ord("-"), ord("_")):
                offset = max(-0.9, round(offset - 0.05, 2))
                print("[CONF] " + ", ".join(f"{names[i]}={thr(i):.2f}" for i in names))
            elif key == ord("s") and frame is not None:
                (HERE / "screenshots").mkdir(exist_ok=True)
                p = HERE / "screenshots" / f"shot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(p), canvas)
                print(f"[SCREENSHOT] {p}")
            elif key == ord("l"):
                toggle_log()
            elif key == ord("r"):
                if video_writer:
                    video_writer.release()
                    video_writer = None
                    print("[REC] стоп")
                else:
                    (HERE / "recordings").mkdir(exist_ok=True)
                    p = HERE / "recordings" / f"rec_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    ch, cw = canvas.shape[:2]
                    video_writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), max(5, round(fps_ema or 15)), (cw, ch))
                    print(f"[REC] снимам во {p}")
            elif key in (ord("p"), ord(" ")):
                paused = not paused
            elif key == ord("h"):
                show_help = not show_help
    finally:
        cap.release()
        if video_writer:
            video_writer.release()
        if log_file:
            log_file.close()
        cv2.destroyAllWindows()
        print("[OK] Апликацијата е затворена.")


if __name__ == "__main__":
    main()
