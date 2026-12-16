# Евалуација на test split

| Модел | imgsz | P | R | mAP50 | mAP50-95 | ms/слика |
|---|---|---|---|---|---|---|
| yolo26n_640_best.pt | 640 | 0.9821 | 0.9505 | 1.0 | 0.9597 | 9.5 |
| yolo26n_832_best.pt | 832 | 0.9834 | 0.976 | 1.0 | 0.9436 | 14.0 |

## yolo26n_640_best.pt (imgsz=640, split=test, 45 слики)

### Метрики (Ultralytics, mAP е независен од прагот)

| Класа | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| pet_bottle | 0.9769 | 1.0 | 1.0 | 0.9795 |
| aluminium_can | 0.9693 | 1.0 | 1.0 | 0.9745 |
| glass_bottle | 1.0 | 0.8515 | 1.0 | 0.925 |
| ВКУПНО (all) | 0.9821 | 0.9505 | 1.0 | 0.9597 |

### Броење на праг на доверба conf = 0.4 (IoU >= 0.5)

| Класа | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| pet_bottle | 18 | 0 | 0 | 1.0 | 1.0 |
| aluminium_can | 9 | 1 | 0 | 0.9 | 1.0 |
| glass_bottle | 11 | 0 | 2 | 1.0 | 0.8462 |

```
Вистински објекти (actual):   40
Детектирани (detected):       39
Точни (correct):              38
Промашени (missed):           1
Лажни детекции (false):       0
Погрешна класа (misclass.):   1
```

### Confusion matrix (редови = вистинско, колони = предвидено)

| | pet_bottle | aluminium_can | glass_bottle | background |
|---|---|---|---|---|
| **pet_bottle** | 18 | 0 | 0 | 0 |
| **aluminium_can** | 0 | 9 | 0 | 0 |
| **glass_bottle** | 0 | 1 | 11 | 1 |
| **background** | 0 | 0 | 0 | 0 |

Брзина: 9.5 ms/слика inference на овој хардвер.
Слики со грешки: `/content/bottles_cans_yolo/reports/eval/yolo26n_640_best_test/errors`  |  Ultralytics графици: `/content/bottles_cans_yolo/reports/eval/yolo26n_640_best_test_ultralytics`

## yolo26n_832_best.pt (imgsz=832, split=test, 45 слики)

### Метрики (Ultralytics, mAP е независен од прагот)

| Класа | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| pet_bottle | 0.9732 | 1.0 | 1.0 | 0.9858 |
| aluminium_can | 0.9769 | 1.0 | 1.0 | 0.9821 |
| glass_bottle | 1.0 | 0.9279 | 1.0 | 0.8628 |
| ВКУПНО (all) | 0.9834 | 0.976 | 1.0 | 0.9436 |

### Броење на праг на доверба conf = 0.4 (IoU >= 0.5)

| Класа | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| pet_bottle | 18 | 1 | 0 | 0.9474 | 1.0 |
| aluminium_can | 9 | 0 | 0 | 1.0 | 1.0 |
| glass_bottle | 12 | 0 | 1 | 1.0 | 0.9231 |

```
Вистински објекти (actual):   40
Детектирани (detected):       40
Точни (correct):              39
Промашени (missed):           0
Лажни детекции (false):       0
Погрешна класа (misclass.):   1
```

### Confusion matrix (редови = вистинско, колони = предвидено)

| | pet_bottle | aluminium_can | glass_bottle | background |
|---|---|---|---|---|
| **pet_bottle** | 18 | 0 | 0 | 0 |
| **aluminium_can** | 0 | 9 | 0 | 0 |
| **glass_bottle** | 1 | 0 | 12 | 0 |
| **background** | 0 | 0 | 0 | 0 |

Брзина: 14.0 ms/слика inference на овој хардвер.
Слики со грешки: `/content/bottles_cans_yolo/reports/eval/yolo26n_832_best_test/errors`  |  Ultralytics графици: `/content/bottles_cans_yolo/reports/eval/yolo26n_832_best_test_ultralytics`
