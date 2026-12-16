# Статистика на датасетот

Датасет: `/content/bottles_cans_yolo/datasets/bottles_cans/data.yaml`

| Split | Слики | % | Background слики | pet_bottle | aluminium_can | glass_bottle |
|---|---|---|---|---|---|---|
| train | 750 | 87% | 81 | 333 | 177 | 168 |
| val | 70 | 8% | 8 | 30 | 21 | 11 |
| test | 45 | 5% | 5 | 18 | 9 | 13 |
| **вкупно** | 865 | 100% | 94 | 381 | 207 | 192 |

## Споредба со целите од задачата

- pet_bottle: 381 слики (цел 600-900) -> фалат уште ~219
- aluminium_can: 201 слики (цел 600-900) -> фалат уште ~399
- glass_bottle: 189 слики (цел 500-800) -> фалат уште ~311
- background / hard negative: 94 (цел 150-250) -> фалат уште ~56

## Сомнителни анотации (провери ги рачно)

- train/glass149_jpg.rf.717e3a5ff76c6b6855dde3df37713a24.jpg: можна дупла кутија (glass_bottle / glass_bottle)
- train/glass149_jpg.rf.4ded1c5408e79f19bc730b9dca097679.jpg: можна дупла кутија (glass_bottle / glass_bottle)
- train/311_jpg.rf.d26ecebbfd115ac66148721e543f095f.jpg: можна дупла кутија (aluminium_can / aluminium_can)
- train/311_jpg.rf.6074b2776566bf5bf5e0dc9b285fcc00.jpg: можна дупла кутија (aluminium_can / aluminium_can)
- train/glass149_jpg.rf.359cb1b7aeacf7f3c516ac8235b18120.jpg: можна дупла кутија (glass_bottle / glass_bottle)
- train/311_jpg.rf.40b13512309bcf6fcdb314c41cc631eb.jpg: можна дупла кутија (aluminium_can / aluminium_can)