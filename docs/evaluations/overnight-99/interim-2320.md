# Проверка 00:20 CET, 29 декабря

Генетика: 46/46 jobs успешны. Обе последние anneal28 завершились ровно на 100000 поколениях:

| Seed | Validation | Official test | Macro F1 | Neurons | Links | Wall seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 98765 | 90.70% | 88.88% | 88.686% | 46 | 352 | 2105.67 |
| 45678 | 90.10% | 87.81% | 87.563% | 27 | 292 | 1528.28 |

Среднее validation 90.40%, test 88.345%; 322 связи. Отдельно: два HOG base продолжаются; оба wide continuation получили архивы и находятся в реальном шаге эволюции. Источник [genetic run](https://github.com/DimonSmart/MNIST/actions/runs/52365247939), [wide continuation](https://github.com/DimonSmart/MNIST/actions/runs/52402699435).
