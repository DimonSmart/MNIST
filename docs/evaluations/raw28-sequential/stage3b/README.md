# Stage 3b — доля элиты

6 свежих часовых прогонов, 2 seed на вариант. Raw 28×28, без preprocessing, 50k train / 10k validation, batch 3000, split birth, штраф за связь 0.00001, divisor 128, population 96, иммигранты 5%. Элита: floor(96 × fraction), минимум 1: 4, 9, 19 особей. Отдельно добавляется чемпион, иммигранты остаются неизменными. Параметр сохраняется в checkpoint, старые checkpoint используют 10%. Выбор по validation, не по official test.

[Workflow run 52632474552](https://github.com/DimonSmart/MNIST/actions/runs/52632474552), commit `66622c366138c29dec92fd8d8eb64c54474053c1`.

| Elite % | Val acc % | Val loss | Val F1 % | Test acc % | Test P % | Test R % | Test F1 % | Nodes | Links | Generations |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 90.435 | 0.33011 | 90.300 | 90.770 | 90.635 | 90.642 | 90.629 | 18 | 893.5 | 19150 |
| 10 | 90.605 | 0.33544 | 90.479 | 90.700 | 90.581 | 90.562 | 90.556 | 20.5 | 891 | 17216 |
| 20 | 90.840 | 0.32545 | 90.713 | 91.015 | 90.891 | 90.893 | 90.881 | 18 | 898.5 | 19202 |

**Выбор: элита 20%.** Средняя validation accuracy выше 10% на 0,235 п.п., средний loss ниже, F1 выше, 18 активных нейронов против 20,5, почти одинаковое число связей (898,5 против 891). Loss у 20% лучше 10% на обоих seed; accuracy выигрывает на одном seed и уступает на другом. Выбор преимущественно по validation loss и небольшому преимуществу среднего качества, не по official test. Переходим к начальному fan-in при одинаковом cap 128 для всех трёх вариантов. CPU inference в metrics.csv — измерения разных runner, не гарантированный межмашинный benchmark.

![Validation accuracy](validation.svg)

[Metrics CSV](metrics.csv) · [Observed progress CSV](progress.csv) · [Full summaries](summary.json). График показывает 115 фактических точек вывода; время отсчитывается от первой строки прогресса каждого запуска, без синтетической интерполяции данных.
