# Отбор признаков SketchBoost

[Гипотеза](../../research/feature_sampling/hypothesis.md) · [Обзор](../../research/feature_sampling/review.md) · [Протокол](../../research/feature_sampling/protocol.md) · [Код бенчмарка](../feature_sampling_benchmark.py).

[Сравнение семи методов](comparison/report.md) · [Измерения по сидам](comparison/measurements.csv) · [План 84 обучений](comparison/plan.json).

Для запуска разместите данные в `sketchboost-paper/data/helena.csv` и `sketchboost-paper/data/otto/train.csv`. Команда `python experiments/EXP-sketchboost-feature-sampling/run.py --dry-plan` печатает план. Выполнение той же команды без флага запускает серию.
