# Артефакты сравнения траекторий EMA

Восемь прогонов по 1000 итераций на Helena и Otto с seed `42`. Для каждого датасета исследованы траектории `ema` и `full` с историей `unsigned` и `signed`. [Гипотеза](hypothesis.md) · [Протокол](protocol.md) · [Итоговый отчёт](evidence/20261214T101731.475472Z-full-vs-ema-analysis/results.md)

| Датасет и история | Траектория `ema` | Траектория `full` |
|---|---|---|
| Helena `unsigned` | [Артефакты](evidence/20261210T142426.885128Z-unsigned-helena/) | [Артефакты](evidence/20261214T101731.475472Z-unsigned-helena-full/) |
| Helena `signed` | [Артефакты](evidence/20261210T142426.885128Z-signed-helena/) | [Артефакты](evidence/20261214T101731.475472Z-signed-helena-full/) |
| Otto `unsigned` | [Артефакты](evidence/20261210T142426.885128Z-unsigned-otto/) | [Артефакты](evidence/20261214T101731.475472Z-unsigned-otto-full/) |
| Otto `signed` | [Артефакты](evidence/20261210T142426.885128Z-signed-otto/) | [Артефакты](evidence/20261214T101731.475472Z-signed-otto-full/) |

В каждом каталоге `plan.json` хранит настройки, версию кода, отпечатки исходников, данных и разбиения. `iterations.jsonl` содержит измерения каждой итерации. `summary.json` и два графика дают сводку прогона. Пути к файлам данных в опубликованных планах приведены относительно корня репозитория. Настройки деревьев взяты из отдельного [бейзлайна SketchBoost](../BL-sketchboost-helena-otto/).

Итоговый отчёт включает сравнение траекторий, длительность состояний EMA, тесты соседних отрезков и графики loss. В `metrics.json` доступны точные значения для таблиц. [Численная сводка](evidence/20261214T101731.475472Z-full-vs-ema-analysis/metrics.json) · [Код анализа](evidence/20261214T101731.475472Z-full-vs-ema-analysis/analyze.py)

## Пересчитать анализ

Из корня репозитория, в Python-окружении с NumPy, SciPy и Matplotlib:

```bash
python experiments/EXP-ema-row-sketch/evidence/20261214T101731.475472Z-full-vs-ema-analysis/analyze.py
```

Скрипт читает сохранённые планы и журналы и обновляет рассчитанные метрики и сравнительные графики. Для этого достаточно CPU. Повторное GPU-обучение запускается через `run.py` с `--execute` и локальными подготовленными данными в `--data-dir`. [Параметры запуска](protocol.md#инфраструктура-и-артефакты)
