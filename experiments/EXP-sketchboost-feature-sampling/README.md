# Отбор признаков SketchBoost

[Гипотеза](../../research/feature_sampling/hypothesis.md) · [Обзор](../../research/feature_sampling/review.md) · [Протокол](../../research/feature_sampling/protocol.md) · [Код бенчмарка](../feature_sampling_benchmark.py).

[Сравнение семи методов](comparison/report.md) · [Измерения по сидам](comparison/measurements.csv) · [План 84 обучений](comparison/plan.json).

Для запуска разместите данные в `sketchboost-paper/data/helena.csv` и `sketchboost-paper/data/otto/train.csv`. Команда `python experiments/EXP-sketchboost-feature-sampling/run.py --dry-plan` печатает план. Выполнение той же команды без флага запускает серию.

## Таблица и диаграммы из опубликованных измерений

В [архиве серии](evidence/series-s_3eugu5.zip) находятся исходные 42 обычных и 42 профилированных запуска с историей обучения, временем стадий по раундам и планом. [Манифест](evidence/manifest.json) содержит SHA-256 архивов, идентификатор измеренной версии кода, отпечатки входных массивов и разбиения. Сохранены [журнал обучения](evidence/training.log.gz) и [исполняемые Python-модули из измеренного запуска](evidence/measured-runtime.zip). Глобальный отпечаток в JSON охватывает также файлы рабочего дерева, которые обучение не импортирует.

Из корня репозитория в Python 3.10 выполнить:

```bash
exp=experiments/EXP-sketchboost-feature-sampling
python -m pip install matplotlib==3.10.9 Pillow==12.3.0
python "$exp/reproduce_plots.py"
for file in measurements.csv training.png stages.png; do
    cmp "$exp/comparison/$file" "$exp/artifacts/rebuilt/$file" || exit 1
done
```

Эта проверка использует CPU. Для другой полной серии передайте её каталог с `plan.json` через `--series` и новый каталог через `--output-dir`. Шрифт для диаграмм — встроенный DejaVu Sans. Отдельная схема в обзоре литературы строится командой `python research/feature_sampling/draw_split_stages.py`.

## Повторное обучение

Для измеренной конфигурации использованы RTX 5080, CUDA 13.0 и CuPy 13.6.0. В [списке зависимостей](requirements-reproduction.txt) зафиксированы версии для воспроизведения. Команды ниже выполнять из корня с установленной CUDA в отдельном окружении Python 3.10.

1. Установите зависимости командой `python -m pip install -r experiments/EXP-sketchboost-feature-sampling/requirements-reproduction.txt`. Скачайте `train.csv` из [соревнования Otto](https://www.kaggle.com/competitions/otto-group-product-classification-challenge/data) и положите в `sketchboost-paper/data/otto/train.csv`.
2. Выполните `python experiments/EXP-sketchboost-feature-sampling/prepare_inputs.py`. Скрипт загружает [Helena из OpenML](https://www.openml.org/d/41169), если CSV ещё отсутствует. Для обоих датасетов проверяются значения, порядок строк и индексы обучения, валидации и теста. CSV, экспортированный из OpenML, может отличаться оформлением при одинаковых массивах.
3. Проверьте план и запустите `run.py` командами ниже. Новый запуск пишет в отдельный каталог `series-*`. Ранняя остановка входит в каждый из 84 запусков. Время на другой машине и число раундов при повторном обучении могут отличаться.

```bash
exp=experiments/EXP-sketchboost-feature-sampling
python "$exp/run.py" --dry-plan > /tmp/feature-sampling-plan.json
python -c 'import json,sys; assert json.load(open(sys.argv[1])) == json.load(open(sys.argv[2]))' /tmp/feature-sampling-plan.json "$exp/comparison/plan.json"
python "$exp/run.py"
```

Чтобы запустить именно архивный вариант, распакуйте `measured-runtime.zip` в отдельную папку, поместите проверенные CSV под `sketchboost-paper/data/` в ней и из этой папки выполните `python -m experiments.benchmark_helena --scenario sketchboost_feature_sampling`. Параметр `--dry-plan` печатает тот же план. Шесть дополнительных опорных траекторий для проверки качества сплитов на одинаковых узлах описаны в протоколе и не входят в опубликованные 84 обучения.
