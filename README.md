# Rock-Paper-Scissors Classification

Проект сравнивает простую CNN с дообучением (fine-tuning) лёгкой предобученной моделью ShuffleNet на задаче классификации жестов «камень, ножницы, бумага». Сравниваются качество, скорость инференса на CPU и интерпретируемость через Grad-CAM.

## Возможности

- Обучение двух моделей: простая CNN, ShuffleNet.
- Инференс по файлам и папкам с выводом top-k предсказаний.
- Бенчмарк скорости на CPU: фиксированные потоки, прогрев, без учёта чтения файлов.
- Визуализация Grad-CAM.

## Структура

```text
configs/    параметры экспериментов (default.yaml)
data/       датасет (не хранится в Git)
weights/    веса моделей и classes.json (не хранится в Git)
outputs/    графики, история обучения, Grad-CAM
scripts/    train.py, predict.py, benchmark_cpu.py, gradcam.py, download_data.sh
src/rps/    код пакета
```

## Запуск через Docker

```bash
docker compose build
docker compose run --rm download      # скачать датасет, один раз
docker compose run --rm train         # обучить модели, сохранить веса
docker compose run --rm benchmark     # сравнить скорость на CPU
docker compose run --rm gradcam       # построить Grad-CAM
docker compose run --rm predict       # предсказания
docker compose run --rm acc           # получить val score для обеих моделей
```

Данные, веса и результаты хранятся в `data/`, `weights/` и `outputs/` на вашем компьютере и подключаются к контейнеру как тома. Команды после `train` требуют готовых весов.

Свои аргументы передаются после имени сервиса:

```bash
docker compose run --rm train scripts/train.py --models Simple --epochs 3
```

## Запуск без Docker

Нужен Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
bash scripts/download_data.sh
python scripts/train.py
python scripts/benchmark_cpu.py
python scripts/gradcam.py
python scripts/predict.py path/to/image_or_folder --model ShuffleNet
```

## Настройки

Гиперпараметры задаются в `configs/default.yaml`; аргументы командной строки их переопределяют.

## Данные

Rock-Paper-Scissors с Kaggle, три класса: `rock`, `paper`, `scissors`.

## Результаты

| Модель     | Accuracy | Размер, МБ | Инференс на CPU, мс |
| ---------- | -------- | ---------- | ------------------- |
| Simple CNN | 0.986    | 0.35       | 115                 |
| ShuffleNet | 1.000    | 1.5        | 115                 |
