#!/bin/bash
set -euo pipefail
# Нужен ~/.kaggle/kaggle.json (или переменные KAGGLE_USERNAME и KAGGLE_KEY)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW"

if [ -n "$(ls -A "$RAW" 2>/dev/null)" ]; then
    echo "Данные уже есть в $RAW, пропускаю скачивание."
else
    kaggle datasets download drgfreeman/rockpaperscissors -p "$RAW" --unzip
fi

echo "Готово. Структура:"
ls "$RAW"
