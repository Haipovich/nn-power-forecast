# Прогнозирование входного и выходного давления КС (MVP)

Проект 1 по курсу «Математические основы искусственных нейронных сетей и их системная реализация» (Хисматов Егор, группа ИПО-3).

Реализует:
- пайплайн загрузки и подготовки данных (`КС-15`, `КС-16`, `КС-17`, `КС-19`, `ГРС`, погода, `Автоплан давление`) с кэшированием в Parquet;
- генерацию признаков строго без утечек из будущего (`shift`, скользящие статистики, отбор ГРС только на `train`, прогноз дельт);
- обучение и перебор гиперпараметров для двух моделей: **LightGBM** (сильный табличный baseline) и **PyTorch GRU** (multi-step рекуррентная нейросеть), плюс сравнение с Naive Persistence и историческим планом `P_Plan`;
- калибровку 90% доверительного интервала по остаткам на валидации;
- интерактивный одностраничный веб-интерфейс на **Streamlit** с графиками **Plotly** и выгрузкой CSV;
- автоматизированные тесты (`pytest`), линтер/форматтер (`ruff`), строгую типизацию (`mypy --strict`), `pre-commit` и GitHub Actions CI.

## Структура проекта

```text
nn-power-forecast/
├── .github/workflows/ci.yml      # GitHub Actions CI (ruff, mypy, pytest)
├── .pre-commit-config.yaml       # pre-commit хуки
├── pyproject.toml                # Зависимости, ruff, mypy, pytest
├── requirements.txt              # Плоский список зависимостей
├── docs/
│   ├── ТЗ_1_Электропотребление.md
│   └── Отчет_1_Электропотребление.md
├── src/power_forecast/
│   ├── config.py                 # Pydantic-конфигурация и пороги ТЗ
│   ├── data/
│   │   ├── loader.py             # Загрузка КС, ГРС, погоды, Автоплана и кэш
│   │   └── features.py           # Признаки без утечек (табличные и 3D-окна)
│   ├── models/
│   │   ├── metrics.py            # MAPE, MAE, пороги ТЗ и доверительные интервалы
│   │   ├── lgbm_model.py         # LightGBMForecaster
│   │   └── rnn_model.py          # PyTorch MultiStepGRU + GRUForecaster
│   ├── pipeline/
│   │   ├── train.py              # CLI обучения, перебора и генерации артефактов
│   │   └── inference.py          # Сервисный слой для UI
│   └── app/
│       └── streamlit_app.py      # Веб-интерфейс MVP
├── artifacts/                    # test_predictions.parquet, metrics_report.json, models/
└── tests/                        # Юнит-тесты на синтетических данных
```

## Быстрый старт

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Обучение моделей (при наличии сырых данных в `data/raw/`)

```powershell
python -m power_forecast.pipeline.train
```

Артефакты сохраняются в `artifacts/` (`test_predictions.parquet`, `metrics_report.json`, `models/`).

### Запуск веб-интерфейса Streamlit

```powershell
streamlit run src/power_forecast/app/streamlit_app.py
```

## Проверки качества кода

```powershell
ruff check .
ruff format --check .
mypy src
pytest --cov=power_forecast --cov-report=term-missing
```

### Подключение pre-commit

```powershell
pre-commit install
pre-commit run --all-files
```

## Критерии приёмки из ТЗ

Пороги фиксируются до обучения (отложенный тест — декабрь 2023 г., горизонт 24 ч):
- среднее `MAPE ≤ 3,0%` по каждой КС (`P_in` и `P_out`);
- суточное `MAPE ≤ 5,0%` не менее чем на `85%` суток тестового месяца.

Подробные результаты обучения и разбор метрик — в [docs/Отчет_1_Электропотребление.md](docs/Отчет_1_Электропотребление.md).
