# 90-Day FTD Deposit LTV

Модель прогнозує суму депозитів гравця за період з 1-го по 90-й день від FTD, маючи дані активности за перші 28 днів від FTD.
Використовується Extremely Randomized Trees machine learning model for regression.

Вхідні дані (за замовченням): 
- `data/history.csv` для навчання моделі;
- `data/dataset.csv` для створення прогнозу;

Результат (за замовченням):
- `data/ltv_forecast.csv`

## Запуск

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python train.py --input data/history.csv --output-dir artifacts
python predict.py --input data/dataset.csv --model artifacts/ltv_model.joblib --output ltv_forecast.csv
```

## Формат CSV

Підтримуються стандартні назви колонок:

- гравець: `player_id`, `player`, `user_id`, `customer_id`, `account_id`;
- дата події: `event_date`, `date`, `created_at`, `timestamp`, `activity_date`;
- тип події: `event_type`, `type`, `action`, `category`, `activity_type`, `payment_type`;
- сума депозиту: `deposit_amount`, `amount`, `deposit_sum`, `sum`, `payment_amount`.

Колонка `ftd_date` не читається з CSV. Дату FTD автоматично обчислюємо як дату першої депозитної або платіжної події гравця.

Для щоденного агрегованого файлу `data/history.csv` та `data/dataset.csv` підтримуються:

- `date` — дата агрегації;
- `user_id` — ID гравця;
- `FTD Cnt, #` / `FTD Sum, €` — ознаки FTD;
- `Dep Sum, €` — сума депозитів;
- інші числові колонки — ознаки ігрової та платіжної активності.

Числові ознаки автоматично агрегуються на 7, 14, 21 і 28 днів від FTD.
Навчання враховує лише гравців із повним 90-дним спостереженням.

## Visual

\visual

Tableau Dashboard (https://public.tableau.com/app/profile/sergiy.shkolnik/viz/predict-model-dashboard/Dashboard)
