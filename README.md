# Player Deposit Forecast

Модель прогнозує суму депозитів кожного гравця за наступний календарний місяць.

## Очікуваний CSV

Потрібні три поля:

- гравець: `player_id` (також підтримуються `player`, `user_id`, `customer_id`);
- дата: `deposit_date` (також `date`, `created_at`, `timestamp`);
- сума: `amount` (також `deposit_amount`, `sum`, `deposit_sum`).

Приклад:

```csv
player_id,deposit_date,amount
1001,2026-01-08,150
1001,2026-02-11,220
1002,2026-01-15,80
```

## Запуск

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python train.py --input data.csv --output-dir artifacts
python predict.py --input data.csv --model artifacts/model.joblib --output forecast.csv
```

Скрипт training виводить MAE, RMSE та WAPE на хронологічному відкладеному періоді.

## FTD / 90-day deposit forecast

CSV може містити події в довільних рядках. Підтримуються стандартні назви колонок:

- гравець: `player_id`, `player`, `user_id`, `customer_id`, `account_id`;
- дата події: `event_date`, `date`, `created_at`, `timestamp`, `activity_date`;
- тип події: `event_type`, `type`, `action`, `category`, `activity_type`, `payment_type`;
- сума депозиту: `deposit_amount`, `amount`, `deposit_sum`, `sum`, `payment_amount`.

Колонка `ftd_date` не читається з CSV. Дату FTD обчислюють як дату першої депозитної або платіжної події гравця і приєднують до фінального набору даних.

Для щоденного агрегованого файлу `data/history.csv` підтримуються реальні назви колонок:

- `date` — дата агрегації;
- `user_id` — ID гравця;
- `FTD Cnt, #` / `FTD Sum, €` — ознаки дати FTD;
- `Dep Sum, €` — сума депозитів за день;
- інші числові колонки використовуються як ознаки ігрової та платіжної активності.
Числові ігрові та платіжні колонки автоматично агрегуються на 7, 14, 21 і 28 днів від FTD.

```powershell
python train_ltv.py --input events.csv --output-dir artifacts
python predict_ltv.py --input events.csv --model artifacts/ltv_model.joblib --output ltv_forecast.csv
```

Модель прогнозує суму депозитів у періоді з 1-го по 90-й день від FTD.
Для навчання враховуються лише гравці, у яких повний 90-дний період уже завершився.
