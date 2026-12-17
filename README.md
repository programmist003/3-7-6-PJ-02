# PROJECT-3 (PJ-02). EDA + Feature Engineering. Соревнование на Kaggle

Предсказание оценки `reviewer_score`, которую рецензент поставил отелю (Booking.com, 386 803 отзыва),
по данным отзыва. Метрика — **MAPE**.

## Данные

`hotels.csv` — 386 803 строки × 17 столбцов:

- числовые: `additional_number_of_scoring`, `average_score`, `review_total_negative_word_counts`,
  `total_number_of_reviews`, `review_total_positive_word_counts`,
  `total_number_of_reviews_reviewer_has_given`, `lat`, `lng`, `reviewer_score` (цель);
- строковые: `hotel_address`, `review_date`, `hotel_name`, `reviewer_nationality`,
  `negative_review`, `positive_review`, `tags`, `days_since_review`.

Пропуски — только в `lat`/`lng` (2 448 строк, 17 отелей).

## Что сделано

Ноутбук `project-3-final.ipynb` (выполнен, все ячейки с выводами и графиками):

1. **EDA** — типы, пропуски, распределение цели, корреляции, даты, национальности, отели, теги, тексты.
   Ключевые наблюдения: среднее `reviewer_score` ≈ 8.40; корреляция с `average_score` 0.364;
   2 368 уникальных тегов, топ-тег `Leisure trip` (313 593 отзыва); чаще всего 1 ночь (145 373 отзыва);
   «No Negative» — 95 907 отзывов со средним score 9.34 против 8.09.
2. **Очистка** — удалены 307 полных дубликатов; даты распарсены; `days_since_review` → число дней;
   пропуски `lat`/`lng` заполнены медианой по стране (страна извлечена из адреса); `nights` (146 пропусков) —
   медианой; `rooms` — 1. Пропусков после очистки нет.
3. **Генерация признаков** — 59 признаков: календарь (год/месяц/день/день недели/ISO-неделя/epoch-дни),
   теги (ночь, комнаты, кол-во тегов, trip type, мобильное устройство, тип комнаты),
   тексты (длины, число слов, `!`, флаги «No Negative»/«No Positive», доля негатива),
   отношения/логарифмы счётчиков, частотные кодировки (национальность, отель, страна),
   категориальные `nat_cat`/`country_cat`.
4. **Преобразование** — `category` для категорий (нативная поддержка HistGradientBoosting),
   `float32`/`int8` для экономии памяти, логарифмирование скошенных счётчиков.
5. **Отбор признаков** — `chi2` (категориальные/бинарные), `f_classif` (непрерывные),
   поиск мультиколлинеарных дублей |r| > 0.95 (найдено 8, в т.ч. `pos_wc` ↔ `review_total_positive_word_counts` r = 1.000).
   Проверено их удаление: MAPE ухудшается (0.1278 → 0.1320), поэтому финальная модель — на полном наборе.
6. **Модель** — `HistGradientBoostingRegressor` (400 итераций, lr 0.08, 63 листа, `min_samples_leaf=40`,
   `l2=1.0`, категориальные признаки нативно). Holdout 25%, `random_state=42`.

## Результаты (MAPE на holdout)

| Модель | MAPE |
|---|---|
| Baseline: `RandomForestRegressor(n_estimators=100)` на числовых столбцах (из исходного `project-3.ipynb`) | 0.1413 |
| HGB только на исходных числовых признаках | 0.13378 |
| **HGB на инженерных признаках (59)** | **0.12777** |
| HGB на 51 признаке (после удаления мультиколлинеарных дублей) | 0.13204 |

Улучшение относительно baseline — **9.6%**. Bias ≈ −0.005, доля ошибок > 2 баллов — 8.8%.

## Сабмит на Kaggle

Соревнование: https://www.kaggle.com/t/cb7841e866d743f6843848ce328b0034

Файлы соревнования лежат на странице Data:

- `hotels_train.csv` — 386 803 строки × 17 столбцов, с целевой колонкой `reviewer_score`;
- `hotels_test.csv` — 128 935 строк × 16 столбцов, без `reviewer_score` и без `id`;
- `submission.csv` — шаблон сабмита: столбцы `reviewer_score,id`, 128 935 строк, `id` уже проставлены.

Скрипт `kaggle_submit.py`:

1. читает `hotels_train.csv` и `hotels_test.csv` (папка `kaggle/` рядом со скриптом, переопределяется переменной `PROJ3_KAGGLE_DIR`);
2. применяет к тесту ту же очистку и генерацию признаков `clean_data`/`build_features`, что в ноутбуке;
3. обучает `HistGradientBoostingRegressor` (те же гиперпараметры) на полном `hotels_train` —
   предварительно на holdout 25% печатается контрольный MAPE **0.12777**;
4. предсказывает `hotels_test.csv` (клип в [2.5, 10.0]) и пишет `submission_final.csv`:
   значения `reviewer_score` подставляются в шаблон `submission.csv` с сохранением столбца `id` и порядка строк.

Запуск: `python kaggle_submit.py`, затем загрузить `submission_final.csv` в Submit Predictions.

## Как запустить

```bash
# из папки проекта (рядом должны лежать project-3-final.ipynb и hotels.csv)
python -m venv .venv
pip install -r requirements.txt
jupyter lab project-3-final.ipynb   # или выполнить целиком в Jupyter
```
Порядок выполнения: ячейки сверху вниз; полный прогон на CPU ≈ 6–7 минут, ОЗУ ≈ 0.5–0.7 ГБ.

## Файлы

- `project-3-final.ipynb` — итоговый ноутбук (выполнен).
- `project-3.ipynb` — исходный учебный ноутбук (референс baseline).
- `kaggle_submit.py` — обучение финальной модели на полном `hotels_train.csv` и сборка сабмита.
- `submission.csv` — шаблон сабмита соревнования (столбцы `reviewer_score,id`, 128 935 строк); в git не добавляется.
- `hotels.csv` — данные (в git не добавляются).
- `requirements.txt` — зафиксированные версии зависимостей.
- `README.md` — этот файл.
