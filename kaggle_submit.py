"""PROJECT-3 (SkillFactory, PJ-02, Kaggle Booking): train final model on
hotels_train.csv, predict hotels_test.csv, fill reviewer_score in the Kaggle
submission template preserving the `id` column row-for-row.

Pipeline is taken from notebooks/project-3-final.ipynb (clean_data,
build_features) with the submission cell adapted to the Kaggle file layout
(test has no id column; ids come from submission.csv template).
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

RANDOM_STATE = 42
KAGGLE = os.environ.get('PROJ3_KAGGLE_DIR', 'kaggle')
TRAIN_PATH = os.path.join(KAGGLE, 'hotels_train.csv')
TEST_PATH = os.path.join(KAGGLE, 'hotels_test.csv')
TEMPLATE_PATH = os.path.join(KAGGLE, 'submission_template.csv')
OUT_PATH = os.path.join(KAGGLE, 'submission_final.csv')


def clean_data(df, drop_duplicates=True):
    # Очистка сырого датафрейма: дубликаты, даты, пропуски координат, ночи/комнаты.
    out = df.copy()
    if drop_duplicates:
        out = out.drop_duplicates()
    if 'review_date' in out.columns:
        out['review_date'] = pd.to_datetime(out['review_date'], format='%m/%d/%Y')
    if 'days_since_review' in out.columns:
        out['days_since_review'] = out['days_since_review'].str.extract(r'(\d+)')[0].astype(float)
    if 'hotel_address' in out.columns:
        addr = out['hotel_address'].fillna('')
        is_uk = addr.str.endswith('United Kingdom')
        out['country'] = np.where(is_uk, 'United Kingdom', addr.str.split().str[-1])
    if 'lat' in out.columns and 'lng' in out.columns:
        for c in ('lat', 'lng'):
            med = out.groupby('country')[c].transform('median')
            out[c] = out[c].fillna(med).fillna(out[c].median())
    if 'tags' in out.columns:
        out['nights'] = out['tags'].str.extract(r'Stayed (\d+) night')[0].astype(float)
        out['nights'] = out['nights'].fillna(out['nights'].median())
        out['rooms'] = out['tags'].str.extract(r'(\d+) rooms?')[0].astype(float)
        out['rooms'] = out['rooms'].fillna(1)
    return out


def build_features(data, freq_maps=None):
    # Строит таблицу признаков по очищенному датафрейму (таргет — если есть в data).
    # freq_maps: справочники частот {nat, hotel, country} из train; если None —
    # считаются по самому data (поведение ноутбука).
    f = pd.DataFrame(index=data.index)
    if 'reviewer_score' in data.columns:
        f['reviewer_score'] = data['reviewer_score'].astype('float32')

    # --- исходные числовые ---
    for c in ['additional_number_of_scoring', 'average_score',
              'review_total_negative_word_counts', 'total_number_of_reviews',
              'review_total_positive_word_counts',
              'total_number_of_reviews_reviewer_has_given',
              'lat', 'lng', 'nights', 'rooms']:
        f[c] = data[c].astype('float32')

    # --- календарные признаки ---
    d = data['review_date']
    f['days_since_review'] = data['days_since_review'].astype('float32')
    f['rev_year'] = d.dt.year.astype('int16')
    f['rev_month'] = d.dt.month.astype('int8')
    f['rev_day'] = d.dt.day.astype('int8')
    f['rev_dow'] = d.dt.day_of_week.astype('int8')
    f['rev_week'] = d.dt.isocalendar().week.astype('int16')
    f['rev_days_epoch'] = (d - pd.Timestamp('2015-01-01')).dt.days.astype('int32')

    # --- признаки из тегов ---
    tg = data['tags'].fillna('')
    f['n_tags'] = (tg.str.count(',') + 1).astype('int8')
    flag_map = {
        'is_leisure': 'Leisure trip',
        'is_business': 'Business trip',
        'is_couple': 'Couple',
        'is_solo': 'Solo traveler',
        'is_group': 'Group',
        'is_family_young': 'Family with young children',
        'is_family_old': 'Family with older children',
        'is_mobile': 'Submitted from a mobile device',
        'room_double': 'Double',
        'room_twin': 'Twin',
        'room_suite': 'Suite',
        'room_single': 'Single',
        'room_standard': 'Standard',
        'room_superior': 'Superior',
        'room_deluxe': 'Deluxe',
        'room_executive': 'Executive',
        'room_studio': 'Studio',
        'room_apartment': 'Apartment',
        'room_family': 'Family',
    }
    for col, pat in flag_map.items():
        f[col] = tg.str.contains(pat, regex=False).astype('int8')

    # --- признаки из текстов отзывов ---
    pos = data['positive_review'].fillna('')
    neg = data['negative_review'].fillna('')
    f['pos_len'] = pos.str.len().astype('float32')
    f['neg_len'] = neg.str.len().astype('float32')
    f['pos_wc'] = (pos.str.count(r'\s+') + 1).astype('float32')
    f['neg_wc'] = (neg.str.count(r'\s+') + 1).astype('float32')
    f['pos_excl'] = pos.str.count('!').astype('float32')
    f['neg_excl'] = neg.str.count('!').astype('float32')
    f['neg_no_negative'] = neg.str.strip().str.lower().eq('no negative').astype('int8')
    f['pos_no_positive'] = pos.str.strip().str.lower().eq('no positive').astype('int8')
    f['words_total'] = f['pos_wc'] + f['neg_wc']
    f['pos_minus_neg_wc'] = f['pos_wc'] - f['neg_wc']
    f['neg_share_wc'] = f['neg_wc'] / f['words_total'].replace(0, np.nan)

    # --- отношения и логарифмы ---
    f['reviews_plus_scoring'] = f['total_number_of_reviews'] + f['additional_number_of_scoring']
    f['scoring_share'] = (f['additional_number_of_scoring']
                          / f['reviews_plus_scoring'].replace(0, np.nan))
    f['log_total_reviews'] = np.log1p(f['total_number_of_reviews'])
    f['log_reviewer_given'] = np.log1p(f['total_number_of_reviews_reviewer_has_given'])
    f['reviewer_is_new'] = (f['total_number_of_reviews_reviewer_has_given'] <= 1).astype('int8')
    f['words_per_review'] = f['words_total'] / (f['total_number_of_reviews'] + 1)

    # --- частотное кодирование категорий ---
    nat = data['reviewer_nationality'].str.strip()
    hotel = data['hotel_name'].str.strip()
    if freq_maps is None:
        nat_vc = nat.value_counts()
        hotel_vc = hotel.value_counts()
        country_vc = data['country'].value_counts()
    else:
        nat_vc = freq_maps['nat']
        hotel_vc = freq_maps['hotel']
        country_vc = freq_maps['country']
    f['nat_freq'] = nat.map(nat_vc).fillna(0).astype('int32')
    f['nat_cat'] = nat.astype('category')
    f['hotel_freq'] = hotel.map(hotel_vc).fillna(0).astype('int32')
    f['country_cat'] = data['country'].astype('category')
    f['country_freq'] = data['country'].map(country_vc).fillna(0).astype('int32')
    return f


def main():
    t_all = time.time()
    print('Loading train...', flush=True)
    train_raw = pd.read_csv(TRAIN_PATH)
    print('train raw:', train_raw.shape, flush=True)

    data = clean_data(train_raw, drop_duplicates=True)
    del train_raw
    print('train cleaned:', data.shape, flush=True)

    freq_maps = {
        'nat': data['reviewer_nationality'].str.strip().value_counts(),
        'hotel': data['hotel_name'].str.strip().value_counts(),
        'country': data['country'].value_counts(),
    }
    feat = build_features(data, freq_maps)
    print('features:', feat.shape, flush=True)
    del data

    cat_features = [c for c in feat.columns if str(feat[c].dtype) == 'category']
    print('cat_features:', cat_features, flush=True)

    params = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                  min_samples_leaf=40, l2_regularization=1.0,
                  categorical_features=cat_features,
                  early_stopping=False, random_state=RANDOM_STATE)

    # --- holdout quality control (как в ноутбуке) ---
    y = feat['reviewer_score'].astype('float32')
    X = feat.drop(columns=['reviewer_score'])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE)
    print('holdout split:', X_tr.shape, X_te.shape, flush=True)
    t0 = time.time()
    hgb_cv = HistGradientBoostingRegressor(**params)
    hgb_cv.fit(X_tr, y_tr)
    pred_cv = np.clip(hgb_cv.predict(X_te), 2.5, 10.0)
    mape = float(mean_absolute_percentage_error(y_te, pred_cv))
    print('HOLDOUT MAPE = %.5f (fit+pred %.0f s)' % (mape, time.time() - t0), flush=True)
    del hgb_cv, X_tr, X_te, y_tr, y_te, pred_cv

    # --- final model on FULL train ---
    t0 = time.time()
    final_model = HistGradientBoostingRegressor(**params)
    final_model.fit(X, y)
    print('final fit done in %.0f s' % (time.time() - t0), flush=True)
    train_categories = {c: X[c].cat.categories for c in cat_features}
    train_medians = {c: float(X[c].median()) for c in ('lat', 'lng')}
    nights_median = float(X['nights'].median())
    feature_cols = list(X.columns)
    del feat, X

    # --- test ---
    print('Loading test...', flush=True)
    test_raw = pd.read_csv(TEST_PATH)
    print('test raw:', test_raw.shape, flush=True)
    test_clean = clean_data(test_raw, drop_duplicates=False)
    del test_raw
    # пропуски lat/lng/nights в test -> медианы train (как в ячейке 35 ноутбука)
    for c in ('lat', 'lng'):
        if c in test_clean.columns and test_clean[c].isna().any():
            med = test_clean.groupby('country')[c].median()
            test_clean[c] = test_clean[c].fillna(med).fillna(train_medians[c])
    test_clean['nights'] = test_clean['nights'].fillna(nights_median)
    if test_clean[['lat', 'lng']].isna().any().any():
        raise RuntimeError('lat/lng NaN in test after fill')

    X_test = build_features(test_clean, freq_maps)
    del test_clean
    # align feature order with train
    X_test = X_test[feature_cols]
    # align categorical vocabularies with train (unseen -> NaN, HGB handles missing)
    for c in cat_features:
        seen = set(X_test[c].astype(str).unique())
        new = seen - set(train_categories[c])
        if new:
            print('unseen categories in %s (%d): %r' % (c, len(new), sorted(new)[:10]), flush=True)
        X_test[c] = X_test[c].cat.set_categories(train_categories[c])
    print('X_test:', X_test.shape, 'NaN total:', int(X_test.isna().sum().sum()), flush=True)

    t0 = time.time()
    pred = np.clip(final_model.predict(X_test), 2.5, 10.0)
    print('test predicted in %.0f s: min=%.4f max=%.4f mean=%.4f'
          % (time.time() - t0, pred.min(), pred.max(), pred.mean()), flush=True)

    # --- write submission in template layout ---
    tmpl = pd.read_csv(TEMPLATE_PATH)
    assert list(tmpl.columns) == ['reviewer_score', 'id'], tmpl.columns
    assert len(tmpl) == len(pred), (len(tmpl), len(pred))
    out = pd.DataFrame({'reviewer_score': pred, 'id': tmpl['id'].values})
    out.to_csv(OUT_PATH, index=False)
    print('saved', OUT_PATH, out.shape, flush=True)
    print(out.head(), flush=True)
    print('TOTAL %.0f s' % (time.time() - t_all), flush=True)
    print('HOLDOUT_MAPE=%.6f' % mape, flush=True)


if __name__ == '__main__':
    main()
