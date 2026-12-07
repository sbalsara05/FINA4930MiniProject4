"""Train the deployable underwriting models and export them for the API.

    python train_export.py --data ../LoanStats.zip

Repeats the notebook's data steps (load, clean, finished loans only, out-of-time split at Oct 2012),
then for two feature sets — application data only, and application data + FICO — tunes XGBoost with the
notebook's time-ordered cross-validation and grid, fits it on the training period, and checks it on the
test period (Oct 2012 – Feb 2013). The LC grade group is never used: an underwriter deciding a new loan
does not have LC's grade or rate yet, they are what the decision produces.

Writes to model/:
  xgb_app.json, xgb_app_fico.json   XGBoost native JSON (loads in any XGBoost >= 1.0, no pickle)
  model_card.json                    columns, medians, decision cutoffs, test results, loss given default
  sample_applicants.json             held-out test-period applicants with their real outcomes, for demos
"""
import argparse, json, os, time, zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
import xgboost

import lc_features as F

SEED = 42
TEST_START = pd.Timestamp('2012-10-01')
FILES = {'2007-2011': 'LoanStats3a_securev1.csv', '2012-2013': 'LoanStats3b_securev1.csv',
         '2014': 'LoanStats3c_securev1.csv', '2015': 'LoanStats3d_securev1.csv'}
OLD_POLICY = 'Does not meet the credit policy. Status:'
GRID = [{'max_depth': d, 'learning_rate': lr} for d in [3, 5] for lr in [0.03, 0.1]]
XGB_FIXED = dict(n_estimators=400, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                 tree_method='hist', eval_metric='auc', random_state=SEED, n_jobs=-1)
SHARES = [round(x, 2) for x in np.arange(0, 0.41, 0.05)]
REVIEW_BAND = 0.10          # the next 10% riskiest applicants above the decline line go to manual review
NEEDED = ['id', 'issue_d', 'term', 'loan_status', 'loan_amnt', 'funded_amnt', 'annual_inc', 'emp_length', 'emp_title',
          'dti', 'delinq_2yrs', 'inq_last_6mths', 'open_acc', 'total_acc', 'pub_rec', 'pub_rec_bankruptcies',
          'revol_util', 'revol_bal', 'collections_12_mths_ex_med', 'chargeoff_within_12_mths', 'acc_now_delinq',
          'delinq_amnt', 'tax_liens', 'mths_since_last_delinq', 'mths_since_last_record', 'earliest_cr_line',
          'purpose', 'home_ownership', 'verification_status', 'fico_range_low', 'fico_range_high', 'int_rate',
          'grade', 'sub_grade', 'total_pymnt', 'collection_recovery_fee']


def add_months(dates, months):
    m = dates.dt.year * 12 + dates.dt.month - 1 + months
    return pd.to_datetime(pd.DataFrame({'year': m // 12, 'month': m % 12 + 1, 'day': 1}))


def read_lc(zf, fname, usecols):
    with zf.open(fname) as fh:
        df = pd.read_csv(fh, skiprows=1, usecols=usecols, low_memory=False)
    return df[pd.to_numeric(df['id'], errors='coerce').notna()].copy()


def load_sample(path):
    """Steps 1–3 of the notebook: finished loans whose scheduled term ended by the data date."""
    zf = zipfile.ZipFile(path)
    status = pd.concat([read_lc(zf, f, ['id', 'issue_d', 'term', 'last_credit_pull_d']).assign(file=k)
                        for k, f in FILES.items()], ignore_index=True)
    snapshot = pd.to_datetime(status['last_credit_pull_d'], format='%b-%Y', errors='coerce').max()
    issue = pd.to_datetime(status['issue_d'], format='%b-%Y')
    months = status['term'].str.extract(r'(\d+)', expand=False).astype(int)
    status['term_ended'] = add_months(issue, months) <= snapshot
    files = [k for k in FILES if status.loc[status['file'] == k, 'term_ended'].any()]
    raw = pd.concat([read_lc(zf, FILES[k], NEEDED) for k in files], ignore_index=True)
    df = F.clean_raw(raw)
    keep = ((add_months(df['issue'], df['term_months']) <= snapshot)
            & ~df['loan_status'].str.startswith(OLD_POLICY)
            & df['loan_status'].isin(['Fully Paid', 'Charged Off', 'Default']))
    data = df[keep].copy()
    data['y'] = data['loan_status'].isin(['Charged Off', 'Default']).astype(int)
    data = data.sort_values(['issue', 'id']).reset_index(drop=True)
    print(f'Data date {snapshot.date()} | modeling sample {len(data):,} loans | default rate {data["y"].mean():.2%}')
    return data, snapshot


def fit(X, y, p):
    return XGBClassifier(**XGB_FIXED, **p).fit(X, y)


def flag_top(score, share):
    k = int(round(share * len(score))); order = np.argsort(-np.asarray(score, float), kind='stable')
    f = np.zeros(len(score), bool); f[order[:k]] = True; return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(os.path.dirname(__file__), '..', 'LoanStats.zip'))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'model'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    data, snapshot = load_sample(args.data)
    unseen = set(data['purpose'].replace({'educational': 'other', 'renewable_energy': 'other'})) - set(F.PURPOSES)
    assert not unseen, f'purposes missing from lc_features.PURPOSES: {unseen}'
    tm = (data['issue'] < TEST_START).values
    Xall = F.build_features(F.lc_to_model_frame(data))
    y = data['y'].values
    app_cols = [c for c in Xall.columns if c not in F.FICO_COLS]
    sets = {'app': app_cols, 'app_fico': app_cols + F.FICO_COLS}
    Xtr, Xte, ytr, yte = Xall[tm].reset_index(drop=True), Xall[~tm].reset_index(drop=True), y[tm], y[~tm]
    dtr, dte = data[tm].reset_index(drop=True), data[~tm].reset_index(drop=True)
    print(f'Train {len(ytr):,} loans ({ytr.mean():.2%} default) | test {len(yte):,} loans ({yte.mean():.2%} default)')

    medians = Xtr.median().to_dict()                       # missing values -> training medians
    fill = lambda X, cols: X[cols].fillna({c: medians[c] for c in cols})
    folds = list(TimeSeriesSplit(n_splits=3).split(Xtr))
    net_tr = (dtr['total_pymnt'] - dtr['collection_recovery_fee'] - dtr['funded_amnt']).values
    fund_tr = dtr['funded_amnt'].values
    net_te = (dte['total_pymnt'] - dte['collection_recovery_fee'] - dte['funded_amnt']).values
    fund_te = dte['funded_amnt'].values

    # Loss given default (training period): share of the funded amount lost on loans that defaulted
    bad = ytr == 1
    lgd = float(-net_tr[bad].sum() / fund_tr[bad].sum())

    card = {'trained': time.strftime('%Y-%m-%d'), 'xgboost_version': xgboost.__version__, 'data_date': str(snapshot.date()),
            'train_period': [str(dtr['issue'].min().date()), str(dtr['issue'].max().date())],
            'test_period': [str(dte['issue'].min().date()), str(dte['issue'].max().date())],
            'n_train': int(len(ytr)), 'n_test': int(len(yte)), 'default_rate_train': float(ytr.mean()),
            'default_rate_test': float(yte.mean()), 'loss_given_default': lgd, 'medians': medians,
            'labels': F.LABELS, 'groups': F.GROUPS, 'review_band': REVIEW_BAND, 'models': {}}
    fico_te, grade_te = Xte['fico'].values, dte['sub_grade'].map(
        {f'{g}{i}': k * 5 + i for k, g in enumerate('ABCDEFG') for i in range(1, 6)}).values + dte['int_rate'].values / 100
    card['baselines_test_auc'] = {'FICO alone': float(roc_auc_score(yte, -fico_te)),
                                  'LC sub-grade alone': float(roc_auc_score(yte, grade_te))}

    final_scores = {}
    for key, cols in sets.items():
        # 1. Tune with time-ordered CV on the training period (as in Step 8)
        best = None
        for p in GRID:
            oof = np.full(len(ytr), np.nan); aucs = []
            for a, b in folds:
                m = fit(fill(Xtr.iloc[a], cols), ytr[a], p)
                oof[b] = m.predict_proba(fill(Xtr.iloc[b], cols))[:, 1]; aucs.append(roc_auc_score(ytr[b], oof[b]))
            print(f'  {key:9s} {p}  CV AUC {np.mean(aucs):.4f}  folds {np.round(aucs, 4)}')
            if best is None or np.mean(aucs) > best['cv_auc']:
                best = {'params': p, 'cv_auc': float(np.mean(aucs)), 'fold_aucs': [float(x) for x in aucs], 'oof': oof}
        # 2. Decline share that maximised return per $100 lent on the training period (as in Step 13a)
        curve = []
        for sh in SHARES:
            net = fund = 0.0
            for _, b in folds:
                ok = ~flag_top(best['oof'][b], sh); net += net_tr[b][ok].sum(); fund += fund_tr[b][ok].sum()
            curve.append({'decline_share': sh, 'net_per_100': 100 * net / fund})
        share = max(curve, key=lambda r: r['net_per_100'])['decline_share']
        # 3. Fit on the whole training period, score the test period once
        model = fit(fill(Xtr, cols), ytr, best['params'])
        p_te = model.predict_proba(fill(Xte, cols))[:, 1]
        final_scores[key] = p_te
        model.get_booster().save_model(os.path.join(args.out, f'xgb_{key}.json'))
        # 4. Cutoffs set on the score distribution of the most recent applicant pool (test period; outcomes unused)
        pool_q = np.quantile(p_te, np.linspace(0, 1, 101))
        decline_cut = float(np.quantile(p_te, 1 - share)) if share > 0 else 1.0
        review_cut = float(np.quantile(p_te, max(0.0, 1 - share - REVIEW_BAND)))
        tier_edges = [float(x) for x in np.quantile(p_te, [0.2, 0.4, 0.6, 0.8])]
        tier = np.searchsorted(tier_edges, p_te, side='right') + 1
        # 5. What the rule does on the test period, versus approving everyone
        dec = p_te >= decline_cut; rev = (p_te >= review_cut) & ~dec; appr = ~dec
        rule = {'approve_everyone_net_per_100': float(100 * net_te.sum() / fund_te.sum()),
                'rule_net_per_100': float(100 * net_te[appr].sum() / fund_te[appr].sum()),
                'approve_everyone_default_rate': float(yte.mean()),
                'rule_default_rate': float(yte[appr].mean()),
                'share_declined': float(dec.mean()), 'share_review': float(rev.mean()),
                'default_rate_declined': float(yte[dec].mean()) if dec.any() else None,
                'default_rate_review': float(yte[rev].mean()) if rev.any() else None,
                'default_rate_auto_approve': float(yte[~dec & ~rev].mean())}
        dec_rank = pd.qcut(pd.Series(p_te).rank(method='first'), 10, labels=False)
        calib = pd.DataFrame({'predicted': p_te, 'actual': yte, 'decile': dec_rank}).groupby('decile').mean()
        card['models'][key] = {
            'name': {'app': 'Application data only (no FICO, no LC grade)',
                     'app_fico': 'Application data + FICO (no LC grade)'}[key],
            'file': f'xgb_{key}.json', 'columns': cols, 'params': best['params'], 'cv_auc': best['cv_auc'],
            'cv_fold_aucs': best['fold_aucs'], 'test_auc': float(roc_auc_score(yte, p_te)),
            'decline_share': share, 'decline_cutoff': decline_cut, 'review_cutoff': review_cut,
            'pool_quantiles': [float(x) for x in pool_q], 'tier_edges': tier_edges,
            'tier_default_rate_test': {int(t): float(yte[tier == t].mean()) for t in range(1, 6)},
            'train_curve': curve, 'test_rule': rule,
            'calibration_test': calib.round(4).reset_index().to_dict(orient='records')}
        print(f'{key}: best {best["params"]} | CV AUC {best["cv_auc"]:.4f} | test AUC {roc_auc_score(yte, p_te):.4f} '
              f'| decline share {share:.0%} | net/$100 {rule["rule_net_per_100"]:.2f} vs {rule["approve_everyone_net_per_100"]:.2f}')

    with open(os.path.join(args.out, 'model_card.json'), 'w') as f:
        json.dump(card, f, indent=1)

    # Demo applicants: real test-period loans the model never saw, spread across the risk range
    rank = pd.Series(final_scores['app_fico']).rank(pct=True).values
    rng = np.random.default_rng(SEED); picks = []
    for lo, hi in [(0.02, 0.10), (0.25, 0.40), (0.45, 0.55), (0.61, 0.69), (0.75, 0.85), (0.92, 1.0)]:
        for want in (0, 1):
            idx = np.where((rank >= lo) & (rank <= hi) & (yte == want))[0]
            if len(idx): picks.append(int(rng.choice(idx)))
    picks = sorted(set(picks), key=lambda i: rank[i])[:12]
    samples = []
    for i in picks:
        r = dte.iloc[i]
        nan = lambda v: None if pd.isna(v) else v
        app = {'loan_amnt': float(r['loan_amnt']), 'term': str(int(r['term_months'])), 'purpose': r['purpose'],
               'annual_inc': float(r['annual_inc']), 'verification_status': r['verification_status'],
               'emp_length': None if pd.isna(r['emp_length_yrs']) else int(r['emp_length_yrs']),
               'emp_title_given': bool(pd.notna(r['emp_title'])), 'home_ownership': r['home_ownership'],
               'fico': int((r['fico_range_low'] + r['fico_range_high']) / 2), 'dti': float(r['dti']),
               'revol_util': nan(float(r['revol_util'])), 'revol_bal': float(r['revol_bal']),
               'inq_last_6mths': int(r['inq_last_6mths']), 'open_acc': int(r['open_acc']),
               'total_acc': int(r['total_acc']), 'credit_history_yrs': round(float(r['credit_history_yrs']), 1),
               'delinq_2yrs': int(r['delinq_2yrs']),
               'mths_since_last_delinq': None if pd.isna(r['mths_since_last_delinq']) else int(r['mths_since_last_delinq']),
               'pub_rec': int(r['pub_rec']),
               'mths_since_last_record': None if pd.isna(r['mths_since_last_record']) else int(r['mths_since_last_record']),
               'pub_rec_bankruptcies': int(nan(r['pub_rec_bankruptcies']) or 0), 'tax_liens': int(nan(r['tax_liens']) or 0),
               'collections_12_mths_ex_med': int(nan(r['collections_12_mths_ex_med']) or 0),
               'chargeoff_within_12_mths': int(nan(r['chargeoff_within_12_mths']) or 0),
               'acc_now_delinq': int(nan(r['acc_now_delinq']) or 0), 'delinq_amnt': float(nan(r['delinq_amnt']) or 0)}
        samples.append({'loan_id': str(r['id']), 'issued': str(r['issue'].date()), 'actual_outcome': r['loan_status'],
                        'lc_grade': r['sub_grade'], 'lc_interest_rate': float(r['int_rate']), 'applicant': app})
    with open(os.path.join(args.out, 'sample_applicants.json'), 'w') as f:
        json.dump(samples, f, indent=1)
    print(f'Saved {len(samples)} demo applicants and the model files to {args.out}/  ({time.time() - t_start:.0f}s)')


if __name__ == '__main__':
    main()
