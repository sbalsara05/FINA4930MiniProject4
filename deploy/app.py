"""Lending Club underwriting API (Flask).

Run locally:   python app.py            -> http://127.0.0.1:5000
On PythonAnywhere the WSGI file imports `app` from this module (see DEPLOY.md).

Endpoints
  GET  /                      the underwriter web form (static/index.html)
  GET  /api/score?...         score one applicant from URL parameters, JSON out (browser-friendly)
  POST /api/score             the same with a JSON body
  GET  /api/examples          held-out test-period applicants, each with a ready-made /api/score URL
  GET  /api/schema            the input fields, their ranges and defaults
  GET  /api/model             model card: test AUC, cutoffs, what the decision rule did on the test period
  GET  /api/health            liveness check
"""
import json, math, os
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import xgboost as xgb
from flask import Flask, jsonify, request, send_from_directory

import lc_features as F

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'model')

with open(os.path.join(MODEL_DIR, 'model_card.json')) as f:
    CARD = json.load(f)
BOOSTERS = {}
for key, m in CARD['models'].items():
    b = xgb.Booster(); b.load_model(os.path.join(MODEL_DIR, m['file'])); BOOSTERS[key] = b
with open(os.path.join(MODEL_DIR, 'sample_applicants.json')) as f:
    SAMPLES = json.load(f)

app = Flask(__name__, static_folder=os.path.join(HERE, 'static'), static_url_path='/static')
app.json.sort_keys = False


@app.after_request
def cors(resp):                       # lets a front end hosted elsewhere call the API
    resp.headers['Access-Control-Allow-Origin'] = '*'
    resp.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return resp


def sigmoid(z): return 1 / (1 + math.exp(-z))


TIER_NAMES = {1: 'Very low', 2: 'Low', 3: 'Moderate', 4: 'Elevated', 5: 'High'}


def explain(key, X):
    """Per-applicant drivers: XGBoost's exact tree SHAP values (log-odds), one-hot groups combined,
    converted to percentage points of default probability."""
    m = CARD['models'][key]
    dm = xgb.DMatrix(X[m['columns']].values.astype(float), feature_names=m['columns'])
    margin = float(BOOSTERS[key].predict(dm, output_margin=True)[0])
    contrib = BOOSTERS[key].predict(dm, pred_contribs=True)[0]          # last value = bias
    p = sigmoid(margin)
    grouped = {}
    for col, c in zip(m['columns'], contrib[:-1]):
        name = next((g for pre, g in F.GROUPS.items() if col.startswith(pre)), F.LABELS.get(col, col))
        grouped[name] = grouped.get(name, 0.0) + float(c)
    drivers = [{'factor': k, 'effect': 'raises risk' if v > 0 else 'lowers risk',
                'impact_pct_points': round(100 * (p - sigmoid(margin - v)), 2), 'log_odds': round(v, 4)}
               for k, v in grouped.items()]
    drivers.sort(key=lambda d: -abs(d['log_odds']))
    return p, drivers


def describe_value(factor, a):
    """The applicant's own value for a factor, in plain words, for the drivers table."""
    money = lambda v: f'${v:,.0f}'
    lti = a['loan_amnt'] / a['annual_inc'] if a['annual_inc'] else None
    vals = {
        'Loan amount': money(a['loan_amnt']), 'Loan term': f"{a['term']} months",
        'Annual income': money(a['annual_inc']), 'Years employed': 'not given' if a['emp_length'] is None else
        ('under 1' if a['emp_length'] == 0 else ('10+' if a['emp_length'] >= 10 else str(a['emp_length']))),
        'Employment length stated': 'no' if a['emp_length'] is None else 'yes',
        'Employer title': 'given' if a['emp_title_given'] else 'not given',
        'Debt-to-income': f"{a['dti']:.1f}%", 'Revolving utilization': f"{a['revol_util']:.0f}%",
        'Revolving balance': money(a['revol_bal']), 'Credit inquiries, 6 months': str(a['inq_last_6mths']),
        'Open accounts': str(a['open_acc']), 'Total accounts': str(a['total_acc']),
        'Credit history length': f"{a['credit_history_yrs']:.1f} years", 'FICO score': str(a['fico']),
        'Loan-to-income': f'{lti:.0%}' if lti is not None else 'n/a',
        'Revolving balance-to-income': f"{a['revol_bal'] / a['annual_inc']:.0%}" if a['annual_inc'] else 'n/a',
        'Share of accounts open': f"{a['open_acc'] / a['total_acc']:.0%}" if a['total_acc'] else 'n/a',
        'Monthly debt payments': money(a['dti'] / 100 * a['annual_inc'] / 12),
        'Loan purpose': F.FIELDS['purpose']['choices'][a['purpose']],
        'Home ownership': F.FIELDS['home_ownership']['choices'][a['home_ownership']],
        'Income verification': F.FIELDS['verification_status']['choices'][a['verification_status']],
        'Delinquencies, 2 years': str(a['delinq_2yrs']), 'Public records': str(a['pub_rec']),
        'Bankruptcies': str(a['pub_rec_bankruptcies']), 'Tax liens': str(a['tax_liens']),
        'Delinquency on record': 'yes' if a['mths_since_last_delinq'] is not None else 'none on record',
        'Months since delinquency': 'none on record' if a['mths_since_last_delinq'] is None else str(a['mths_since_last_delinq']),
        'Public record on file': 'yes' if a['mths_since_last_record'] is not None else 'none on record',
        'Months since public record': 'none on record' if a['mths_since_last_record'] is None else str(a['mths_since_last_record']),
        'Collections, 12 months': str(a['collections_12_mths_ex_med']),
        'Charge-offs, 12 months': str(a['chargeoff_within_12_mths']),
        'Accounts now delinquent': str(a['acc_now_delinq']), 'Amount now delinquent': money(a['delinq_amnt']),
    }
    return vals.get(factor, '')


def score_one(key, X, a):
    m = CARD['models'][key]
    p, drivers = explain(key, X)
    pct = float(np.interp(p, m['pool_quantiles'], np.linspace(0, 100, 101)))
    tier = int(np.searchsorted(m['tier_edges'], p, side='right') + 1)
    if p >= m['decline_cutoff']:
        decision = 'DECLINE'
        reason = (f"Predicted default risk is in the riskiest {m['decline_share']:.0%} of recent applicants, the group "
                  f"the decline rule removes. On the test period that group defaulted at "
                  f"{m['test_rule']['default_rate_declined']:.1%}.")
    elif p >= m['review_cutoff']:
        decision = 'REVIEW'
        reason = (f"Risk is just below the decline line (the next {CARD['review_band']:.0%} of applicants). "
                  f"Approve only after an underwriter checks income and the risk factors below. On the test period "
                  f"this band defaulted at {m['test_rule']['default_rate_review']:.1%}.")
    else:
        decision = 'APPROVE'
        reason = (f"Predicted default risk is below the review line. On the test period applicants in this range "
                  f"defaulted at {m['test_rule']['default_rate_auto_approve']:.1%}.")
    for d in drivers: d['applicant_value'] = describe_value(d['factor'], a)
    lgd = CARD['loss_given_default']
    return {
        'model': m['name'],
        'probability_of_default': round(p, 4),
        'decision': decision, 'decision_reason': reason,
        'risk_tier': tier, 'risk_tier_label': TIER_NAMES[tier],
        'tier_default_rate_test': round(m['tier_default_rate_test'][str(tier)], 4),
        'riskier_than_pct_of_applicants': round(pct, 1),
        'expected_loss_usd': round(p * lgd * a['loan_amnt'], 2),
        'expected_loss_pct_of_loan': round(100 * p * lgd, 2),
        'top_risk_drivers': [d for d in drivers if d['log_odds'] > 0][:5],
        'top_protective_factors': [d for d in drivers if d['log_odds'] < 0][:5],
        'cutoffs': {'review_if_pd_at_least': round(m['review_cutoff'], 4),
                    'decline_if_pd_at_least': round(m['decline_cutoff'], 4)},
        'model_test_auc': round(m['test_auc'], 4),
    }


def score(raw):
    a, notes = F.parse_applicant(raw)
    X = F.build_features(F.to_model_frame(a))
    X = X.fillna({c: CARD['medians'][c] for c in X.columns if c in CARD['medians']})
    no_score = score_one('app', X, a)
    if a['fico'] is not None:
        primary, used = score_one('app_fico', X, a), 'app_fico'
    else:
        primary, used = no_score, 'app'
        notes.append('No FICO given: scored with the application-data model.')
    out = {
        'decision': primary['decision'],
        'probability_of_default': primary['probability_of_default'],
        'summary': (f"{primary['decision']}: {primary['probability_of_default']:.1%} predicted chance of default "
                    f"(risk tier {primary['risk_tier']}, {primary['risk_tier_label'].lower()}); expected loss "
                    f"${primary['expected_loss_usd']:,.0f} on a ${a['loan_amnt']:,.0f} loan."),
        'primary': primary,
        'second_opinion_without_fico': no_score if used == 'app_fico' else None,
        'applicant': a,
        'notes': notes,
        'context': {'average_default_rate_test_period': round(CARD['default_rate_test'], 4),
                    'loss_given_default': round(CARD['loss_given_default'], 4),
                    'validated_on': f"{CARD['n_test']:,} loans issued {CARD['test_period'][0]} to {CARD['test_period'][1]}",
                    'uses_lc_grade': False},
    }
    return out


@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/api/health')
def health():
    return jsonify(status='ok', models=list(BOOSTERS), xgboost=xgb.__version__)


@app.route('/api/score', methods=['GET', 'POST', 'OPTIONS'])
def api_score():
    if request.method == 'OPTIONS':
        return ('', 204)
    raw = request.get_json(silent=True) if request.method == 'POST' else request.args.to_dict()
    if not raw:
        return jsonify(error='No applicant data. Pass fields as URL parameters, e.g. /api/score?loan_amnt=10000'
                             '&annual_inc=60000&fico=700&dti=15, or see /api/schema and /api/examples.'), 400
    try:
        return jsonify(score(raw))
    except F.InputError as e:
        return jsonify(error=str(e)), 400


def example_url(app_fields):
    q = {k: ('' if v is None else v) for k, v in app_fields.items()}
    q['emp_title_given'] = 'yes' if app_fields['emp_title_given'] else 'no'
    return request.host_url.rstrip('/') + '/api/score?' + urlencode(q)


@app.route('/api/examples')
def examples():
    out = []
    for s in SAMPLES:
        r = score(s['applicant'])
        out.append({'loan_id': s['loan_id'], 'issued': s['issued'], 'actual_outcome': s['actual_outcome'],
                    'lc_grade_assigned': s['lc_grade'], 'model_decision': r['decision'],
                    'probability_of_default': r['probability_of_default'],
                    'url': example_url(s['applicant']), 'applicant': s['applicant']})
    return jsonify(note='Real loans from the test period (the model never saw them), with what actually happened.',
                   examples=out)


@app.route('/api/schema')
def schema():
    return jsonify(fields=F.FIELDS)


@app.route('/api/model')
def model():
    keep = ['name', 'params', 'cv_auc', 'test_auc', 'decline_share', 'decline_cutoff', 'review_cutoff',
            'tier_edges', 'tier_default_rate_test', 'test_rule', 'calibration_test']
    return jsonify({**{k: CARD[k] for k in ['trained', 'data_date', 'train_period', 'test_period', 'n_train', 'n_test',
                                            'default_rate_train', 'default_rate_test', 'loss_given_default',
                                            'baselines_test_auc', 'review_band']},
                    'models': {k: {f: m[f] for f in keep} for k, m in CARD['models'].items()}})


if __name__ == '__main__':
    app.run(debug=False, port=int(os.environ.get('PORT', 5000)))
