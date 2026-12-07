"""Shared feature engineering for the Lending Club default model.

Both train_export.py (training) and app.py (the API) import this file, so an applicant
typed into the web form is transformed exactly like the loans the model learned from.
The transformations copy Step 2 and Step 5c of Mini_Project_4_Lending_Club.ipynb.
"""
import numpy as np
import pandas as pd

EMP_YEARS = {'< 1 year': 0, '1 year': 1, '10+ years': 10, **{f'{k} years': k for k in range(2, 10)}}

# Category levels seen in training (tiny groups merged, as in the notebook)
PURPOSES = ['car', 'credit_card', 'debt_consolidation', 'home_improvement', 'house', 'major_purchase',
            'medical', 'moving', 'other', 'small_business', 'vacation', 'wedding']
HOMES = ['mortgage', 'other', 'own', 'rent']
VERIFS = ['not_verified', 'source_verified', 'verified']

LABELS = {'loan_amnt': 'Loan amount', 'term_60': 'Loan term', 'log_annual_inc': 'Annual income',
          'emp_length_yrs': 'Years employed', 'emp_length_missing': 'Employment length stated',
          'emp_title_missing': 'Employer title', 'dti': 'Debt-to-income', 'delinq_2yrs': 'Delinquencies, 2 years',
          'inq_last_6mths': 'Credit inquiries, 6 months', 'open_acc': 'Open accounts', 'total_acc': 'Total accounts',
          'pub_rec': 'Public records', 'pub_rec_bankruptcies': 'Bankruptcies', 'revol_util': 'Revolving utilization',
          'collections_12_mths_ex_med': 'Collections, 12 months', 'chargeoff_within_12_mths': 'Charge-offs, 12 months',
          'acc_now_delinq': 'Accounts now delinquent', 'delinq_amnt': 'Amount now delinquent', 'tax_liens': 'Tax liens',
          'log_revol_bal': 'Revolving balance', 'ever_delinquent': 'Delinquency on record',
          'months_since_delinq': 'Months since delinquency', 'ever_public_record': 'Public record on file',
          'months_since_record': 'Months since public record', 'credit_history_yrs': 'Credit history length',
          'loan_to_income': 'Loan-to-income', 'revol_to_income': 'Revolving balance-to-income',
          'open_acc_share': 'Share of accounts open', 'log_monthly_debt': 'Monthly debt payments',
          'fico': 'FICO score'}
# One-hot columns are reported as one factor
GROUPS = {'purpose_': 'Loan purpose', 'home_': 'Home ownership', 'verif_': 'Income verification'}

FICO_COLS = ['fico']


def clean_raw(df):
    """Step 2a/2b: LC text fields to numbers and dates; early-loan coding fix for the 'months since' fields."""
    df = df.copy()
    df['issue'] = pd.to_datetime(df['issue_d'], format='%b-%Y')
    df['term_months'] = df['term'].str.extract(r'(\d+)', expand=False).astype(int)
    df['int_rate'] = df['int_rate'].astype(str).str.strip().str.rstrip('%').astype(float)
    df['revol_util'] = pd.to_numeric(df['revol_util'].astype(str).str.strip().str.rstrip('%'), errors='coerce')
    df['emp_length_yrs'] = df['emp_length'].map(EMP_YEARS)
    df['earliest_cr'] = pd.to_datetime(df['earliest_cr_line'], format='%b-%Y', errors='coerce')
    df['credit_history_yrs'] = (df['issue'] - df['earliest_cr']).dt.days / 365.25
    for c in ['mths_since_last_delinq', 'mths_since_last_record']:
        df.loc[df[c] == 0, c] = np.nan                 # 0 meant "none on record" before April 2008
    return df


def build_features(d):
    """Step 5c. `d` holds one row per applicant with these columns:
    loan_amnt, term_months, annual_inc, emp_length_yrs (NaN = not given), emp_title_missing (0/1), dti,
    delinq_2yrs, inq_last_6mths, open_acc, total_acc, pub_rec, pub_rec_bankruptcies, revol_util, revol_bal,
    collections_12_mths_ex_med, chargeoff_within_12_mths, acc_now_delinq, delinq_amnt, tax_liens,
    mths_since_last_delinq (NaN = never), mths_since_last_record (NaN = never), credit_history_yrs,
    purpose, home_ownership, verification_status, fico (NaN allowed).
    Returns the application-data columns plus 'fico'."""
    X = pd.DataFrame(index=d.index)
    X['loan_amnt'] = d['loan_amnt'].astype(float)
    X['term_60'] = (d['term_months'] == 60).astype(int)
    X['log_annual_inc'] = np.log1p(d['annual_inc'].astype(float))
    X['emp_length_yrs'] = d['emp_length_yrs']
    X['emp_length_missing'] = d['emp_length_yrs'].isna().astype(int)
    X['emp_title_missing'] = d['emp_title_missing'].astype(int)
    for c in ['dti', 'delinq_2yrs', 'inq_last_6mths', 'open_acc', 'total_acc', 'pub_rec', 'pub_rec_bankruptcies',
              'revol_util', 'collections_12_mths_ex_med', 'chargeoff_within_12_mths', 'acc_now_delinq',
              'delinq_amnt', 'tax_liens']:
        X[c] = d[c].astype(float)
    X['log_revol_bal'] = np.log1p(d['revol_bal'].astype(float))
    X['ever_delinquent'] = d['mths_since_last_delinq'].notna().astype(int)
    X['months_since_delinq'] = d['mths_since_last_delinq'].clip(upper=120).fillna(120)
    X['ever_public_record'] = d['mths_since_last_record'].notna().astype(int)
    X['months_since_record'] = d['mths_since_last_record'].clip(upper=120).fillna(120)
    X['credit_history_yrs'] = d['credit_history_yrs'].astype(float)
    income = d['annual_inc'].astype(float).where(d['annual_inc'] > 0)
    X['loan_to_income'] = (d['loan_amnt'] / income).clip(upper=1.0)
    X['revol_to_income'] = (d['revol_bal'] / income).clip(upper=3.0)
    X['open_acc_share'] = (d['open_acc'] / d['total_acc'].where(d['total_acc'] > 0)).clip(upper=1.0)
    X['log_monthly_debt'] = np.log1p(d['dti'] / 100 * d['annual_inc'] / 12)
    purpose = d['purpose'].replace({'educational': 'other', 'renewable_energy': 'other'})
    home = d['home_ownership'].str.upper().replace({'NONE': 'OTHER'}).str.lower()
    verif = d['verification_status'].str.lower().str.replace(' ', '_')
    for p in PURPOSES: X[f'purpose_{p}'] = (purpose == p).astype(int)
    for h in HOMES: X[f'home_{h}'] = (home == h).astype(int)
    for v in VERIFS: X[f'verif_{v}'] = (verif == v).astype(int)
    X['fico'] = d['fico'].astype(float)
    return X


def lc_to_model_frame(df):
    """LC data (after clean_raw) -> the column layout build_features expects."""
    out = df[['loan_amnt', 'term_months', 'annual_inc', 'emp_length_yrs', 'dti', 'delinq_2yrs', 'inq_last_6mths',
              'open_acc', 'total_acc', 'pub_rec', 'pub_rec_bankruptcies', 'revol_util', 'revol_bal',
              'collections_12_mths_ex_med', 'chargeoff_within_12_mths', 'acc_now_delinq', 'delinq_amnt',
              'tax_liens', 'mths_since_last_delinq', 'mths_since_last_record', 'credit_history_yrs',
              'purpose', 'home_ownership', 'verification_status']].copy()
    out['emp_title_missing'] = df['emp_title'].isna().astype(int)
    out['fico'] = (df['fico_range_low'] + df['fico_range_high']) / 2
    return out


# ---------------------------------------------------------------------------------------------
# API input schema: one entry per field an underwriter types in. The web form is built from this.
# type: number | int | choice | bool.  'optional' fields may be left blank (blank has a meaning).
# ---------------------------------------------------------------------------------------------
FIELDS = {
    'loan_amnt': dict(label='Loan amount requested', unit='$', type='number', default=12000, min=500, max=35000,
                      section='Loan request'),
    'term': dict(label='Term', type='choice', default='36', choices={'36': '36 months', '60': '60 months'},
                 section='Loan request'),
    'purpose': dict(label='Loan purpose', type='choice', default='debt_consolidation', section='Loan request',
                    choices={'debt_consolidation': 'Debt consolidation', 'credit_card': 'Credit card refinancing',
                             'home_improvement': 'Home improvement', 'major_purchase': 'Major purchase',
                             'small_business': 'Small business', 'car': 'Car', 'medical': 'Medical',
                             'moving': 'Moving', 'house': 'House', 'wedding': 'Wedding', 'vacation': 'Vacation',
                             'other': 'Other'}),
    'annual_inc': dict(label='Annual income', unit='$', type='number', default=65000, min=1000, max=10000000,
                       section='Income & employment'),
    'verification_status': dict(label='Income verification', type='choice', default='Not Verified',
                                section='Income & employment',
                                choices={'Not Verified': 'Not verified', 'Source Verified': 'Source verified',
                                         'Verified': 'Verified'}),
    'emp_length': dict(label='Years with current employer', type='int', default=5, min=0, max=10, optional=True,
                       help='0 = under 1 year, 10 = 10 or more. Leave blank if not given.',
                       section='Income & employment'),
    'emp_title_given': dict(label='Employer / job title provided', type='bool', default=True,
                            section='Income & employment'),
    'home_ownership': dict(label='Home ownership', type='choice', default='RENT', section='Income & employment',
                           choices={'RENT': 'Rent', 'MORTGAGE': 'Mortgage', 'OWN': 'Own', 'OTHER': 'Other'}),
    'fico': dict(label='FICO score', type='int', default=710, min=300, max=850, optional=True,
                 help='Leave blank to score with application data only (no credit score).',
                 section='Credit profile'),
    'dti': dict(label='Debt-to-income ratio', unit='%', type='number', default=15, min=0, max=60,
                help='Monthly debt payments (excluding mortgage and this loan) / monthly income.',
                section='Credit profile'),
    'revol_util': dict(label='Revolving utilization', unit='%', type='number', default=50, min=0, max=150,
                       section='Credit profile'),
    'revol_bal': dict(label='Revolving balance', unit='$', type='number', default=12000, min=0, max=2000000,
                      section='Credit profile'),
    'inq_last_6mths': dict(label='Credit inquiries, last 6 months', type='int', default=1, min=0, max=30,
                           section='Credit profile'),
    'open_acc': dict(label='Open credit lines', type='int', default=9, min=0, max=90, section='Credit profile'),
    'total_acc': dict(label='Total credit lines (ever)', type='int', default=22, min=1, max=150,
                      section='Credit profile'),
    'credit_history_yrs': dict(label='Length of credit history', unit='years', type='number', default=14, min=0,
                               max=70, section='Credit history'),
    'delinq_2yrs': dict(label='Delinquencies (30+ days), last 2 years', type='int', default=0, min=0, max=30,
                        section='Credit history'),
    'mths_since_last_delinq': dict(label='Months since last delinquency', type='int', default=None, min=1, max=200,
                                   optional=True, help='Leave blank if none on record.', section='Credit history'),
    'pub_rec': dict(label='Derogatory public records', type='int', default=0, min=0, max=20, section='Credit history'),
    'mths_since_last_record': dict(label='Months since last public record', type='int', default=None, min=1,
                                   max=200, optional=True, help='Leave blank if none on record.',
                                   section='Credit history'),
    'pub_rec_bankruptcies': dict(label='Bankruptcies', type='int', default=0, min=0, max=10, section='Credit history'),
    'tax_liens': dict(label='Tax liens', type='int', default=0, min=0, max=20, section='Credit history', advanced=True),
    'collections_12_mths_ex_med': dict(label='Collections, last 12 months (excl. medical)', type='int', default=0,
                                       min=0, max=20, section='Credit history', advanced=True),
    'chargeoff_within_12_mths': dict(label='Charge-offs, last 12 months', type='int', default=0, min=0, max=20,
                                     section='Credit history', advanced=True),
    'acc_now_delinq': dict(label='Accounts now delinquent', type='int', default=0, min=0, max=20,
                           section='Credit history', advanced=True),
    'delinq_amnt': dict(label='Amount now past due', unit='$', type='number', default=0, min=0, max=1000000,
                        section='Credit history', advanced=True),
}


class InputError(ValueError):
    pass


def parse_applicant(raw):
    """Validate one applicant from query-string or JSON values (all may be strings).
    Returns (clean dict, list of notes about defaults that were filled in)."""
    clean, notes = {}, []
    for key, f in FIELDS.items():
        v = raw.get(key)
        if isinstance(v, str): v = v.strip()
        if v is None or v == '':
            if key == 'emp_length' and key not in raw:
                clean[key] = f['default']                  # left out of the request, not "applicant gave none"
                notes.append(f"{f['label']} not given: used {f['default']} (send emp_length= blank for 'not stated')")
            elif f.get('optional'):
                clean[key] = None
            else:
                clean[key] = f['default']
                if not f.get('advanced'):
                    notes.append(f"{f['label']} not given: used {f['default']}")
            continue
        try:
            if f['type'] == 'choice':
                norm = lambda x: str(x).strip().lower().replace('_', ' ')
                match = {norm(c): c for c in f['choices']}
                if norm(v) not in match: raise InputError
                clean[key] = match[norm(v)]
                continue
            if f['type'] == 'bool':
                s = str(v).lower()
                if s in ('1', 'true', 'yes', 'y', 'on'): clean[key] = True
                elif s in ('0', 'false', 'no', 'n', 'off'): clean[key] = False
                else: raise InputError
                continue
            num = float(str(v).replace(',', '').replace('$', '').replace('%', ''))
            if not np.isfinite(num): raise InputError
        except (InputError, ValueError):
            allowed = f" (one of: {', '.join(f['choices'])})" if f['type'] == 'choice' else ''
            raise InputError(f"{f['label']} ({key}): '{raw.get(key)}' is not a valid value{allowed}")
        if num < f['min'] or num > f['max']:
            raise InputError(f"{f['label']} ({key}) must be between {f['min']:,} and {f['max']:,}; got {num:,}")
        clean[key] = int(round(num)) if f['type'] == 'int' else num
    return clean, notes


def to_model_frame(rows):
    """Clean applicant dicts (from parse_applicant) -> the column layout build_features expects."""
    if isinstance(rows, dict): rows = [rows]
    d = pd.DataFrame(rows)
    out = pd.DataFrame(index=d.index)
    for c in ['loan_amnt', 'annual_inc', 'dti', 'delinq_2yrs', 'inq_last_6mths', 'open_acc', 'total_acc', 'pub_rec',
              'pub_rec_bankruptcies', 'revol_util', 'revol_bal', 'collections_12_mths_ex_med',
              'chargeoff_within_12_mths', 'acc_now_delinq', 'delinq_amnt', 'tax_liens', 'credit_history_yrs']:
        out[c] = pd.to_numeric(d[c], errors='coerce').astype(float)
    out['term_months'] = pd.to_numeric(d['term']).astype(int)
    out['emp_length_yrs'] = pd.to_numeric(d['emp_length'], errors='coerce').astype(float)
    out['emp_title_missing'] = (~d['emp_title_given'].astype(bool)).astype(int)
    out['mths_since_last_delinq'] = pd.to_numeric(d['mths_since_last_delinq'], errors='coerce').astype(float)
    out['mths_since_last_record'] = pd.to_numeric(d['mths_since_last_record'], errors='coerce').astype(float)
    out['purpose'] = d['purpose']; out['home_ownership'] = d['home_ownership']
    out['verification_status'] = d['verification_status']
    out['fico'] = pd.to_numeric(d['fico'], errors='coerce').astype(float)
    return out
