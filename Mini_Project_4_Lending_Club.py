# Mini Project 4 · Lending Club default prediction (FINA 4390)
# The same code as Mini_Project_4_Lending_Club.ipynb, as a plain Python file.
# Cells are marked with '# %%', so VS Code, Spyder or PyCharm can run them one at a time.
# To run it all: put LoanStats.zip in the same folder and run  python Mini_Project_4_Lending_Club.py
# Needs pandas, numpy, scikit-learn, xgboost and matplotlib. Charts are also saved to mp4_outputs/figures/.
# Outside Jupyter each chart opens in its own window: close it to let the script continue.

# %% [markdown]
# # Mini Project 4 · Lending Club: what do FICO and LC grades add to default prediction?
# **FINA 4390 · Constituency: an underwriter deciding on new loan applications**
#
# **Run it in Google Colab:** Runtime › Run all. When asked, upload `LoanStats.zip` (the zip from the brief, about 175 MB), or drag it into Colab's Files panel first. The notebook takes about 10–20 minutes. Random seeds are fixed, so a rerun reproduces every number.
#
# **Check any number in the deck:** each slide's footnote names the step it comes from. `record()` saves every deck number to `deck_numbers.json`, and Step 14 prints them all with the slide each appears on.
#
# | Step | What it does |
# |---|---|
# | 0 | Setup, versions, helper functions |
# | 1 | Load the four files |
# | 2 | Data quality checks and fixes |
# | 3 | Which loans have an outcome; define y |
# | 4 | Out-of-time train/test split |
# | 5 | Feature selection, leakage check, feature engineering |
# | 6 | Describe the data |
# | 7 | Information content of FICO and the LC grade, no model |
# | 8 | Tune the four models with time-ordered cross-validation |
# | 9 | Fit the final models on four feature sets and score the test period |
# | 10 | Does removing FICO or the LC grade matter? (bootstrap) |
# | 11 | The best model without FICO or LC grades |
# | 12 | Insights from conditional averages; what drives the model |
# | 13 | Underwriting rule: who to decline, and what it is worth |
# | 14 | Every deck number in one table |

# %% [markdown]
# ## Step 0 · Setup

# %%
# Step 0 — Setup: libraries, versions, random seed, helpers, data file
import os, sys, json, time, zipfile, warnings
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, roc_curve, precision_score, recall_score, f1_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import xgboost
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
try:
    from IPython.display import display
except ImportError:                                   # running outside Jupyter / Colab
    def display(obj): print(obj.to_string() if hasattr(obj, 'to_string') else obj)
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 50); pd.set_option('display.max_rows', 100)

SEED = 42
np.random.seed(SEED)
OUT = 'mp4_outputs'                                   # checkpoints and figures
os.makedirs(f'{OUT}/figures', exist_ok=True)
NUMBERS_FILE = 'deck_numbers.json'                    # every number the deck uses

VERSIONS = {'python': sys.version.split()[0], 'pandas': pd.__version__, 'numpy': np.__version__,
            'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__}
print('Versions:', VERSIONS)

def to_plain(v):
    """Turn numpy / pandas values into plain JSON values."""
    if isinstance(v, dict): return {str(k): to_plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [to_plain(x) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, np.floating): return None if np.isnan(v) else float(v)
    if isinstance(v, float) and np.isnan(v): return None
    if isinstance(v, pd.Timestamp): return str(v.date())
    if hasattr(v, 'isoformat'): return v.isoformat()             # datetime.date
    return v

def record(key, value, slide, step):
    """Save one deck number together with the slide it appears on and the step that produced it."""
    nums = json.load(open(NUMBERS_FILE)) if os.path.exists(NUMBERS_FILE) else {}
    nums[key] = {'value': to_plain(value), 'slide': slide, 'step': step}
    with open(NUMBERS_FILE, 'w') as f: json.dump(nums, f, indent=1)
    return value

def save_obj(name, obj): pd.to_pickle(obj, f'{OUT}/{name}.pkl')
def load_obj(name): return pd.read_pickle(f'{OUT}/{name}.pkl')

def show_fig(name):
    plt.tight_layout(); plt.savefig(f'{OUT}/figures/{name}.png', dpi=110); plt.show(); plt.close('all')

def auc(y_true, score): return roc_auc_score(y_true, score)

def add_months(dates, months):
    """First day of the month `months` after each date (vectorised)."""
    m = dates.dt.year * 12 + dates.dt.month - 1 + months
    return pd.to_datetime(pd.DataFrame({'year': m // 12, 'month': m % 12 + 1, 'day': 1}))

FICO_BINS, FICO_LABELS = [0, 679, 699, 719, 749, 900], ['<680', '680-699', '700-719', '720-749', '750+']

def rates(yv, groups):
    """Default rate and count for each group of borrowers (a conditional average)."""
    s = pd.Series(np.asarray(yv)).groupby(np.asarray(groups))
    return pd.DataFrame({'n': s.size(), 'rate': s.mean()})

def rates_both(g_tr, g_te, order, y_tr, y_te):
    """The same conditional average in the training and the test period, with a 95% margin for the test rate."""
    a, b = rates(y_tr, g_tr), rates(y_te, g_te)
    t = pd.DataFrame({'n train': a['n'], 'rate train': a['rate'], 'n test': b['n'], 'rate test': b['rate']}).reindex(order)
    t['+/- test (95%)'] = 1.96 * np.sqrt(t['rate test'] * (1 - t['rate test']) / t['n test'])
    return t

def load_modeling():
    """Reload the modeling sample saved at the end of Step 5, so any later step can be rerun on its own."""
    M = load_obj('modeling'); tm = np.asarray(M['train_mask'])
    out = dict(M)
    out.update(Xtr=M['X'][tm].reset_index(drop=True), Xte=M['X'][~tm].reset_index(drop=True),
               ytr=np.asarray(M['y'])[tm], yte=np.asarray(M['y'])[~tm],
               mtr=M['meta'][tm].reset_index(drop=True), mte=M['meta'][~tm].reset_index(drop=True))
    return out

DATA_ZIP = 'LoanStats.zip'
if not os.path.exists(DATA_ZIP):
    try:
        from google.colab import files
        print('Upload LoanStats.zip (the zip from the brief, about 175 MB):')
        files.upload()
    except ImportError:
        raise FileNotFoundError('Put LoanStats.zip in the same folder as this notebook.')
print('LoanStats.zip found:', os.path.exists(DATA_ZIP))

# %% [markdown]
# ## Step 1 · Load the four Lending Club files
# Each CSV starts with a one-line banner ("Notes offered by Prospectus…") and ends with summary lines ("Total amount funded in policy code 1…") that are not loans. `read_lc` skips the banner and keeps only rows with a numeric loan id.
#
# **Pass 1** reads only the status columns of every loan. **Pass 2** reads every modeling column, but only from the files that contain loans whose scheduled term had ended by the data date (Step 3 explains why only those loans can be used).

# %%
# Step 1a — Pass 1: status columns for every loan in the four files
if os.path.exists(NUMBERS_FILE): os.remove(NUMBERS_FILE)          # fresh run: clear old numbers
FILES = {'2007-2011': 'LoanStats3a_securev1.csv', '2012-2013': 'LoanStats3b_securev1.csv',
         '2014': 'LoanStats3c_securev1.csv', '2015': 'LoanStats3d_securev1.csv'}
zf = zipfile.ZipFile(DATA_ZIP)

def read_lc(fname, usecols=None):
    """Read one LC file: skip the banner line, drop the summary lines at the bottom."""
    with zf.open(fname) as fh:
        df = pd.read_csv(fh, skiprows=1, usecols=usecols, low_memory=False)
    is_loan = pd.to_numeric(df['id'], errors='coerce').notna()
    return df[is_loan].copy(), int((~is_loan).sum())

with zf.open(FILES['2007-2011']) as fh:
    N_COLUMNS = pd.read_csv(fh, skiprows=1, nrows=0).shape[1]

parts, not_loans = [], {}
for label, fname in FILES.items():
    part, n_drop = read_lc(fname, usecols=['id', 'issue_d', 'term', 'loan_status', 'last_credit_pull_d'])
    part['file'] = label; parts.append(part); not_loans[label] = n_drop
status = pd.concat(parts, ignore_index=True)
status['issue'] = pd.to_datetime(status['issue_d'], format='%b-%Y')
status['term_months'] = status['term'].str.extract(r'(\d+)', expand=False).astype(int)
status['last_pull'] = pd.to_datetime(status['last_credit_pull_d'], format='%b-%Y', errors='coerce')
SNAPSHOT = status['last_pull'].max()                 # latest credit pull = when the data was pulled
status['scheduled_end'] = add_months(status['issue'], status['term_months'])
status['term_ended'] = status['scheduled_end'] <= SNAPSHOT

per_file = status.groupby('file', sort=False).agg(loans=('id', 'size'), first_issue=('issue', 'min'),
                                                  last_issue=('issue', 'max'), term_ended=('term_ended', 'sum'))
print('Columns per file:', N_COLUMNS)
print('Non-loan rows dropped (banner / summary lines):', not_loans)
display(per_file)
print(f'Total loans: {len(status):,} | duplicate ids: {status["id"].duplicated().sum()}')
print('Data date (latest credit pull in the files):', SNAPSHOT.date())

record('n_loans_all', len(status), 'The data', 'Step 1a')
record('n_columns', N_COLUMNS, 'The data', 'Step 1a')
record('first_issue', status['issue'].min(), 'The data', 'Step 1a')
record('last_issue', status['issue'].max(), 'The data', 'Step 1a')
record('loans_per_file', per_file['loans'].to_dict(), 'The data', 'Step 1a')
record('snapshot', SNAPSHOT, 'Data issues and fixes', 'Step 1a')

# %%
# Step 1b — Pass 2: every modeling column, from the files that hold loans whose term had ended
TEXT_COLS = {'desc', 'url', 'title'}                  # free text and web links: not used
files_needed = [lab for lab in FILES if per_file.loc[lab, 'term_ended'] > 0]
print('Files with loans whose term had ended by the data date:', files_needed)
parts = []
for label in files_needed:
    part, _ = read_lc(FILES[label], usecols=lambda c: c not in TEXT_COLS)
    part['file'] = label; parts.append(part)
raw = pd.concat(parts, ignore_index=True)
print(f'Pass 2: {len(raw):,} loans x {raw.shape[1] - 1} columns')

# %% [markdown]
# ## Step 2 · Data quality checks and fixes
# What we found: numbers stored as text; a coding change in early loans (before April 2008, "no delinquency on record" was entered as 0 instead of left blank); extreme incomes; tiny categories. Leakage and mostly-empty fields are handled in Step 5.

# %%
# Step 2a — Convert text fields to numbers and dates
df = raw.copy()
df['issue'] = pd.to_datetime(df['issue_d'], format='%b-%Y')
df['term_months'] = df['term'].str.extract(r'(\d+)', expand=False).astype(int)
df['int_rate'] = df['int_rate'].astype(str).str.strip().str.rstrip('%').astype(float)
df['revol_util'] = pd.to_numeric(df['revol_util'].astype(str).str.strip().str.rstrip('%'), errors='coerce')
EMP_YEARS = {'< 1 year': 0, '1 year': 1, '10+ years': 10, **{f'{k} years': k for k in range(2, 10)}}
df['emp_length_yrs'] = df['emp_length'].map(EMP_YEARS)            # 'n/a' or blank -> missing
df['earliest_cr'] = pd.to_datetime(df['earliest_cr_line'], format='%b-%Y', errors='coerce')
print('First loan, as stored:', raw[['int_rate', 'revol_util', 'term', 'emp_length']].iloc[0].to_dict())
print('First loan, converted:', df[['int_rate', 'revol_util', 'term_months', 'emp_length_yrs']].iloc[0].to_dict())
print('Duplicate loan ids:', df['id'].duplicated().sum())

# Step 2b — Coding change: early loans store "none on record" as 0 instead of blank
MONTHS_SINCE = ['mths_since_last_delinq', 'mths_since_last_record']
zero_share = pd.DataFrame({c: (df[c] == 0).groupby(df['issue'].dt.year).mean().round(3) for c in MONTHS_SINCE})
print('\nShare of loans whose value is exactly 0, by year issued:'); display(zero_share)
n_recoded = int((df[MONTHS_SINCE] == 0).any(axis=1).sum())
for c in MONTHS_SINCE:
    df.loc[df[c] == 0, c] = np.nan                    # 0 meant "none on record", the same as blank later on
print(f'Loans recoded from 0 to "none on record": {n_recoded:,}')
record('n_zero_recoded', n_recoded, 'Data issues and fixes', 'Step 2b')

# Step 2c — Extreme values and tiny categories
display(df[['annual_inc', 'loan_amnt', 'dti', 'revol_util', 'revol_bal']].describe(percentiles=[.01, .5, .99]).T.round(1))
print('Home ownership:', df['home_ownership'].value_counts().to_dict())
print('Smallest purposes:', df['purpose'].value_counts().tail(4).to_dict())
record('max_income', df['annual_inc'].max(), 'Data issues and fixes', 'Step 2c')
record('p99_income', df['annual_inc'].quantile(0.99), 'Data issues and fixes', 'Step 2c')

# %% [markdown]
# ## Step 3 · Which loans have an outcome? Defining y
# On the data date most loans were still being repaid ("Current"), so their outcome is unknown. Counting them as "did not default" would make recent loans look safe only because they have not had time to fail. We keep loans whose **scheduled term had ended by the data date**, that met LC's current credit policy, and whose status is final.
#
# **y = 1** if the loan was *Charged Off* or in *Default*; **y = 0** if *Fully Paid*.

# %%
# Step 3a — How many loans had finished on the data date, by year issued
OLD_POLICY = 'Does not meet the credit policy. Status:'
status['finished'] = status['loan_status'].str.replace(OLD_POLICY, '', regex=False).isin(['Fully Paid', 'Charged Off', 'Default'])
status['bad'] = status['loan_status'].str.replace(OLD_POLICY, '', regex=False).isin(['Charged Off', 'Default'])
status['year'] = status['issue'].dt.year
display(status['loan_status'].value_counts())
by_year = status.groupby('year').agg(loans=('id', 'size'), share_finished=('finished', 'mean'),
                                     share_term_ended=('term_ended', 'mean'), naive_default_rate=('bad', 'mean'))
by_year['default_rate_finished_only'] = status[status['finished']].groupby('year')['bad'].mean()
display(by_year.round(3))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].bar(by_year.index.astype(str), by_year['share_finished'] * 100, color='#2E6F95')
ax[0].set_title('Share of loans finished on the data date (%)')
ax[1].plot(by_year.index.astype(str), by_year['naive_default_rate'] * 100, marker='o', label='Current counted as "no default"')
ax[1].plot(by_year.index.astype(str), by_year['default_rate_finished_only'] * 100, marker='o', label='Finished loans only')
ax[1].set_title('Default rate by year issued (%)'); ax[1].legend()
show_fig('step3_finished_by_year')

n_current = int((status['loan_status'] == 'Current').sum())
record('n_current', n_current, 'Data issues and fixes', 'Step 3a')
record('share_current', n_current / len(status), 'Data issues and fixes', 'Step 3a')
record('finished_by_year', by_year['share_finished'].round(4).to_dict(), 'Why only finished loans', 'Step 3a')
record('naive_rate_by_year', by_year['naive_default_rate'].round(4).to_dict(), 'Why only finished loans', 'Step 3a')
record('finished_rate_by_year', by_year['default_rate_finished_only'].round(4).to_dict(), 'Why only finished loans', 'Step 3a')

# %%
# Step 3b — The modeling sample (a funnel) and the y variable
df['scheduled_end'] = add_months(df['issue'], df['term_months'])
keep1 = df['scheduled_end'] <= SNAPSHOT
keep2 = keep1 & ~df['loan_status'].str.startswith(OLD_POLICY)
keep3 = keep2 & df['loan_status'].isin(['Fully Paid', 'Charged Off', 'Default'])
funnel = {'All loans in the four files': len(status),
          'Scheduled term ended by the data date': int(status['term_ended'].sum()),
          "Met LC's current credit policy": int(keep2.sum()),
          'Final status: paid off, charged off or default': int(keep3.sum())}
assert funnel['Scheduled term ended by the data date'] == int(keep1.sum())
display(pd.Series(funnel, name='loans'))
print('Removed as old-policy loans:', int((keep1 & ~keep2).sum()), '| removed as still open:', int((keep2 & ~keep3).sum()))
print(df.loc[keep2 & ~keep3, 'loan_status'].value_counts().to_dict())

data = df[keep3].copy()
data['y'] = data['loan_status'].isin(['Charged Off', 'Default']).astype(int)
print(f"\nModeling sample: {len(data):,} loans, issued {data['issue'].min().date()} to {data['issue'].max().date()}")
print(f"Default rate (y = 1): {data['y'].mean():.2%}  |  36-month share: {(data['term_months'] == 36).mean():.1%}")
rate_by_year = data.groupby(data['issue'].dt.year)['y'].agg(['size', 'mean']).round(4)
display(rate_by_year)

record('funnel', funnel, 'Data issues and fixes', 'Step 3b')
record('n_old_policy', int((keep1 & ~keep2).sum()), 'Data issues and fixes', 'Step 3b')
record('n_still_open', int((keep2 & ~keep3).sum()), 'Data issues and fixes', 'Step 3b')
record('n_sample', len(data), 'Data issues and fixes', 'Step 3b')
record('default_rate', data['y'].mean(), 'What we predict', 'Step 3b')
record('n_defaults', int(data['y'].sum()), 'What we predict', 'Step 3b')
record('sample_first_issue', data['issue'].min(), 'What we predict', 'Step 3b')
record('sample_last_issue', data['issue'].max(), 'What we predict', 'Step 3b')
record('share_36m', (data['term_months'] == 36).mean(), 'What we predict', 'Step 3b')
record('sample_rate_by_year', rate_by_year['mean'].to_dict(), 'The borrowers', 'Step 3b')
record('sample_n_by_year', rate_by_year['size'].to_dict(), 'The borrowers', 'Step 3b')

# %% [markdown]
# ## Step 4 · Out-of-time split
# An underwriter scores **future** applicants, so we train on older loans and test on the newest ones, never mixing time periods (random splitting would let the model learn from loans issued after the ones it is tested on). Training covers about 70% of the sample.

# %%
# Step 4 — Train on loans issued before October 2012, test on October 2012 to February 2013
data = data.sort_values(['issue', 'id']).reset_index(drop=True)      # time order (Step 8's folds rely on it)
TEST_START = pd.Timestamp('2012-10-01')
train_mask = (data['issue'] < TEST_START).values
split = pd.DataFrame({'loans': [train_mask.sum(), (~train_mask).sum()],
                      'defaults': [data.loc[train_mask, 'y'].sum(), data.loc[~train_mask, 'y'].sum()],
                      'default_rate': [data.loc[train_mask, 'y'].mean(), data.loc[~train_mask, 'y'].mean()],
                      'first_issue': [data.loc[train_mask, 'issue'].min().date(), data.loc[~train_mask, 'issue'].min().date()],
                      'last_issue': [data.loc[train_mask, 'issue'].max().date(), data.loc[~train_mask, 'issue'].max().date()]},
                     index=['train', 'test'])
display(split)
print(f'Training share of the sample: {train_mask.mean():.1%}')
print('60-month loans in test:', int((data.loc[~train_mask, "term_months"] == 60).sum()),
      '(no 60-month loan issued after Feb 2011 had reached its end by the data date)')
for k in ['train', 'test']:
    record(f'n_{k}', split.loc[k, 'loans'], 'What we predict', 'Step 4')
    record(f'defaults_{k}', split.loc[k, 'defaults'], 'What we predict', 'Step 4')
    record(f'rate_{k}', split.loc[k, 'default_rate'], 'What we predict', 'Step 4')
    record(f'first_{k}', split.loc[k, 'first_issue'], 'What we predict', 'Step 4')
    record(f'last_{k}', split.loc[k, 'last_issue'], 'What we predict', 'Step 4')
record('train_share', train_mask.mean(), 'What we predict', 'Step 4')

# %% [markdown]
# ## Step 5 · Feature selection, leakage check and feature engineering
# An underwriter decides **before** the loan is issued, so a feature is allowed only if it is known at application time.
# * **Post-issue columns** (payments, recoveries, last FICO pull…) describe what happened after the loan was made. They are kept only to measure profit in Step 13, never as features.
# * Also removed: ids, free text and links; geography (ZIP code and state can stand in for protected groups, a fair-lending risk); funding-process fields; fields that are mostly empty in this period.
# * The **LC grade group** is grade/sub-grade, interest rate and installment: LC sets the rate from the sub-grade, and the installment is the payment formula on amount, rate and term, so removing the grade means removing all three.

# %%
# Step 5a — Evidence that post-issue columns give the outcome away
POST_ISSUE = ['out_prncp', 'out_prncp_inv', 'total_pymnt', 'total_pymnt_inv', 'total_rec_prncp', 'total_rec_int',
              'total_rec_late_fee', 'recoveries', 'collection_recovery_fee', 'last_pymnt_d', 'last_pymnt_amnt',
              'next_pymnt_d', 'last_credit_pull_d', 'last_fico_range_high', 'last_fico_range_low', 'pymnt_plan']
g = data.groupby('y')
repaid = data['total_rec_prncp'] / data['funded_amnt']
tm = train_mask
leak = {'n_recoveries_pos': int((data['recoveries'] > 0).sum()),
        'share_bad_if_recoveries': data.loc[data['recoveries'] > 0, 'y'].mean(),
        'fico_at_issue_good': g['fico_range_low'].median()[0], 'fico_at_issue_bad': g['fico_range_low'].median()[1],
        'fico_last_good': g['last_fico_range_low'].median()[0], 'fico_last_bad': g['last_fico_range_low'].median()[1],
        'repaid_good': repaid[data['y'] == 0].median(), 'repaid_bad': repaid[data['y'] == 1].median(),
        'auc_last_fico_test': auc(data.loc[~tm, 'y'], -data.loc[~tm, 'last_fico_range_low']),
        'auc_repaid_test': auc(data.loc[~tm, 'y'], -repaid[~tm])}
display(pd.Series(leak).round(3))
for k, v in leak.items(): record(f'leak_{k}', v, 'Columns that give the answer away', 'Step 5a')
record('n_post_issue', len(POST_ISSUE), 'Columns that give the answer away', 'Step 5a')
record('post_issue_cols', POST_ISSUE, 'Appendix: feature list', 'Step 5a')

# Step 5b — Columns removed for other reasons
ID_TEXT = ['id', 'member_id', 'emp_title', 'url', 'desc', 'title']
GEOGRAPHY = ['zip_code', 'addr_state']
PROCESS = ['funded_amnt', 'funded_amnt_inv', 'initial_list_status', 'policy_code', 'application_type']
OUTCOME_TIME = ['loan_status', 'issue_d']
LC_GRADE_RAW = ['grade', 'sub_grade', 'int_rate', 'installment']
handled = set(POST_ISSUE + ID_TEXT + GEOGRAPHY + PROCESS + OUTCOME_TIME + LC_GRADE_RAW + MONTHS_SINCE + ['file'])
candidates = [c for c in raw.columns if c not in handled]
missing_train = data.loc[train_mask, candidates].isna().mean()
MOSTLY_EMPTY = sorted(missing_train[missing_train >= 0.40].index)
print(f'{len(MOSTLY_EMPTY)} fields are at least 40% empty in the training period (LC began reporting most in 2012 or later):')
print(MOSTLY_EMPTY)
print('Constant in this sample:', {c: data[c].nunique() for c in ['policy_code', 'application_type']})
record('n_mostly_empty', len(MOSTLY_EMPTY), 'Feature selection', 'Step 5b')
record('mostly_empty_cols', MOSTLY_EMPTY, 'Appendix: feature list', 'Step 5b')

# %%
# Step 5c — Build the features (all known at application time)
X = pd.DataFrame(index=data.index)
X['loan_amnt'] = data['loan_amnt']
X['term_60'] = (data['term_months'] == 60).astype(int)
X['log_annual_inc'] = np.log1p(data['annual_inc'])
X['emp_length_yrs'] = data['emp_length_yrs']
X['emp_length_missing'] = data['emp_length_yrs'].isna().astype(int)
X['emp_title_missing'] = data['emp_title'].isna().astype(int)
for c in ['dti', 'delinq_2yrs', 'inq_last_6mths', 'open_acc', 'total_acc', 'pub_rec', 'pub_rec_bankruptcies',
          'revol_util', 'collections_12_mths_ex_med', 'chargeoff_within_12_mths', 'acc_now_delinq',
          'delinq_amnt', 'tax_liens']:
    X[c] = data[c]
X['log_revol_bal'] = np.log1p(data['revol_bal'])
X['ever_delinquent'] = data['mths_since_last_delinq'].notna().astype(int)
X['months_since_delinq'] = data['mths_since_last_delinq'].clip(upper=120).fillna(120)   # none on record -> 120
X['ever_public_record'] = data['mths_since_last_record'].notna().astype(int)
X['months_since_record'] = data['mths_since_last_record'].clip(upper=120).fillna(120)
X['credit_history_yrs'] = (data['issue'] - data['earliest_cr']).dt.days / 365.25
# Engineered ratios (fixed caps, so nothing is learned from the test period)
income = data['annual_inc'].where(data['annual_inc'] > 0)
X['loan_to_income'] = (data['loan_amnt'] / income).clip(upper=1.0)
X['revol_to_income'] = (data['revol_bal'] / income).clip(upper=3.0)
X['open_acc_share'] = (data['open_acc'] / data['total_acc'].where(data['total_acc'] > 0)).clip(upper=1.0)
X['log_monthly_debt'] = np.log1p(data['dti'] / 100 * data['annual_inc'] / 12)
# Categories (tiny groups merged)
purpose = data['purpose'].replace({'educational': 'other', 'renewable_energy': 'other'})
home = data['home_ownership'].replace({'NONE': 'OTHER'})
verif = data['verification_status'].str.lower().str.replace(' ', '_')
X = X.join(pd.get_dummies(purpose, prefix='purpose').astype(int))
X = X.join(pd.get_dummies(home.str.lower(), prefix='home').astype(int))
X = X.join(pd.get_dummies(verif, prefix='verif').astype(int))
# The two score groups
X['fico'] = (data['fico_range_low'] + data['fico_range_high']) / 2
SUB_GRADE_NUM = {f'{g}{i}': k * 5 + i for k, g in enumerate('ABCDEFG') for i in range(1, 6)}   # A1 = 1 ... G5 = 35
X['sub_grade_num'] = data['sub_grade'].map(SUB_GRADE_NUM)
X['int_rate'] = data['int_rate']
X['installment'] = data['installment']

FICO_COLS = ['fico']
GRADE_COLS = ['sub_grade_num', 'int_rate', 'installment']
ENGINEERED = ['loan_to_income', 'revol_to_income', 'open_acc_share', 'log_monthly_debt']
APP_COLS = [c for c in X.columns if c not in FICO_COLS + GRADE_COLS]
FEATURE_SETS = {'App': APP_COLS, 'App+FICO': APP_COLS + FICO_COLS,
                'App+Grade': APP_COLS + GRADE_COLS, 'All': APP_COLS + FICO_COLS + GRADE_COLS}
SET_NAMES = {'App': 'Application data only', 'App+FICO': 'Application data + FICO',
             'App+Grade': 'Application data + LC grade', 'All': 'Everything (FICO + LC grade)'}
LABELS = {'loan_amnt': 'Loan amount', 'term_60': '60-month term', 'log_annual_inc': 'Annual income',
          'emp_length_yrs': 'Years employed', 'emp_length_missing': 'Years employed missing',
          'emp_title_missing': 'Employer title missing', 'dti': 'Debt-to-income', 'delinq_2yrs': 'Delinquencies, 2 years',
          'inq_last_6mths': 'Inquiries, 6 months', 'open_acc': 'Open accounts', 'total_acc': 'Total accounts',
          'pub_rec': 'Public records', 'pub_rec_bankruptcies': 'Bankruptcies', 'revol_util': 'Revolving utilization',
          'collections_12_mths_ex_med': 'Collections, 12 months', 'chargeoff_within_12_mths': 'Charge-offs, 12 months',
          'acc_now_delinq': 'Accounts now delinquent', 'delinq_amnt': 'Amount now delinquent', 'tax_liens': 'Tax liens',
          'log_revol_bal': 'Revolving balance', 'ever_delinquent': 'Ever delinquent',
          'months_since_delinq': 'Months since delinquency', 'ever_public_record': 'Ever a public record',
          'months_since_record': 'Months since public record', 'credit_history_yrs': 'Credit history length',
          'loan_to_income': 'Loan-to-income', 'revol_to_income': 'Revolving balance-to-income',
          'open_acc_share': 'Share of accounts open', 'log_monthly_debt': 'Monthly debt payments',
          'fico': 'FICO', 'sub_grade_num': 'LC sub-grade', 'int_rate': 'Interest rate', 'installment': 'Installment'}
LABELS.update({c: 'Purpose: ' + c[8:].replace('_', ' ') for c in X.columns if c.startswith('purpose_')})
LABELS.update({c: 'Home: ' + c[5:] for c in X.columns if c.startswith('home_')})
LABELS.update({c: 'Income ' + c[6:].replace('_', ' ') for c in X.columns if c.startswith('verif_')})
print(f'{len(APP_COLS)} application-data features, plus {len(FICO_COLS)} FICO and {len(GRADE_COLS)} LC grade features')
print('Missing values left (filled with training medians inside each model):', X.isna().sum()[X.isna().sum() > 0].to_dict())

# How tightly the LC grade group hangs together (why all three are removed together)
def r2_by_group(v, groups):
    fitted = v.groupby(groups).transform('mean'); return 1 - ((v - fitted) ** 2).sum() / ((v - v.mean()) ** 2).sum()
r2_sub = r2_by_group(data['int_rate'], data['sub_grade'])
r2_sub_month = r2_by_group(data['int_rate'], [data['sub_grade'], data['issue']])
r_ = data['int_rate'] / 1200
formula = data['funded_amnt'] * r_ / (1 - (1 + r_) ** (-data['term_months']))
within_1 = ((data['installment'] - formula).abs() < 1).mean()
print(f'Sub-grade explains {r2_sub:.1%} of interest-rate variation ({r2_sub_month:.1%} within an issue month); '
      f'installment matches the payment formula within $1 for {within_1:.1%} of loans')
record('n_app_features', len(APP_COLS), 'Feature selection', 'Step 5c')
record('app_features', APP_COLS, 'Appendix: feature list', 'Step 5c')
record('r2_rate_subgrade', r2_sub, 'Feature selection', 'Step 5c')
record('r2_rate_subgrade_month', r2_sub_month, 'Feature selection', 'Step 5c')
record('installment_formula_match', within_1, 'Feature selection', 'Step 5c')

# Step 5d — Save the modeling sample (checkpoint used by Steps 6–13)
meta = data[['id', 'issue', 'term_months', 'loan_amnt', 'funded_amnt', 'total_pymnt', 'collection_recovery_fee',
             'loan_status', 'grade', 'sub_grade', 'int_rate', 'purpose', 'home_ownership', 'verification_status',
             'annual_inc', 'dti', 'inq_last_6mths', 'revol_util', 'emp_length_yrs']].copy()
meta['fico'] = X['fico']; meta['emp_title_missing'] = X['emp_title_missing']
meta['loan_to_income'] = X['loan_to_income']; meta['credit_history_yrs'] = X['credit_history_yrs']
save_obj('modeling', {'X': X, 'y': data['y'].values, 'meta': meta, 'train_mask': train_mask,
                      'FEATURE_SETS': FEATURE_SETS, 'SET_NAMES': SET_NAMES, 'APP_COLS': APP_COLS,
                      'FICO_COLS': FICO_COLS, 'GRADE_COLS': GRADE_COLS, 'ENGINEERED': ENGINEERED, 'LABELS': LABELS})
print('Saved checkpoint:', f'{OUT}/modeling.pkl', X.shape)

# %% [markdown]
# ## Step 6 · Describe the data
# Typical borrowers in the training period, split by outcome, and how the key variables are distributed.

# %%
# Step 6 — Who borrows, and how defaulters differ (training period)
globals().update(load_modeling())
desc_vars = {'FICO (midpoint)': mtr['fico'], 'Annual income ($)': mtr['annual_inc'], 'Loan amount ($)': mtr['loan_amnt'],
             'Debt-to-income (%)': mtr['dti'], 'Revolving utilization (%)': mtr['revol_util'],
             'Inquiries, last 6 months': mtr['inq_last_6mths'], 'Interest rate (%)': mtr['int_rate'],
             'Credit history (years)': mtr['credit_history_yrs']}
describe = pd.DataFrame({name: {'median, all': v.median(), 'median, paid off': v[ytr == 0].median(),
                                'median, defaulted': v[ytr == 1].median()} for name, v in desc_vars.items()}).T.round(1)
display(describe)
shares = {'debt consolidation or credit card': mtr['purpose'].isin(['debt_consolidation', 'credit_card']).mean(),
          'renters': (mtr['home_ownership'] == 'RENT').mean(), '36-month term': (mtr['term_months'] == 36).mean(),
          'income verified (either way)': (mtr['verification_status'] != 'Not Verified').mean()}
print({k: round(v, 3) for k, v in shares.items()})

fig, ax = plt.subplots(2, 2, figsize=(12, 7))
for a, (name, v, bins) in zip(ax.ravel(), [('FICO (midpoint)', mtr['fico'], np.arange(660, 850, 10)),
                                         ('Debt-to-income (%)', mtr['dti'], np.arange(0, 36, 2.5)),
                                         ('Annual income ($000, capped at 250)', (mtr['annual_inc'] / 1000).clip(upper=250), np.arange(0, 260, 10)),
                                         ('Loan amount ($000)', mtr['loan_amnt'] / 1000, np.arange(0, 36, 2.5))]):
    a.hist([v[ytr == 0], v[ytr == 1]], bins=bins, density=True, label=['paid off', 'defaulted'], color=['#2E6F95', '#E07A2F'])
    a.set_title(name); a.legend()
show_fig('step6_distributions')

fico_dist = pd.cut(mtr['fico'], FICO_BINS, labels=FICO_LABELS).value_counts(normalize=True).reindex(FICO_LABELS)
record('describe_medians', describe.to_dict(orient='index'), 'The borrowers', 'Step 6')
record('describe_shares', shares, 'The borrowers', 'Step 6')
record('fico_band_share_train', fico_dist.round(4).to_dict(), 'The borrowers', 'Step 6')

# %% [markdown]
# ## Step 7 · Information content of FICO and the LC grade, without any model
# Each variable on its own: if we ranked applicants by just this one number, how well would it separate defaulters from payers? AUC = 0.5 is a coin flip; 1.0 is perfect. The direction (higher or lower = riskier) is set on the training period and then checked on the test period.

# %%
# Step 7a — One variable at a time
globals().update(load_modeling())
SINGLE = {'LC sub-grade': 'sub_grade_num', 'Interest rate (set by LC)': 'int_rate', 'FICO': 'fico',
          'Inquiries, last 6 months': 'inq_last_6mths', 'Revolving utilization': 'revol_util',
          'Debt-to-income': 'dti', 'Annual income': 'log_annual_inc', 'Loan-to-income': 'loan_to_income',
          'Employer title missing': 'emp_title_missing', 'Credit history length': 'credit_history_yrs',
          'Loan amount': 'loan_amnt'}
rows = []
for name, col in SINGLE.items():
    a_tr = auc(ytr, Xtr[col].fillna(Xtr[col].median()))
    sign = 1 if a_tr >= 0.5 else -1                   # direction fixed on training data
    a_te = auc(yte, sign * Xte[col].fillna(Xtr[col].median()))
    rows.append({'variable': name, 'riskier when': 'higher' if sign == 1 else 'lower',
                 'AUC train': max(a_tr, 1 - a_tr), 'AUC test': a_te})
single = pd.DataFrame(rows).sort_values('AUC test', ascending=False).round(4)
display(single)
record('single_auc', single.set_index('variable')[['riskier when', 'AUC train', 'AUC test']].to_dict(orient='index'),
       'Information content', 'Step 7a')

# Step 7b — Does FICO still separate risk inside one sub-grade? Does the grade still separate inside one FICO band?
def within_auc(score, groups, yv, min_n=300):
    tot, wsum = 0, 0
    for _, idx in pd.Series(range(len(yv))).groupby(np.asarray(groups)):
        yy = yv[idx.values]
        if len(yy) >= min_n and 0 < yy.sum() < len(yy):
            wsum += auc(yy, np.asarray(score)[idx.values]) * len(yy); tot += len(yy)
    return wsum / tot
fico_band_te = pd.cut(Xte['fico'], [0, 679, 699, 719, 749, 900], labels=False)
w_fico_in_grade = within_auc(-Xte['fico'].values, Xte['sub_grade_num'].values, yte)
w_grade_in_fico = within_auc(Xte['sub_grade_num'].values, fico_band_te.values, yte)
print(f'FICO inside the same sub-grade: AUC {w_fico_in_grade:.3f} | sub-grade inside the same FICO band: AUC {w_grade_in_fico:.3f}')
record('auc_fico_within_subgrade', w_fico_in_grade, 'Information content', 'Step 7b')
record('auc_grade_within_fico', w_grade_in_fico, 'Information content', 'Step 7b')

# Step 7c — Default rate by FICO band and by LC grade (conditional averages, both periods)
fico_rates = rates_both(pd.cut(mtr['fico'], FICO_BINS, labels=FICO_LABELS), pd.cut(mte['fico'], FICO_BINS, labels=FICO_LABELS),
                        FICO_LABELS, ytr, yte)
grade_rates = rates_both(mtr['grade'], mte['grade'], list('ABCDEFG'), ytr, yte)
display(fico_rates.round(4)); display(grade_rates.round(4))
fico_mean_by_grade = mtr.groupby('grade')['fico'].mean().round(0)
print('Average FICO by grade (train):', fico_mean_by_grade.to_dict())
record('fico_rates', fico_rates.round(4).to_dict(orient='index'), 'Insights', 'Step 7c')
record('grade_rates', grade_rates.round(4).to_dict(orient='index'), 'Information content', 'Step 7c')
record('fico_mean_by_grade', fico_mean_by_grade.to_dict(), 'Information content', 'Step 7c')
# %% [markdown]
# ## Step 8 · Tune the four models with time-ordered cross-validation
# The brief asks for an ANN compared with AdaBoost, Random Forest and XGBoost. Each is tuned on the training period only, with **time-ordered cross-validation**: the training loans (sorted by issue date) are cut into four blocks; train on block 1 and validate on block 2, train on blocks 1–2 and validate on 3, train on 1–3 and validate on 4. Validation loans are always newer than the loans the model learned from, as in real underwriting.
#
# Each model is tuned twice: on **application data only** and on **everything**. The "remove FICO" and "remove LC grade" variants reuse the "everything" settings, so the only thing that changes between them is the removed feature group.
#
# | Model | Settings searched (2 × 2) | Fixed |
# |---|---|---|
# | ANN (multi-layer perceptron) | hidden layers (32) or (64, 32); L2 penalty 0.1 or 1.0 | ReLU, Adam, batch 256, 30 passes over the data, inputs standardised |
# | AdaBoost | tree depth 1 or 2; learning rate 0.3 or 1.0 | 200 trees |
# | Random Forest | min. loans per leaf 20 or 100; features per split √n or 33% | 300 trees, each on a 50% bootstrap sample |
# | XGBoost | tree depth 3 or 5; learning rate 0.03 or 0.1 | 400 trees, 80% row and column sampling |
#
# Why the ANN has no early stopping: scikit-learn's early stopping watches *accuracy*, which barely moves when only 13% of loans default, so in our trials it stopped training after 13–22 passes with a worse AUC. A fixed 30 passes with a stronger L2 penalty did better in cross-validation.
#
# Missing values are filled with medians and the ANN's inputs are standardised **inside** each model, learned from that model's own training rows only, so no information leaks from validation or test loans.

# %%
# Step 8 — Models, settings searched, and evaluation helpers used in Steps 8–13
globals().update(load_modeling())
ALGOS = ['ANN', 'AdaBoost', 'Random Forest', 'XGBoost']
MODELS = ALGOS + ['Ensemble']                          # ensemble = average risk rank of the four
SETS = ['App', 'App+FICO', 'App+Grade', 'All']
ANN_FIXED = dict(activation='relu', solver='adam', learning_rate_init=1e-3, batch_size=256, max_iter=30,
                 early_stopping=False, random_state=SEED)       # 30 passes (epochs) over the training rows
GRIDS = {
    'ANN': [{'hidden_layer_sizes': h, 'alpha': a} for h in [(32,), (64, 32)] for a in [0.1, 1.0]],
    'AdaBoost': [{'max_depth': d, 'learning_rate': lr} for d in [1, 2] for lr in [0.3, 1.0]],
    'Random Forest': [{'min_samples_leaf': n, 'max_features': f} for n in [20, 100] for f in ['sqrt', 0.33]],
    'XGBoost': [{'max_depth': d, 'learning_rate': lr} for d in [3, 5] for lr in [0.03, 0.1]],
}

def make_model(algo, p):
    """Each model fills missing values with medians learned from its own training rows."""
    fill = SimpleImputer(strategy='median')
    if algo == 'ANN':
        return make_pipeline(fill, StandardScaler(), MLPClassifier(**ANN_FIXED, **p))
    if algo == 'AdaBoost':
        tree = DecisionTreeClassifier(max_depth=p['max_depth'], random_state=SEED)
        return make_pipeline(fill, AdaBoostClassifier(estimator=tree, n_estimators=200,
                                                      learning_rate=p['learning_rate'], random_state=SEED))
    if algo == 'Random Forest':
        return make_pipeline(fill, RandomForestClassifier(n_estimators=300, max_samples=0.5, n_jobs=-1,
                                                          random_state=SEED, **p))
    if algo == 'XGBoost':
        return make_pipeline(fill, XGBClassifier(n_estimators=400, subsample=0.8, colsample_bytree=0.8,
                                                 min_child_weight=5, reg_lambda=1.0, tree_method='hist',
                                                 eval_metric='auc', random_state=SEED, n_jobs=-1, **p))
    raise ValueError(algo)

FOLDS = list(TimeSeriesSplit(n_splits=3).split(Xtr))      # rows are in issue-date order (Step 4)
print('Fold sizes (train, validate):', [(len(a), len(b)) for a, b in FOLDS])
VAL_PERIODS = [(mtr['issue'].iloc[b[0]], mtr['issue'].iloc[b[-1]]) for _, b in FOLDS]
print('Validation periods:', [(str(a.date()), str(b.date())) for a, b in VAL_PERIODS])

def time_cv(algo, cols, p):
    aucs, oof = [], np.full(len(Xtr), np.nan)
    for tr_idx, va_idx in FOLDS:
        model = make_model(algo, p).fit(Xtr.iloc[tr_idx][cols], ytr[tr_idx])
        oof[va_idx] = model.predict_proba(Xtr.iloc[va_idx][cols])[:, 1]
        aucs.append(auc(ytr[va_idx], oof[va_idx]))
    return aucs, oof

def tune(algo, set_keys=('App', 'All')):
    rows, best = [], {}
    for s in set_keys:
        for p in GRIDS[algo]:
            t0 = time.time(); aucs, oof = time_cv(algo, FEATURE_SETS[s], p)
            rows.append({'model': algo, 'features': s, 'settings': str(p), 'fold 1': aucs[0], 'fold 2': aucs[1],
                         'fold 3': aucs[2], 'mean AUC': np.mean(aucs), 'seconds': round(time.time() - t0)})
            print(f'{algo:13s} {s:4s} {str(p):48s} mean AUC {np.mean(aucs):.4f}  folds {np.round(aucs, 4)}  ({time.time() - t0:.0f}s)')
            if s not in best or np.mean(aucs) > best[s]['cv_auc']:
                best[s] = {'params': p, 'cv_auc': np.mean(aucs), 'fold_aucs': aucs, 'oof': oof}
    return {'rows': rows, 'best': best}

def rank01(v): return pd.Series(np.asarray(v)).rank(pct=True).values

def flag_top(score, share):
    """1 for the riskiest `share` of applicants by score (ties broken by row order), else 0."""
    k = int(round(share * len(score))); order = np.argsort(-np.asarray(score, dtype=float), kind='stable')
    f = np.zeros(len(score), dtype=int); f[order[:k]] = 1; return f

B = 500                                                    # paired bootstrap resamples of the test period
BOOT = [np.random.default_rng(SEED + b).integers(0, len(yte), len(yte)) for b in range(B)]
def boot_drop(p_full, p_reduced):
    """AUC(full) - AUC(reduced) on the test period, with a 95% bootstrap interval and a one-sided p-value."""
    p_full, p_reduced = np.asarray(p_full, dtype=float), np.asarray(p_reduced, dtype=float)
    d = np.array([auc(yte[i], p_full[i]) - auc(yte[i], p_reduced[i]) for i in BOOT])
    return {'AUC full': auc(yte, p_full), 'AUC reduced': auc(yte, p_reduced),
            'difference': auc(yte, p_full) - auc(yte, p_reduced),
            'CI low': np.percentile(d, 2.5), 'CI high': np.percentile(d, 97.5), 'p (difference <= 0)': (d <= 0).mean()}

GRADE_RANK_TE = Xte['sub_grade_num'].values + Xte['int_rate'].values / 100   # LC's own risk order (rate breaks ties)
FICO_RANK_TE = -Xte['fico'].values                                           # lower FICO = riskier

# %%
# Step 8a — ANN (multi-layer perceptron neural network)
tuned = tune('ANN'); save_obj('tuning_ANN', tuned)

# %%
# Step 8b — AdaBoost
tuned = tune('AdaBoost'); save_obj('tuning_AdaBoost', tuned)

# %%
# Step 8c — Random Forest
tuned = tune('Random Forest'); save_obj('tuning_Random Forest', tuned)

# %%
# Step 8d — XGBoost
tuned = tune('XGBoost'); save_obj('tuning_XGBoost', tuned)

# %%
# Step 8e — Compare the tuned models and pick one for each feature set
TUNED = {a: load_obj(f'tuning_{a}') for a in ALGOS}
cv_table = pd.DataFrame([r for a in ALGOS for r in TUNED[a]['rows']])
display(cv_table.round(4))
summary = {}
for s in ['App', 'All']:
    for a in ALGOS:
        b = TUNED[a]['best'][s]
        summary[(a, s)] = {'mean AUC': b['cv_auc'], 'fold AUCs': np.round(b['fold_aucs'], 4), 'settings': b['params']}
    ens = [auc(ytr[va], np.mean([rank01(TUNED[a]['best'][s]['oof'][va]) for a in ALGOS], axis=0)) for _, va in FOLDS]
    summary[('Ensemble', s)] = {'mean AUC': np.mean(ens), 'fold AUCs': np.round(ens, 4), 'settings': 'average risk rank of the 4 models'}
cv_best = pd.DataFrame(summary).T
display(cv_best)
TIE = 0.002     # the ensemble is chosen only if it beats the best single model by more than this
CHOSEN, BEST_SINGLE = {}, {}
for s in ['App', 'All']:
    singles = {a: summary[(a, s)]['mean AUC'] for a in ALGOS}
    BEST_SINGLE[s] = max(singles, key=singles.get)
    CHOSEN[s] = 'Ensemble' if summary[('Ensemble', s)]['mean AUC'] > singles[BEST_SINGLE[s]] + TIE else BEST_SINGLE[s]
print('Best single model:', BEST_SINGLE, '| chosen:', CHOSEN)
save_obj('selection', {'CHOSEN': CHOSEN, 'BEST_SINGLE': BEST_SINGLE, 'FOLDS': FOLDS})
record('cv_auc', {s: {m: summary[(m, s)]['mean AUC'] for m in MODELS} for s in ['App', 'All']}, 'How we picked the settings', 'Step 8e')
record('cv_folds', {s: {m: summary[(m, s)]['fold AUCs'] for m in MODELS} for s in ['App', 'All']}, 'How we picked the settings', 'Step 8e')
record('best_params', {s: {a: str(TUNED[a]['best'][s]['params']) for a in ALGOS} for s in ['App', 'All']}, 'Appendix: settings searched', 'Step 8e')
record('cv_table', cv_table.round(4).to_dict(orient='records'), 'Appendix: settings searched', 'Step 8e')
record('chosen', CHOSEN, 'How we picked the settings', 'Step 8e')
record('best_single', BEST_SINGLE, 'How we picked the settings', 'Step 8e')
record('fold_sizes', [(len(a), len(b)) for a, b in FOLDS], 'How we picked the settings', 'Step 8')
record('val_periods', [(str(a.date()), str(b.date())) for a, b in VAL_PERIODS], 'How we picked the settings', 'Step 8')

# %% [markdown]
# ## Step 9 · Fit the final models and score the test period
# Each model is refit on the whole training period for each of the four feature sets (16 models), then scored once on the test period (loans issued Oct 2012 – Feb 2013), which no earlier step has used.

# %%
# Step 9a — The 16 final models
TUNED = {a: load_obj(f'tuning_{a}') for a in ALGOS}
SEL = load_obj('selection')
def params_for(a, s): return TUNED[a]['best']['App' if s == 'App' else 'All']['params']
test_pred = {}
for a in ALGOS:
    for s in SETS:
        t0 = time.time()
        model = make_model(a, params_for(a, s)).fit(Xtr[FEATURE_SETS[s]], ytr)
        test_pred[(a, s)] = model.predict_proba(Xte[FEATURE_SETS[s]])[:, 1]
        if s in ('App', 'All') and a == SEL['BEST_SINGLE'][s]:
            save_obj(f'fitted_{s}', model)                  # used for variable relevance in Step 12
        print(f'{a:13s} | {SET_NAMES[s]:31s} | test AUC {auc(yte, test_pred[(a, s)]):.4f} | {time.time() - t0:.0f}s')
for s in SETS:
    test_pred[('Ensemble', s)] = np.mean([rank01(test_pred[(a, s)]) for a in ALGOS], axis=0)
save_obj('test_pred', test_pred)

# %%
# Step 9b — Test results: AUC for every model and feature set, and classification metrics
test_pred = load_obj('test_pred')
auc_grid = pd.DataFrame({SET_NAMES[s]: {m: auc(yte, test_pred[(m, s)]) for m in MODELS} for s in SETS})
display(auc_grid.round(4))
METRIC_SHARE = 0.20       # precision / recall when the riskiest 20% of applicants are flagged as "will default"
metrics = []
for s in SETS:
    for m in MODELS:
        f = flag_top(test_pred[(m, s)], METRIC_SHARE)
        metrics.append({'model': m, 'features': SET_NAMES[s], 'AUC': auc(yte, test_pred[(m, s)]),
                        'precision': precision_score(yte, f), 'recall': recall_score(yte, f),
                        'F1': f1_score(yte, f), 'accuracy': accuracy_score(yte, f)})
metrics = pd.DataFrame(metrics)
display(metrics.round(3))
print(f'For comparison, approving everyone is {1 - yte.mean():.1%} "accurate" and catches no defaults.')
fig, ax = plt.subplots(figsize=(6, 5))
for m in MODELS:
    fpr, tpr, _ = roc_curve(yte, test_pred[(m, 'All')])
    ax.plot(fpr, tpr, label=f'{m} ({auc(yte, test_pred[(m, "All")]):.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1); ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
ax.set_title('ROC curves, test period, everything'); ax.legend()
show_fig('step9_roc')
record('auc_grid', {s: {m: auc(yte, test_pred[(m, s)]) for m in MODELS} for s in SETS}, 'Test results', 'Step 9b')
record('metrics_table', metrics.round(4).to_dict(orient='records'), 'Appendix: full metrics', 'Step 9b')
record('metric_share', METRIC_SHARE, 'Appendix: full metrics', 'Step 9b')
record('accuracy_approve_all', 1 - yte.mean(), 'Appendix: full metrics', 'Step 9b')

# %% [markdown]
# ## Step 10 · Does removing FICO or the LC grade matter?
# For each model, the test AUC with everything is compared with the AUC after removing FICO, after removing the LC grade group, and after removing both. A **paired bootstrap** (500 resamples of the 26,000+ test loans) gives a 95% interval for each drop and the share of resamples in which the drop is zero or negative (a one-sided p-value).

# %%
# Step 10 — Bootstrap the AUC drops
test_pred = load_obj('test_pred')
REMOVALS = {'Remove FICO': 'App+Grade', 'Remove LC grade': 'App+FICO', 'Remove both': 'App'}
rows = []
for m in MODELS:
    for what, s in REMOVALS.items():
        rows.append({'model': m, 'change': what, **boot_drop(test_pred[(m, 'All')], test_pred[(m, s)])})
removal = pd.DataFrame(rows)
display(removal.round(4))
record('removal', removal.round(4).to_dict(orient='records'), 'Removing FICO or the LC grade', 'Step 10')
record('n_boot', B, 'Is the evidence strong enough?', 'Step 10')

# %% [markdown]
# ## Step 11 · The best model without FICO or LC grades
# Can application data alone rank risk better than LC's own grade? We compare the model chosen in Step 8 for application data with ranking applicants by LC's sub-grade or by FICO, and measure what the engineered ratios add (loan-to-income, revolving balance-to-income, share of accounts open, monthly debt payments).

# %%
# Step 11 — No-score model vs LC grade and FICO
test_pred, SEL = load_obj('test_pred'), load_obj('selection')
TUNED = {a: load_obj(f'tuning_{a}') for a in ALGOS}
best_app, best_all = SEL['CHOSEN']['App'], SEL['CHOSEN']['All']
p_app = test_pred[(best_app, 'App')]
cmp = {'vs LC sub-grade': boot_drop(p_app, GRADE_RANK_TE), 'vs FICO': boot_drop(p_app, FICO_RANK_TE),
       'everything vs no-score': boot_drop(test_pred[(best_all, 'All')], p_app)}
display(pd.DataFrame(cmp).T.round(4))
a = SEL['BEST_SINGLE']['App']
raw_cols = [c for c in FEATURE_SETS['App'] if c not in ENGINEERED]
p_raw = make_model(a, TUNED[a]['best']['App']['params']).fit(Xtr[raw_cols], ytr).predict_proba(Xte[raw_cols])[:, 1]
eng = boot_drop(test_pred[(a, 'App')], p_raw)
print(f'{a}, application data: AUC {eng["AUC full"]:.4f} with the engineered ratios vs {eng["AUC reduced"]:.4f} without '
      f'(gain {eng["difference"]:.4f}, 95% CI {eng["CI low"]:.4f} to {eng["CI high"]:.4f})')
record('noscore_model', best_app, 'A model without FICO or grades', 'Step 11')
record('noscore_vs', cmp, 'A model without FICO or grades', 'Step 11')
record('engineered_gain', {'model': a, **eng}, 'A model without FICO or grades', 'Step 11')

# %% [markdown]
# ## Step 12 · Insights from conditional averages, and what drives the model
# Insights are **default rates of groups of borrowers** (conditional averages), shown for both periods, so each can be checked directly against the data and does not depend on how a model was tuned. Variable relevance comes from **permutation importance**: how much the test AUC falls when one variable is scrambled. Importance says *how much* a variable matters, not in which direction; the conditional averages give the direction.

# %%
# Step 12a — Conditional averages: default rate by group, training and test periods
def cut(v, bins, labels): return pd.cut(v, bins, labels=labels, right=False)
def bucket(frame):
    return {
        'FICO': pd.cut(frame['fico'], FICO_BINS, labels=FICO_LABELS),
        'LC grade': frame['grade'],
        'Inquiries, last 6 months': frame['inq_last_6mths'].clip(upper=3).map({0: '0', 1: '1', 2: '2', 3: '3+'}),
        'Revolving utilization': cut(frame['revol_util'], [-1, 30, 60, 80, 1e9], ['<30%', '30-60%', '60-80%', '80%+']),
        'Loan-to-income': cut(frame['loan_to_income'], [-1, 0.1, 0.2, 0.3, 9], ['<10%', '10-20%', '20-30%', '30%+']),
        'Debt-to-income': cut(frame['dti'], [-1, 10, 20, 1e9], ['<10%', '10-20%', '20%+']),
        'Annual income': cut(frame['annual_inc'], [-1, 40e3, 60e3, 90e3, 1e12], ['<$40k', '$40-60k', '$60-90k', '$90k+']),
        'Loan purpose': frame['purpose'].where(frame['purpose'].isin(['debt_consolidation', 'credit_card', 'small_business']), 'all other'),
        'Employer title': frame['emp_title_missing'].map({0: 'given', 1: 'missing'}),
        'Income verification': frame['verification_status'],
        'Home ownership': frame['home_ownership'].where(frame['home_ownership'].isin(['RENT', 'MORTGAGE', 'OWN']), 'OTHER'),
        'Credit history': cut(frame['credit_history_yrs'], [-1, 5, 10, 20, 1e9], ['<5 yrs', '5-10 yrs', '10-20 yrs', '20+ yrs']),
    }
ORDERS = {'FICO': FICO_LABELS, 'LC grade': list('ABCDEFG'), 'Inquiries, last 6 months': ['0', '1', '2', '3+'],
          'Revolving utilization': ['<30%', '30-60%', '60-80%', '80%+'], 'Loan-to-income': ['<10%', '10-20%', '20-30%', '30%+'],
          'Debt-to-income': ['<10%', '10-20%', '20%+'], 'Annual income': ['<$40k', '$40-60k', '$60-90k', '$90k+'],
          'Loan purpose': ['small_business', 'debt_consolidation', 'credit_card', 'all other'],
          'Employer title': ['given', 'missing'], 'Income verification': ['Not Verified', 'Source Verified', 'Verified'],
          'Home ownership': ['RENT', 'MORTGAGE', 'OWN', 'OTHER'], 'Credit history': ['<5 yrs', '5-10 yrs', '10-20 yrs', '20+ yrs']}
btr, bte = bucket(mtr), bucket(mte)
COND = {}
for name in ORDERS:
    t = rates_both(btr[name], bte[name], ORDERS[name], ytr, yte)
    COND[name] = t
    print(f'\n{name}'); display(t.round(4))
record('conditional', {k: v.round(4).to_dict(orient='index') for k, v in COND.items()}, 'Insights', 'Step 12a')

# %%
# Step 12b — What drives the model: permutation importance on the test period (grouped one-hot columns)
SEL = load_obj('selection')
ONE_HOT = {'Loan purpose': [c for c in X.columns if c.startswith('purpose_')],
           'Home ownership': [c for c in X.columns if c.startswith('home_')],
           'Income verification': [c for c in X.columns if c.startswith('verif_')]}
def perm_importance(model, cols, n_rows=10000, repeats=5):
    rs = np.random.default_rng(SEED)
    idx = rs.choice(len(Xte), min(n_rows, len(Xte)), replace=False)
    Xs, ys = Xte.iloc[idx][cols].reset_index(drop=True), yte[idx]
    base = auc(ys, model.predict_proba(Xs)[:, 1])
    in_group = {c for v in ONE_HOT.values() for c in v}
    groups = {**{k: v for k, v in ONE_HOT.items()}, **{LABELS.get(c, c): [c] for c in cols if c not in in_group}}
    out = {}
    for name, gcols in groups.items():
        drops = []
        for _ in range(repeats):
            Xp = Xs.copy(); perm = rs.permutation(len(Xs)); Xp[gcols] = Xs[gcols].values[perm]
            drops.append(base - auc(ys, model.predict_proba(Xp)[:, 1]))
        out[name] = np.mean(drops)
    return pd.Series(out).sort_values(ascending=False)
IMPORTANCE = {}
for s in ['App', 'All']:
    t0 = time.time()
    IMPORTANCE[s] = perm_importance(load_obj(f'fitted_{s}'), FEATURE_SETS[s])
    print(f'\n{SEL["BEST_SINGLE"][s]}, {SET_NAMES[s]} ({time.time() - t0:.0f}s): AUC lost when each variable is scrambled')
    display(IMPORTANCE[s].head(12).round(4))
record('importance', {s: IMPORTANCE[s].head(10).round(4).to_dict() for s in IMPORTANCE}, 'What drives the model', 'Step 12b')
record('importance_model', SEL['BEST_SINGLE'], 'What drives the model', 'Step 12b')

# %% [markdown]
# ## Step 13 · Underwriting rule: who to decline, and what it is worth
# Rule: **decline the riskiest X% of applicants by score.** Profit uses what actually happened to each loan: **net dollars = payments received − collection fees − amount funded** (before LC's 1% servicing fee, no discounting). These post-issue columns *measure* the rule; they never feed the decision.
#
# Step 13a uses only the training period, with the cross-validation predictions from Step 8 (each validation block is scored by a model trained only on older loans). It shows that **approving everyone earns the most total dollars**: LC's interest rates more than pay for the extra defaults of risky borrowers. So the rule targets **return per $100 lent**, which is what an underwriter with limited capital or a cap on defaults cares about. X is the share that gave the best return per $100 on the training period; Step 13b applies it once to the test period and compares ways of ranking applicants.

# %%
# Step 13a — Training period: total dollars and return per $100 lent, by decline share
test_pred, SEL = load_obj('test_pred'), load_obj('selection')
TUNED = {a: load_obj(f'tuning_{a}') for a in ALGOS}
net_tr = (mtr['total_pymnt'] - mtr['collection_recovery_fee'] - mtr['funded_amnt']).values
net_te = (mte['total_pymnt'] - mte['collection_recovery_fee'] - mte['funded_amnt']).values
fund_tr, fund_te = mtr['funded_amnt'].values, mte['funded_amnt'].values
SHARES = [round(x, 2) for x in np.arange(0, 0.41, 0.05)]

def oof_score(s):
    """Cross-validation predictions (Step 8) of the model chosen for feature set s."""
    c = SEL['CHOSEN'][s]
    if c != 'Ensemble': return TUNED[c]['best'][s]['oof']
    out = np.full(len(Xtr), np.nan)
    for _, va in SEL['FOLDS']:
        out[va] = np.mean([rank01(TUNED[a]['best'][s]['oof'][va]) for a in ALGOS], axis=0)
    return out

def policy(score, net, funded, yv, share):
    d = flag_top(score, share).astype(bool); a = ~d                  # d = declined, a = approved
    return {'approved': int(a.sum()), 'approval rate': a.mean(), 'default rate (approved)': yv[a].mean(),
            'net $ (approved)': net[a].sum(), 'funded $ (approved)': funded[a].sum(),
            'net per $100 lent': 100 * net[a].sum() / funded[a].sum(),
            'defaults avoided': int(yv[d].sum()), 'good loans declined': int((1 - yv[d]).sum()),
            'net $ of declined loans': net[d].sum()}

curve_tr = []
for s in ['App', 'All']:
    sc = oof_score(s)
    for sh in SHARES:
        parts = [policy(sc[va], net_tr[va], fund_tr[va], ytr[va], sh) for _, va in SEL['FOLDS']]
        net = sum(q['net $ (approved)'] for q in parts); funded = sum(q['funded $ (approved)'] for q in parts)
        curve_tr.append({'features': s, 'decline share': sh, 'net $': net, 'net per $100 lent': 100 * net / funded})
curve_tr = pd.DataFrame(curve_tr)
display(curve_tr.pivot(index='decline share', columns='features', values=['net $', 'net per $100 lent']).round(2))
ca = curve_tr[curve_tr['features'] == 'All'].set_index('decline share')
BEST_FOR_DOLLARS = float(ca['net $'].idxmax())
SHARE = float(ca['net per $100 lent'].idxmax())
print(f'Training period, everything model: total dollars peak at a decline share of {BEST_FOR_DOLLARS:.0%}; '
      f'return per $100 lent peaks at {SHARE:.0%}')
record('best_share_dollars', BEST_FOR_DOLLARS, 'Underwriting rule', 'Step 13a')
record('decline_share', SHARE, 'Underwriting rule', 'Step 13a')
record('curve_train', curve_tr.round(4).to_dict(orient='records'), 'Underwriting rule', 'Step 13a')

# %%
# Step 13b — Apply the rule once to the test period, and compare ways of ranking applicants
POLICIES = {'Approve everyone': np.zeros(len(yte)),
            'Decline by LC sub-grade': GRADE_RANK_TE,
            'Decline by FICO': FICO_RANK_TE,
            'Decline by our model, no FICO or grade': test_pred[(SEL['CHOSEN']['App'], 'App')],
            'Decline by our model, everything': test_pred[(SEL['CHOSEN']['All'], 'All')]}
results = pd.DataFrame({name: policy(sc, net_te, fund_te, yte, 0.0 if name == 'Approve everyone' else SHARE)
                        for name, sc in POLICIES.items()}).T.astype(float)
results['vs approve everyone ($)'] = results['net $ (approved)'] - results.loc['Approve everyone', 'net $ (approved)']
results['$ given up per default avoided'] = -results['vs approve everyone ($)'] / results['defaults avoided'].replace(0, np.nan)
display(results.round(3))
curve_te = pd.DataFrame([{'policy': name, 'decline share': sh, **policy(sc, net_te, fund_te, yte, sh)}
                         for name, sc in POLICIES.items() if name != 'Approve everyone' for sh in SHARES])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for name, grp in curve_te.groupby('policy', sort=False):
    ax[0].plot(grp['decline share'] * 100, grp['net per $100 lent'], marker='o', label=name)
    ax[1].plot(grp['decline share'] * 100, grp['default rate (approved)'] * 100, marker='o', label=name)
for x in ax: x.axvline(SHARE * 100, color='grey', ls='--', lw=1); x.set_xlabel('Share of applicants declined (%)')
ax[0].set_ylabel('Net profit per $100 lent ($)'); ax[1].set_ylabel('Default rate of approved loans (%)')
ax[0].set_title('Test period: return per $100 lent'); ax[1].set_title('Test period: default rate'); ax[0].legend(fontsize=8)
show_fig('step13_rule')
record('policy_results', results.round(4).to_dict(orient='index'), 'Underwriting rule', 'Step 13b')
record('curve_test', curve_te.round(4).to_dict(orient='records'), 'Underwriting rule', 'Step 13b')
record('test_funded_total', fund_te.sum(), 'Underwriting rule', 'Step 13b')

# %% [markdown]
# ## Step 14 · Every number in the deck, in one table
# Printed straight from `deck_numbers.json`, which `record()` filled as the notebook ran: nothing here is typed in by hand.

# %%
# Step 14 — All deck numbers with their slide and step
record('versions', VERSIONS, 'Appendix: where to verify', 'Step 14')
nums = json.load(open(NUMBERS_FILE))
table = pd.DataFrame([{'slide': v['slide'], 'step': v['step'], 'key': k,
                       'value': json.dumps(v['value'])[:90]} for k, v in nums.items()]).sort_values(['slide', 'step', 'key'])
display(table)
print(f'{len(nums)} entries saved in {NUMBERS_FILE}.')
try:
    from google.colab import files
    files.download(NUMBERS_FILE)                     # Colab: download the numbers file
except Exception:
    pass
