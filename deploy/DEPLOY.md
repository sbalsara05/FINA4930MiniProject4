# Extra credit: underwriting API and web front end

**Constituency:** an underwriter deciding on a *new* loan application. The question they ask is
*"Should I approve this applicant, and why?"*. So the service returns a decision (approve, review or decline),
the probability of default, a risk tier, the expected dollar loss, and the factors that drive the score for this applicant.

| File | What it is |
|---|---|
| `train_export.py` | Retrains the models from `LoanStats.zip` and writes `model/` (about 30 seconds) |
| `lc_features.py` | Feature engineering shared by training and the API, so an applicant typed into the form is transformed exactly like the training loans |
| `app.py` | Flask API (Extra credit #1) that also serves the front end |
| `static/index.html` | Underwriter web form (Extra credit #2) |
| `model/` | Two XGBoost models in XGBoost's own JSON format (no pickle, so no version clash on the server), the model card, and 12 demo applicants |
| `pythonanywhere_wsgi.py` | The WSGI file PythonAnywhere needs |

## The models served

* **Application data + FICO** (the primary model). It uses no LC grade, interest rate or installment, because LC sets those *after* underwriting.
* **Application data only** (no FICO, no LC grade). This is the answer to "can you build a better model without credit grades or FICO?". The API returns it as a second opinion, and uses it on its own when no FICO is given.

Both are XGBoost models tuned with the notebook's grid and time-ordered cross-validation. They are trained on loans issued Jun 2007 – Sep 2012 (61,281 loans)
and tested once on loans issued Oct 2012 – Feb 2013 (26,289 loans the models never saw):

| Ranking applicants by… | Test AUC |
|---|---|
| FICO alone | 0.588 |
| LC sub-grade alone | 0.627 |
| **Our model, application data only** | **0.636** |
| **Our model, application data + FICO** | **0.646** |

The predicted default rates are well calibrated: in each tenth of the test period, predicted and actual default rates differ by at most about 5 points, and in most by 1–2 (see `/api/model`).

**Decision rule.** The rule is the notebook's Step 13 logic. On the training period, the decline share that maximised net return per $100 lent was 30% for the FICO model.
Applicants above that line are **declined**. The next 10% of applicants are sent to **review**, and everyone else is **approved**. On the test period this rule
earned $11.09 per $100 lent against $10.90 for approving everyone, and cut the default rate of approved loans from 12.8% to 9.7%.
Expected loss = PD × loan amount × 41%, where 41% is the share of the funded amount lost on defaulted training loans.

## Run it on your own computer

```bash
cd deploy
python -m venv .venv && source .venv/bin/activate
pip install flask numpy pandas xgboost scikit-learn
python train_export.py --data ../LoanStats.zip     # only needed to retrain; model/ is already included
python app.py
```

Open http://127.0.0.1:5000 for the form, or call the API directly (see below).

## Deploy on PythonAnywhere (free account)

1. Sign up at pythonanywhere.com and choose a **Beginner (free)** account. Your site will be `https://YOUR_USERNAME.pythonanywhere.com`.
2. **Get the code onto the server.** Open a **Bash console** (Consoles tab) and run:
   ```bash
   git clone https://github.com/sbalsara05/FINA4930MiniProject4.git
   ```
   This needs the `deploy/` folder pushed to GitHub, and the repository must be public, or use a personal access token.
   If you would rather not use Git, zip the `deploy` folder on your computer and upload it in the **Files** tab. Then, in a Bash console, run
   `mkdir -p FINA4930MiniProject4 && cd FINA4930MiniProject4 && unzip ~/deploy.zip`.
3. **Install the libraries.** Flask, numpy and pandas are already on the server; for XGBoost, install the CPU-only build, which is much smaller than the full one (the free account has a 512 MB disk quota):
   ```bash
   pip3.13 install --user xgboost-cpu
   ```
   Use the `pip3.X` that matches the Python version you pick in step 4. To check that it worked, run
   `cd ~/FINA4930MiniProject4/deploy && python3.13 -c "import app; print('ok')"`.
4. **Create the web app.** On the **Web** tab, click **Add a new web app**, then **Manual configuration** (not "Flask"), then choose the same Python version (3.13 here).
5. **Point it at the app.** Still on the Web tab, click the **WSGI configuration file** link. Replace everything in it with the contents of
   `pythonanywhere_wsgi.py`, change `YOUR_USERNAME`, and save.
6. Click **Reload** on the Web tab, then open `https://YOUR_USERNAME.pythonanywhere.com/api/health`. It should show `{"status":"ok",...}`.
   If you get an error page, the **Error log** link on the Web tab shows why. Usually it is a wrong path in the WSGI file, or XGBoost installed for a different Python version.

Free web apps must be re-enabled from the Web tab every three months. If you retrain, upload the new `model/` folder and click Reload.

## Extra credit #1: call the API from a browser URL

Replace `HOST` with `YOUR_USERNAME.pythonanywhere.com`, or with `127.0.0.1:5000` when running locally.

| URL | Returns |
|---|---|
| `https://HOST/api/health` | Liveness check |
| `https://HOST/api/model` | Model card: test AUCs, cutoffs, what the rule did on the test period, calibration |
| `https://HOST/api/schema` | Every input field with its range and default |
| `https://HOST/api/examples` | 12 real test-period applicants, each with a ready-to-click scoring URL and what actually happened |
| `https://HOST/api/score?...` | Scores one applicant (GET with URL parameters, or POST JSON) |

**Short call.** Fields you leave out get typical values, and the response lists them in `notes`:

```
https://HOST/api/score?loan_amnt=15000&term=36&purpose=credit_card&annual_inc=85000&fico=742&dti=12&revol_util=35&inq_last_6mths=0
```

**New test data.** These are three real loans from the held-out test period. The model never saw them, and we know how each one turned out:

* Loan 1583850, LC grade A4, *Fully Paid*. The model **approves** it (PD 5.2%).
  ```
  https://HOST/api/score?loan_amnt=13500&term=36&purpose=debt_consolidation&annual_inc=56500&verification_status=Not+Verified&emp_length=1&emp_title_given=yes&home_ownership=RENT&fico=742&dti=9.48&revol_util=18.3&revol_bal=11517&inq_last_6mths=0&open_acc=9&total_acc=18&credit_history_yrs=10.2&delinq_2yrs=0&mths_since_last_delinq=&pub_rec=0&mths_since_last_record=&pub_rec_bankruptcies=0
  ```
* Loan 3147339, LC grade B5, *Charged Off*. The model sends it to **review** (PD 15.6%).
  ```
  https://HOST/api/score?loan_amnt=13000&term=36&purpose=debt_consolidation&annual_inc=43000&verification_status=Not+Verified&emp_length=4&emp_title_given=yes&home_ownership=RENT&fico=697&dti=22.24&revol_util=88&revol_bal=18748&inq_last_6mths=0&open_acc=9&total_acc=29&credit_history_yrs=12.3&delinq_2yrs=0&mths_since_last_delinq=&pub_rec=0&mths_since_last_record=&pub_rec_bankruptcies=0
  ```
* Loan 3369949, LC grade C5, *Charged Off*. The model **declines** it (PD 25.9%).
  ```
  https://HOST/api/score?loan_amnt=5600&term=36&purpose=debt_consolidation&annual_inc=37600&verification_status=Verified&emp_length=&emp_title_given=no&home_ownership=OWN&fico=692&dti=22.5&revol_util=91.6&revol_bal=4673&inq_last_6mths=1&open_acc=6&total_acc=19&credit_history_yrs=37.5&delinq_2yrs=3&mths_since_last_delinq=9&pub_rec=0&mths_since_last_record=&pub_rec_bankruptcies=0
  ```

**Without FICO.** Drop `fico=`, and the application-data-only model scores the applicant:

```
https://HOST/api/score?loan_amnt=25000&term=60&purpose=small_business&annual_inc=38000&dti=28&revol_util=95&inq_last_6mths=4&emp_title_given=no
```

A blank value means *none on record* for `mths_since_last_delinq` and `mths_since_last_record`, *not stated* for `emp_length`, and *no score* for `fico`.
A value out of range, such as `fico=900`, returns HTTP 400 with a plain-English message.

Example response (shortened):

```json
{
  "decision": "REVIEW",
  "probability_of_default": 0.156,
  "summary": "REVIEW: 15.6% predicted chance of default (risk tier 4, elevated); expected loss $836 on a $13,000 loan.",
  "primary": {
    "model": "Application data + FICO (no LC grade)",
    "decision_reason": "Risk is just below the decline line (the next 10% of applicants)...",
    "risk_tier": 4, "riskier_than_pct_of_applicants": 64.0, "expected_loss_usd": 836.0,
    "top_risk_drivers": [{"factor": "Loan-to-income", "applicant_value": "30%", "impact_pct_points": 1.7}, "..."],
    "top_protective_factors": [{"factor": "Credit inquiries, 6 months", "applicant_value": "0", "impact_pct_points": -1.9}, "..."],
    "cutoffs": {"review_if_pd_at_least": 0.149, "decline_if_pd_at_least": 0.169}
  },
  "second_opinion_without_fico": {"probability_of_default": 0.165, "decision": "DECLINE", "...": "..."}
}
```

The factor effects are XGBoost's exact per-applicant SHAP values, converted to percentage points of default probability.

## Extra credit #2: the front end

Open `https://HOST/`. The page sends the form through `/api/score` and shows:

* the **decision banner**, with the reason in business terms;
* the **probability of default** next to the average applicant, the **risk tier** with that tier's real test-period default rate, the applicant's **percentile** among recent applicants, and the **expected dollar loss**;
* a scale with the review and decline lines;
* **what raises and what lowers the risk**, using the applicant's own values;
* the **second opinion** of the no-FICO model, and whether the two models agree;
* the exact **API URL** it called, which you can click to see the raw JSON.

The **"Load a real held-out applicant"** menu fills the form with a test-period loan and then shows what actually happened to it, which is a good way to demo.

The page can also call an API hosted somewhere else. Open `index.html?api=https://YOUR_USERNAME.pythonanywhere.com`; the API allows cross-origin calls.
