# Laboratory Sample Register

A small full-stack app for registering lab samples, tracking their status, and
predicting which ones are at risk of being delayed — built for the Easy-level
Full Stack + AI/ML assessment.

## Problem

Labs process many samples at once (blood tests, urine tests, CBC, etc.) and
need a simple way to:
- log a new sample when it's collected
- see all samples at a glance, sorted by how long they've been pending
- search and filter that list
- get an early signal on which *new* samples are likely to be delayed,
  before any processing has actually started

## Technology used

| Layer       | Choice                     |
|-------------|-----------------------------|
| Frontend    | HTML + CSS + vanilla JavaScript |
| Backend     | Python (Flask)              |
| Database    | SQLite                      |
| AI/ML       | Python, scikit-learn (Random Forest) |
| Version control | Git + GitHub            |

## Installation

```bash
git clone <your-repo-url>
cd Laboratory-Sample-Register
pip install -r requirements.txt
```

## How to run

```bash
# 1. Generate the dataset (already included as sample_data.csv, re-run only if you want fresh data)
python generate_dataset.py

# 2. Train the AI model (already included as models/delay_prediction.pkl, re-run to retrain)
python model.py

# 3. Start the app — this also creates database.db and seeds it from sample_data.csv on first run
python app.py
```

Then open **http://localhost:5000** in your browser.

## Field description

| Field | Meaning | Example |
|---|---|---|
| `sample_id` | Unique sample ID | `S001` |
| `patient_name` | Patient's name | `Ravi Kumar` |
| `test_type` | Type of test | `CBC` |
| `collected_date` | Date the sample was collected | `20-07-2026` |
| `status` | Current status | `Pending`, `Processing`, `Completed` |
| `processed_date` | Date processing finished (if any) | `21-07-2026` |
| `report_issued_date` | Date the report was issued (if any) | `22-07-2026` |
| `collected_by` | Technician who collected the sample | `Priya` |
| `delay_risk` | Training-only label used to teach the AI model | `Yes` / `No` |

`sample_data.csv` deliberately includes messy real-world cases: a couple of
rows with a missing `processed_date`, two similarly-named patients (`Ravi
Kumar` and `Ravi Kumar.`), and one row with a blank `patient_name` — so the
Listing page has to handle imperfect data gracefully rather than assuming
everything is clean.

## Derived calculation — Pending days

```
Pending Days = Today's date − Collected date
```

This is calculated in the backend (never stored), so it's always current
relative to "today" whenever the list is loaded.

Example: collected 20 July, today is 24 July → **4 pending days**.

## AI model

**Goal:** predict `delay_risk` (Yes/No) for a sample using only information
that exists at the moment the sample is *registered* — before any processing
has happened.

**Features used:**
- `test_type`
- `collected_by`
- `day_of_week` (derived from `collected_date`)
- `month` (derived from `collected_date`)

**Deliberately excluded:** `processed_date` and `report_issued_date`. These
don't exist yet when a new sample is added, so training on them would leak
future information the model won't have at prediction time.

**Algorithm:** `RandomForestClassifier` (scikit-learn), 200 trees,
`random_state=42`, an 80/20 train/test split (`train_test_split(..., 
test_size=0.2, random_state=42)`).

**Confidence handling:** if the model's top-class confidence is below 60%,
the UI shows **"Prediction Uncertain"** instead of forcing a High/Low label —
the sample list should never claim more certainty than the model actually has.

## Integration workflow

```
Add sample → stored in SQLite → appears in Sample List
           → model predicts delay risk from test_type / collected_by / date
           → shows "High Delay Risk", "Low Delay Risk", or "Prediction Uncertain"
```

The app also handles:
- **Loading** — a "Loading..." state while a page renders
- **Empty state** — "No records found." when a search/filter returns nothing
- **Errors** — "Database Error." shown in the UI (not a stack trace) if the
  database read fails
- **Manual verification** — the pending-days column lets staff eyeball and
  double-check any sample by hand (e.g. collected 20 July, today 24 July →
  4 pending days, verifiable at a glance)

## Limitations

- The dataset is 100 synthetic records, so the model's real-world accuracy
  (~60% on the held-out test set) is modest — this is a demonstration of the
  full pipeline, not a clinically validated predictor.
- `collected_by` and `test_type` are encoded with a `LabelEncoder`; a
  technician or test type not seen during training falls back to a default
  encoding rather than failing.
- SQLite is used for simplicity; it's not intended for concurrent
  multi-user production traffic.
- No authentication — this is a single-user/demo register, not a
  patient-data-compliant system.

## Screenshots

See `/screenshots` for Home, Add Sample, Sample List, and Prediction views,
plus a short demo recording.
