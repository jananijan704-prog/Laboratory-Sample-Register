import csv
import os
import pickle
import sqlite3
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, flash

app = Flask(__name__)
app.secret_key = "lab-sample-register-dev-key"

DB_PATH = os.path.join(os.path.dirname(__file__), "database.db")
CSV_PATH = os.path.join(os.path.dirname(__file__), "sample_data.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "delay_prediction.pkl")

DATE_FMT = "%d-%m-%Y"


# ---------- Database helpers ----------

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS samples (
            sample_id TEXT PRIMARY KEY,
            patient_name TEXT,
            test_type TEXT,
            collected_date DATE,
            status TEXT,
            processed_date DATE,
            report_issued_date DATE,
            collected_by TEXT
        )
    """)
    conn.commit()

    count = conn.execute("SELECT COUNT(*) AS c FROM samples").fetchone()["c"]
    if count == 0:
        seed_from_csv(conn)
    conn.close()


def seed_from_csv(conn):
    if not os.path.exists(CSV_PATH):
        return
    with open(CSV_PATH, newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            # Skip the intentionally fully-empty-name row on seed? No — keep it,
            # it's a real data-quality case the Listing page should handle gracefully.
            rows.append((
                r["sample_id"], r["patient_name"], r["test_type"], r["collected_date"],
                r["status"], r.get("processed_date") or None,
                r.get("report_issued_date") or None, r["collected_by"],
            ))
    conn.executemany("""
        INSERT OR IGNORE INTO samples
        (sample_id, patient_name, test_type, collected_date, status,
         processed_date, report_issued_date, collected_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    conn.commit()


def next_sample_id(conn):
    row = conn.execute("SELECT sample_id FROM samples ORDER BY sample_id DESC LIMIT 1").fetchone()
    if not row:
        return "S001"
    try:
        n = int(row["sample_id"].lstrip("S")) + 1
    except ValueError:
        n = conn.execute("SELECT COUNT(*) AS c FROM samples").fetchone()["c"] + 1
    return f"S{n:03d}"


# ---------- Derived value ----------

def pending_days(collected_date_str):
    try:
        collected = datetime.strptime(collected_date_str, DATE_FMT)
    except (ValueError, TypeError):
        return None
    return (datetime.today() - collected).days


# ---------- AI model ----------

_model_bundle = None


def load_model():
    global _model_bundle
    if _model_bundle is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            _model_bundle = pickle.load(f)
    return _model_bundle


def predict_delay_risk(test_type, collected_by, collected_date_str):
    bundle = load_model()
    if bundle is None:
        return {"label": "Model unavailable", "confidence": None}

    try:
        collected = datetime.strptime(collected_date_str, DATE_FMT)
    except (ValueError, TypeError):
        return {"label": "Prediction Uncertain", "confidence": None}

    tt_enc = bundle["test_type_encoder"]
    cb_enc = bundle["collected_by_encoder"]

    try:
        tt_val = tt_enc.transform([test_type])[0]
    except ValueError:
        tt_val = 0  # unseen category fallback
    try:
        cb_val = cb_enc.transform([collected_by])[0]
    except ValueError:
        cb_val = 0

    import pandas as pd
    features = pd.DataFrame(
        [[tt_val, cb_val, collected.weekday(), collected.month]],
        columns=bundle["feature_order"],
    )
    proba = bundle["model"].predict_proba(features)[0]
    classes = bundle["model"].classes_  # 0=No, 1=Yes
    yes_idx = list(classes).index(1) if 1 in classes else None
    confidence = float(proba[yes_idx]) if yes_idx is not None else float(max(proba))
    pred_class = int(bundle["model"].predict(features)[0])

    top_confidence = max(proba)
    if top_confidence < 0.60:
        return {"label": "Prediction Uncertain", "confidence": round(top_confidence * 100, 1)}

    label = "High Delay Risk" if pred_class == 1 else "Low Delay Risk"
    return {"label": label, "confidence": round(top_confidence * 100, 1)}


# ---------- Routes ----------

@app.route("/")
def index():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) AS c FROM samples").fetchone()["c"]
    pending = conn.execute("SELECT COUNT(*) AS c FROM samples WHERE status='Pending'").fetchone()["c"]
    processing = conn.execute("SELECT COUNT(*) AS c FROM samples WHERE status='Processing'").fetchone()["c"]
    completed = conn.execute("SELECT COUNT(*) AS c FROM samples WHERE status='Completed'").fetchone()["c"]
    conn.close()
    return render_template("index.html", total=total, pending=pending,
                            processing=processing, completed=completed)


@app.route("/add", methods=["GET", "POST"])
def add_sample():
    if request.method == "POST":
        name = request.form.get("patient_name", "").strip()
        test_type = request.form.get("test_type", "").strip()
        collected_date = request.form.get("collected_date", "").strip()
        collected_by = request.form.get("collected_by", "").strip()
        status = request.form.get("status", "").strip()

        errors = []
        if not name:
            errors.append("Patient name cannot be empty.")
        if not status:
            errors.append("Status is required.")
        if not test_type:
            errors.append("Test type is required.")
        if not collected_by:
            errors.append("Collected by (technician) is required.")

        collected_date_db = None
        if not collected_date:
            errors.append("Collected date is required.")
        else:
            try:
                # HTML date input gives YYYY-MM-DD
                parsed = datetime.strptime(collected_date, "%Y-%m-%d")
                if parsed.date() > datetime.today().date():
                    errors.append("Collected date cannot be in the future.")
                collected_date_db = parsed.strftime(DATE_FMT)
            except ValueError:
                errors.append("Collected date is invalid.")

        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("add_sample.html", form=request.form)

        conn = get_db()
        try:
            sid = next_sample_id(conn)
            conn.execute("""
                INSERT INTO samples (sample_id, patient_name, test_type, collected_date,
                                      status, processed_date, report_issued_date, collected_by)
                VALUES (?, ?, ?, ?, ?, NULL, NULL, ?)
            """, (sid, name, test_type, collected_date_db, status, collected_by))
            conn.commit()
        except sqlite3.Error:
            conn.close()
            flash("Database Error.", "error")
            return render_template("add_sample.html", form=request.form)
        conn.close()

        flash(f"Sample {sid} added successfully.", "success")
        return redirect(url_for("list_samples"))

    return render_template("add_sample.html", form={})


@app.route("/samples")
def list_samples():
    search = request.args.get("search", "").strip()
    status_filter = request.args.get("status", "").strip()

    try:
        conn = get_db()

        query = "SELECT * FROM samples WHERE 1=1"
        params = []

        # Search by patient name, sample id, test type, or status
        if search:
            query += """
                AND (
                    patient_name LIKE ?
                    OR sample_id LIKE ?
                    OR test_type LIKE ?
                    OR status LIKE ?
                )
            """

            search_value = f"%{search}%"

            params.extend([
                search_value,
                search_value,
                search_value,
                search_value
            ])

        # Filter by status
        if status_filter:
            query += " AND status = ?"
            params.append(status_filter)

        rows = conn.execute(query, params).fetchall()
        conn.close()

    except sqlite3.Error:
        return render_template(
            "list_samples.html",
            samples=[],
            error="Database Error.",
            search=search,
            status_filter=status_filter,
            total=0
        )

    samples = []

    for r in rows:
        pd_val = pending_days(r["collected_date"])

        prediction = predict_delay_risk(
            r["test_type"],
            r["collected_by"],
            r["collected_date"]
        )

        samples.append({
            "sample_id": r["sample_id"],
            "patient_name": r["patient_name"] or "(no name on record)",
            "test_type": r["test_type"],
            "status": r["status"],
            "collected_date": r["collected_date"],
            "pending_days": pd_val if pd_val is not None else "-",
            "prediction": prediction["label"],
            "confidence": prediction["confidence"],
        })


    # Sort by pending days (highest delay first)
    samples.sort(
        key=lambda s: (
            s["pending_days"] == "-",
            -(s["pending_days"] if s["pending_days"] != "-" else 0)
        )
    )


    return render_template(
        "list_samples.html",
        samples=samples,
        error=None,
        search=search,
        status_filter=status_filter,
        total=len(samples)
    )
if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)