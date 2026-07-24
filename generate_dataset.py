"""Generates sample_data.csv: 100 lab sample records with intentional
awkward/dirty data (missing processed_date, near-duplicate patient name,
one empty row) as required by the assessment spec."""
import random
from datetime import datetime, timedelta
import csv

random.seed(42)

TECHNICIANS = ["Priya", "Ravi", "Anita", "Suresh", "Kavya", "Manoj", "Deepa", "Arjun", "Sneha", "Vikram"]
TEST_TYPES = ["CBC", "Blood Sugar", "Urine", "Blood Test", "Lipid Profile", "Thyroid"]
STATUSES = ["Pending", "Processing", "Completed"]
FIRST_NAMES = ["Ravi", "Arun", "Kiran", "Suman", "Anil", "Deepa", "Meena", "Rahul", "Pooja", "Vikas",
               "Neha", "Amit", "Divya", "Sanjay", "Priyanka", "Rohit", "Sunita", "Ajay", "Geeta", "Manish"]
LAST_NAMES = ["Kumar", "Sharma", "Verma", "Singh", "Gupta", "Nair", "Reddy", "Iyer", "Patel", "Das"]

TODAY = datetime(2026, 7, 24)


def rand_date(days_back_min, days_back_max):
    d = TODAY - timedelta(days=random.randint(days_back_min, days_back_max))
    return d


def fmt(d):
    return d.strftime("%d-%m-%Y")


rows = []
for i in range(1, 101):
    sample_id = f"S{i:03d}"
    name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
    test_type = random.choice(TEST_TYPES)
    collected_by = random.choice(TECHNICIANS)
    status = random.choices(STATUSES, weights=[0.3, 0.3, 0.4])[0]

    collected = rand_date(1, 30)

    processed = ""
    report_issued = ""
    if status in ("Processing", "Completed"):
        proc_d = collected + timedelta(days=random.randint(1, 5))
        if proc_d <= TODAY:
            processed = fmt(proc_d)
    if status == "Completed" and processed:
        rep_d = collected + timedelta(days=random.randint(2, 7))
        if rep_d <= TODAY:
            report_issued = fmt(rep_d)

    # delay risk target: driven loosely by turnaround + weekday/month + technician,
    # with noise, so the model has real signal but isn't trivially deterministic.
    pending_days = (TODAY - collected).days
    risk_score = 0
    if pending_days > 5:
        risk_score += 1
    if collected.weekday() >= 5:  # weekend collection
        risk_score += 1
    if test_type in ("Lipid Profile", "Thyroid"):
        risk_score += 1
    if collected_by in ("Manoj", "Vikram", "Sneha"):
        risk_score += 1
    if status == "Pending" and pending_days > 3:
        risk_score += 1
    risk_score += random.choice([0, 0, 0, 1])  # noise

    delay_risk = "Yes" if risk_score >= 3 else "No"

    rows.append({
        "sample_id": sample_id,
        "patient_name": name,
        "test_type": test_type,
        "collected_date": fmt(collected),
        "status": status,
        "processed_date": processed,
        "report_issued_date": report_issued,
        "collected_by": collected_by,
        "delay_risk": delay_risk,
    })

# --- Awkward cases required by the spec ---

# 1. Missing processed_date on a handful of rows that are Processing/Completed
missing_targets = [r for r in rows if r["status"] in ("Processing", "Completed") and r["processed_date"]]
for r in random.sample(missing_targets, 8):
    r["processed_date"] = ""

# 2. Two near-duplicate names: "Ravi Kumar" and "Ravi Kumar."
rows[0]["patient_name"] = "Ravi Kumar"
rows[1]["patient_name"] = "Ravi Kumar."

# 3. One fully empty patient_name row
rows[50]["patient_name"] = ""

with open("sample_data.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "sample_id", "patient_name", "test_type", "collected_date", "status",
        "processed_date", "report_issued_date", "collected_by", "delay_risk",
    ])
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} records to sample_data.csv")
print("Delay risk distribution:", {v: sum(1 for r in rows if r["delay_risk"] == v) for v in ("Yes", "No")})
