"""
Script to generate all messy input CSVs and gold truth CSVs for all 3 tasks.
Run this once: python generate_datasets.py
"""
import pandas as pd
import numpy as np
import os
import random
import datetime

np.random.seed(42)
random.seed(42)
OUT = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────────────────────
# TASK 1 (Easy): Drop duplicates & strip whitespace
# ─────────────────────────────────────────────────────────────
names    = ["  Alice ", "Bob", " Charlie ", "  Dave", "Eve  ",
            " Frank", "Grace ", " Heidi", "Ivan  ", "  Judy"]
depts    = ["Engineering","Marketing","Sales","HR","Engineering",
            "Marketing","Sales","HR","Engineering","Marketing"]
ages     = [28, 34, 45, 52, 23, 38, 29, 44, 31, 27]
salaries = [50000,60000,55000,72000,48000,63000,51000,68000,54000,49000]

rows = []
for i in range(50):
    idx = i % 10
    rows.append({
        "Unnamed: 0" : i,
        "name      " : names[idx],
        "  age"      : ages[idx],
        "salary"     : salaries[idx],
        "department ": depts[idx],
    })

# Inject 5 exact duplicates
dup_rows = [rows[4], rows[14], rows[24], rows[34], rows[44]]
for j, pos in enumerate([5, 16, 27, 38, 49]):
    rows.insert(pos, dup_rows[j].copy())

messy1 = pd.DataFrame(rows[:55])
messy1.to_csv(os.path.join(OUT, "task_1_messy.csv"), index=False)

# Gold: strip col names, strip string values, drop dupes, drop Unnamed
gold1 = messy1.copy()
gold1.columns = [c.strip() for c in gold1.columns]
for col in gold1.select_dtypes("object").columns:
    gold1[col] = gold1[col].str.strip()
gold1 = gold1.drop_duplicates()
gold1 = gold1.drop(columns=["Unnamed: 0"])
gold1 = gold1.reset_index(drop=True)
gold1.to_csv(os.path.join(OUT, "task_1_gold.csv"), index=False)
print(f"Task 1 — messy: {len(messy1)} rows | gold: {len(gold1)} rows ✅")


# ─────────────────────────────────────────────────────────────
# TASK 2 (Medium): Standardize date formats & merge two CSVs
# ─────────────────────────────────────────────────────────────

def format_date(d, fmt_id):
    """Return date string in one of 4 mixed formats."""
    if fmt_id == 0:
        return d.strftime("%Y-%m-%d")        # ISO:       2023-01-05
    elif fmt_id == 1:
        return d.strftime("%d/%m/%Y")        # UK slash:  05/01/2023
    elif fmt_id == 2:
        return d.strftime("%b %d %Y")        # Short mon: Jan 05 2023
    else:
        return d.strftime("%B %d, %Y")       # Long mon:  January 05, 2023

users = []
base_date = datetime.date(2021, 1, 1)
for uid in range(1, 31):
    offset = random.randint(0, 900)
    d = base_date + datetime.timedelta(days=offset)
    fmt_id = random.randint(0, 3)
    users.append({
        "user_id"  : uid,
        "username" : f"user_{uid}",
        "join_date": format_date(d, fmt_id),
        # store the ISO version separately so grader knows the truth
        "_iso_date": d.strftime("%Y-%m-%d"),
    })

users_df = pd.DataFrame(users)
# Save messy file WITHOUT the _iso_date column (agent doesn't see it)
users_df.drop(columns=["_iso_date"]).to_csv(os.path.join(OUT, "task_2_users.csv"), index=False)

txns = []
for tid in range(1, 61):
    uid = random.randint(1, 30)
    txns.append({"txn_id": tid, "user_id": uid, "amount": round(random.uniform(10, 500), 2)})
txns_df = pd.DataFrame(txns)
txns_df.to_csv(os.path.join(OUT, "task_2_transactions.csv"), index=False)

# Gold: use the _iso_date we stored, then left merge
gold2 = users_df.copy()
gold2["join_date"] = gold2["_iso_date"]
gold2 = gold2.drop(columns=["_iso_date"])
gold2 = gold2.merge(txns_df, on="user_id", how="left")
gold2.to_csv(os.path.join(OUT, "task_2_gold.csv"), index=False)
print(f"Task 2 — users: {len(users_df)} | txns: {len(txns_df)} | gold merged: {len(gold2)} rows ✅")


# ─────────────────────────────────────────────────────────────
# TASK 3 (Hard): Impute missing values & aggregate
# ─────────────────────────────────────────────────────────────
TITLE_DEPT = {
    "Software Engineer": "Engineering",
    "Data Analyst"     : "Engineering",
    "Marketing Manager": "Marketing",
    "Sales Rep"        : "Sales",
    "HR Specialist"    : "HR",
}
DEPT_BASE_SALARY = {
    "Engineering": 80000,
    "Marketing"  : 60000,
    "Sales"      : 55000,
    "HR"         : 50000,
}

employees = []
for eid in range(1, 101):
    title = random.choice(list(TITLE_DEPT.keys()))
    dept  = TITLE_DEPT[title]
    sal   = DEPT_BASE_SALARY[dept] + random.randint(-8000, 8000)
    employees.append({"emp_id": eid, "job_title": title, "department": dept, "salary": float(sal)})

emp_df = pd.DataFrame(employees)

# Inject ~15% missing department, ~20% missing salary
rng = np.random.default_rng(42)
dept_missing_idx = rng.choice(emp_df.index, size=15, replace=False)
sal_missing_idx  = rng.choice(emp_df.index, size=20, replace=False)
emp_messy = emp_df.copy()
emp_messy.loc[dept_missing_idx, "department"] = np.nan
emp_messy.loc[sal_missing_idx,  "salary"]     = np.nan
emp_messy.to_csv(os.path.join(OUT, "task_3_messy.csv"), index=False)

# Gold: impute dept from title mapping, impute salary from dept median, then group mean
gold3_df = emp_messy.copy()
gold3_df["department"] = gold3_df.apply(
    lambda r: TITLE_DEPT[r["job_title"]] if pd.isna(r["department"]) else r["department"],
    axis=1
)
dept_medians = gold3_df.groupby("department")["salary"].median()
gold3_df["salary"] = gold3_df.apply(
    lambda r: dept_medians[r["department"]] if pd.isna(r["salary"]) else r["salary"],
    axis=1
)
gold3 = gold3_df.groupby("department")["salary"].mean().reset_index()
gold3.columns = ["department", "mean_salary"]
gold3["mean_salary"] = gold3["mean_salary"].round(2)
gold3.to_csv(os.path.join(OUT, "task_3_gold.csv"), index=False)
# Also save the title→dept mapping as a CSV hint for the agent
pd.DataFrame(list(TITLE_DEPT.items()), columns=["job_title","department"]) \
    .to_csv(os.path.join(OUT, "task_3_title_dept_map.csv"), index=False)

print(f"Task 3 — employees: {len(emp_messy)} rows | gold groups: {len(gold3)} rows ✅")
print("\n✅ All 6 dataset files generated successfully!")
