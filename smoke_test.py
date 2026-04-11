"""smoke_test.py — Quick local test of all 3 tasks without Docker/OpenAI."""
import sys
sys.path.insert(0, "server")

from environment import DataAnalystEnvironment  # type: ignore
from models import DataAnalystAction  # type: ignore

env = DataAnalystEnvironment()

# ── Task 1: perfect solution ──────────────────────────────────────────────────
print("\n" + "="*55)
print("TASK 1 — Drop & Strip")
print("="*55)
obs = env.reset(task_id=1)
print(f"Reset OK. Task: {obs.task_id}, Steps: {obs.steps_remaining}")

code1 = """
import pandas as pd
df = pd.read_csv('input.csv')
df.columns = df.columns.str.strip()
for col in df.select_dtypes('object').columns:
    df[col] = df[col].str.strip()
df = df.drop_duplicates()
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])
df.to_csv('output.csv', index=False)
print('rows saved:', len(df))
"""
obs = env.step(DataAnalystAction(python_code=code1))
print(f"Score : {obs.current_score}")
print(f"Reward: {obs.reward}")
print(f"Done  : {obs.done}")
print(f"Output: {obs.execution_output}")
assert obs.current_score >= 0.7, f"Task 1 score too low: {obs.current_score}"
print("TASK 1 PASSED [PASSED]")


# ── Task 2: perfect solution ──────────────────────────────────────────────────
print("\n" + "="*55)
print("TASK 2 — Standardize & Merge")
print("="*55)
obs = env.reset(task_id=2)
print(f"Reset OK. Task: {obs.task_id}")

code2 = """
import pandas as pd
users = pd.read_csv('users.csv')
txns  = pd.read_csv('transactions.csv')
users['join_date'] = pd.to_datetime(
    users['join_date'], dayfirst=True, format='mixed'
).dt.strftime('%Y-%m-%d')
merged = users.merge(txns, on='user_id', how='left')
merged.to_csv('output.csv', index=False)
print('merged rows:', len(merged))
"""
obs = env.step(DataAnalystAction(python_code=code2))
print(f"Score : {obs.current_score}")
print(f"Reward: {obs.reward}")
print(f"Done  : {obs.done}")
print(f"Output: {obs.execution_output}")
assert obs.current_score >= 0.7, f"Task 2 score too low: {obs.current_score}"
print("TASK 2 PASSED [PASSED]")


# ── Task 3: perfect solution ──────────────────────────────────────────────────
print("\n" + "="*55)
print("TASK 3 — Impute & Aggregate")
print("="*55)
obs = env.reset(task_id=3)
print(f"Reset OK. Task: {obs.task_id}")

code3 = """
import pandas as pd
emp  = pd.read_csv('employees.csv')
tmap = pd.read_csv('title_map.csv').set_index('job_title')['department'].to_dict()

emp['department'] = emp.apply(
    lambda r: tmap.get(r['job_title'], r['department'])
    if pd.isna(r['department']) else r['department'],
    axis=1
)
medians = emp.groupby('department')['salary'].median()
emp['salary'] = emp.apply(
    lambda r: medians[r['department']] if pd.isna(r['salary']) else r['salary'],
    axis=1
)
result = emp.groupby('department')['salary'].mean().reset_index()
result.columns = ['department', 'mean_salary']
result['mean_salary'] = result['mean_salary'].round(2)
result.to_csv('output.csv', index=False)
print(result.to_string(index=False))
"""
obs = env.step(DataAnalystAction(python_code=code3))
print(f"Score : {obs.current_score}")
print(f"Reward: {obs.reward}")
print(f"Done  : {obs.done}")
print(f"Preview:\n{obs.df_preview}")
assert obs.current_score >= 0.7, f"Task 3 score too low: {obs.current_score}"
print("TASK 3 PASSED [PASSED]")


print("\n" + "="*55)
print("ALL SMOKE TESTS PASSED [PASSED]")
print("="*55)
