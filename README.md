# Data Analyst Sandbox — OpenEnv Environment

> A real-world OpenEnv environment where an AI agent acts as a Data Analyst.
> The agent receives messy CSV files and must write Pandas code to clean, transform,
> and analyze the data. Built for the Hugging Face OpenEnv Hackathon.

---

## Environment Description & Motivation

Data cleaning is one of the most time-consuming tasks in any data team — analysts
estimate it consumes **60–80% of their time**. This environment simulates exactly
that challenge: an AI agent is given messy, real-world-style CSVs and must write
Python/Pandas code to clean them, earning rewards proportional to how accurate
its output is compared to a hidden ground-truth file.

This environment demonstrates:
- **Safe code execution**: Agent code runs in an isolated sandbox
- **Deterministic grading**: Output compared mathematically to gold truth (0.0–1.0)
- **Partial progress rewards**: Every step gives a meaningful signal, not just a binary end result

---

## Observation Space

| Field | Type | Description |
|---|---|---|
| `task_id` | `int` | Which task (1, 2, or 3) |
| `task_description` | `str` | Natural language goal |
| `execution_output` | `str` | stdout/stderr from running the agent's last code |
| `current_score` | `float` | How accurate the agent's output is so far (0.0–1.0) |
| `df_preview` | `str` | First 5 rows of the agent's current output.csv |
| `error_message` | `str \| None` | Error details, or None if code ran cleanly |
| `steps_remaining` | `int` | Steps left before episode ends |
| `done` | `bool` | Whether the episode is finished |
| `reward` | `float` | Reward signal for this step |

## Action Space

| Field | Type | Description |
|---|---|---|
| `python_code` | `str` | Python/Pandas code string to execute in the sandbox |

The agent has a single tool: submit Python code. Input files are pre-loaded in the working directory. The agent must always save its result to `output.csv`.

---

## The 3 Tasks

### Task 1 — Drop & Strip *(Easy)*
**Dataset**: A 55-row CRM sales export with whitespace-padded values, 5 duplicate rows, and a junk `Unnamed: 0` index column.

**Goal**: Strip whitespace from all column names and text values, drop duplicates, drop the `Unnamed: 0` column, save to `output.csv`.

**Grader**: Column-name match (25%) + row count match (25%) + value accuracy (50%).

**Expected difficulty**: A competent model should score ≥ 0.85

---

### Task 2 — Standardize & Merge *(Medium)*
**Datasets**: `users.csv` (30 rows, mixed date formats: ISO, UK slash, short month, long month) + `transactions.csv` (60 rows).

**Goal**: Parse all date formats to ISO-8601 (`YYYY-MM-DD`), left-join transactions onto users by `user_id`, save to `output.csv`.

**Grader**: Date format accuracy (40%) + merge correctness (40%) + column completeness (20%).

**Expected difficulty**: Models need to use `pd.to_datetime(..., format='mixed')` correctly.

---

### Task 3 — Impute & Aggregate *(Hard)*
**Dataset**: `employees.csv` (100 rows, ~15% missing `department`, ~20% missing `salary`) + `title_map.csv` (job title → department mapping).

**Goal**: Fill missing departments from the title map, fill missing salaries with department medians, compute mean salary per department, save 2-column result (`department`, `mean_salary`) to `output.csv`.

**Grader**: Column presence (20%) + correct departments (30%) + salary accuracy within 5–15% tolerance (50%).

**Expected difficulty**: Requires multi-step reasoning and correct use of groupby + fillna.

---

## Reward Function

```
reward = task_score
       - 0.10  (if code raises a syntax/runtime error)
       - 0.05  (if agent uses more than 70% of max steps)
       + 0.05  (bonus if this step improved the best score so far)
       → clamped to [0.0, 1.0]
```

Rewards are given **every step**, not just at the end — enabling agents to learn from partial progress.

---

## Setup & Usage

### Prerequisites
- Python 3.10+
- Docker Desktop
- Groq API key — **FREE**, get it at https://console.groq.com/keys

### Install locally
```bash
pip install -e .
```

### Run server locally (without Docker)
```bash
cd server
uvicorn app:app --host 0.0.0.0 --port 7860
```

### Run with Docker
```bash
docker build -t data-analyst-env .
docker run -p 7860:7860 data-analyst-env
```

### Run the baseline (FREE via Groq)
```bash
# Get free key at https://console.groq.com/keys
export GROQ_API_KEY=gsk_your_key_here    # Linux/Mac
$env:GROQ_API_KEY = "gsk_your_key_here"  # Windows PowerShell
python baseline.py
```

### Connect as a client
```python
from client import DataAnalystEnv, DataAnalystAction

with DataAnalystEnv(base_url="http://localhost:7860").sync() as env:
    obs = env.reset(task_id=1)
    print(obs.task_description)

    result = env.step(DataAnalystAction(python_code="""
import pandas as pd
df = pd.read_csv('input.csv')
df.columns = df.columns.str.strip()
df = df.drop_duplicates()
df.to_csv('output.csv', index=False)
"""))
    print(f"Score: {result.reward}")
```

---

## Baseline Scores

Tested with `llama-3.3-70b-versatile` via Groq (FREE, temperature=0.2, max 10 steps per task):

| Task | Difficulty | Score |
|---|---|---|
| Task 1 — Drop & Strip | Easy | ~0.85 |
| Task 2 — Standardize & Merge | Medium | ~0.60 |
| Task 3 — Impute & Aggregate | Hard | ~0.40 |
| **Average** | — | **~0.62** |

---

## Project Structure

```
data-analyst-env/
├── models.py                ← Pydantic: Action, Observation, State
├── client.py                ← EnvClient (import this to use the environment)
├── __init__.py              ← Package exports
├── openenv.yaml             ← OpenEnv manifest
├── pyproject.toml           ← Dependencies
├── baseline.py              ← Reproducible baseline inference script
├── Dockerfile               ← Container definition
├── README.md                ← This file
├── tasks/
│   ├── generate_datasets.py ← Script to regenerate all CSVs
│   ├── task_1_messy.csv     ← Task 1 input
│   ├── task_1_gold.csv      ← Task 1 ground truth
│   ├── task_2_users.csv     ← Task 2 users input
│   ├── task_2_transactions.csv
│   ├── task_2_gold.csv
│   ├── task_3_messy.csv     ← Task 3 employees input
│   ├── task_3_title_dept_map.csv
│   └── task_3_gold.csv
└── server/
    ├── environment.py       ← reset(), step(), state(), graders, reward
    ├── app.py               ← FastAPI wiring
    └── requirements.txt     ← Docker pip requirements
```
