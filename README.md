---
title: Data Analyst Sandbox
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

<div align="center">
  <br />
  <h1>📊 Data Analyst Sandbox</h1>
  <h3>An immersive, task-based OpenEnv Environment for AI Agents</h3>
  <br />
  <p>
    <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python" alt="Python" />
    <img src="https://img.shields.io/badge/Hugging%20Face-OpenEnv-yellow?style=for-the-badge&logo=huggingface" alt="Hugging Face OpenEnv" />
    <img src="https://img.shields.io/badge/FastAPI-Server-009688?style=for-the-badge&logo=fastapi" alt="FastAPI" />
    <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker" alt="Docker" />
  </p>
</div>

<br />

> **Data Analyst Sandbox** is a real-world *OpenEnv* environment built specifically for the **Hugging Face OpenEnv Hackathon**. It challenges AI Agents to simulate the role of a Data Analyst by reading messy, broken CSV files and writing executable Python/Pandas code to clean and analyze the data.

---

## 🌟 Why this matters

Data cleaning consumes roughly **60% to 80%** of a data professional's time. This project does not simulate a toy game—it provides a mathematically robust, strictly-graded server where an AI must prove it can handle unstructured corporate data.

**Key Architectural Features:**
- 🛡️ **Secure Python Sandbox:** Agent code is dynamically mapped and executed in isolated temporary directories with disabled unsafe builtins (`os.system`, `subprocess`, etc.).
- ⚖️ **Mathematical Deterministic Grading:** Agents are not given binary (0 or 1) scores. Output is mathematically verified column-by-column against a dynamically generated secret `gold.csv`.
- 📈 **Continuous Partial Progress:** Agents receive a decimal score at *every step*, including minor efficiency bonuses and syntax error penalties, flawlessly aligning, with the OpenEnv criteria for "meaningful partial progress."
- 🦙 **Free Open Source Inference:** The baseline inference runs natively via Groq, leveraging **Meta's Llama 3.3 70B** without requiring users to pay for OpenAI API keys.

---

## 🎯 The 3 Data Missions

The environment auto-loads the required files into the active Sandbox. The Agent is required to dump its findings universally back into `output.csv`.

### 🟢 Task 1: Drop & Strip *(Easy)*
**The Challenge:** Read a 55-row CRM sales export laden with whitespace-padded boundaries, duplicate rows, and pandas index-bleed (`Unnamed: 0`).
**The Goal:** Strip whitespace arrays, drop identical row clones, delete the junk column, and save.
**Grader Math:** Column name map (25%) + row length exactness (25%) + absolute string-value parity (50%).

### 🟡 Task 2: Standardize & Merge *(Medium)*
**The Challenge:** Link two CSVs (`users.csv` and `transactions.csv`) despite the users table having a highly fractured, mixed-format `join_date` column.
**The Goal:** Unify date formatting to exact ISO-8601 (`YYYY-MM-DD`). Merge datasets securely via `user_id` without losing analytical data.
**Grader Math:** Strictly verified date normalization (40%) + valid row-join tracking (40%) + schema matching (20%).

### 🔴 Task 3: Impute & Aggregate *(Hard)*
**The Challenge:** Audit `employees.csv` (100 rows). Roughly 15% lack a `department` string, and 20% lack a `salary` entry. 
**The Goal:** 
1. Rebuild the `department` column dynamically via the `title_map.csv` dictionary.
2. Inject statistical missing salaries derived from the specific calculated *median* of their respective department.
3. Compute the `mean_salary` for every department and aggregate it into a clean 2-column report.

---

## 🧠 Action & Observation Space Map

### **Action Space**
| Field | Type | Description |
|---|---|---|
| `python_code` | `str` | Raw Python/Pandas code string to securely execute inside the target sandbox container. |

### **Observation Space**
| Field | Type | Description |
|---|---|---|
| `task_id` | `int` | Which active task instance (1, 2, or 3) |
| `task_description` | `str` | Natural language goal instructions |
| `execution_output` | `str` | Complete stdout/stderr return logs from the agent's query |
| `current_score` | `float` | Fractional accuracy output grading (0.00 – 1.00) |
| `df_preview` | `str` | Human-readable snippet (`.head(5)`) to orient the AI |
| `error_message` | `str \| None` | Stack-trace snippet mapping (None if structurally clean) |

---

## 🚀 Installation & Usage

**1. Clone & Environment Setup**
```bash
git clone https://github.com/vary27/data-analyst-env.git
cd data-analyst-env
python -m venv .venv
.\.venv\Scripts\Activate  # Or `source .venv/bin/activate` on Mac/Linux
pip install -e .
```

**2. Start the Server (The "Teacher")**
```bash
cd server
uvicorn app:app --host 0.0.0.0 --port 7860
```
> Alternatively, via Docker:
> `docker build -t data-analyst-env .`  →  `docker run -p 7860:7860 data-analyst-env`

**3. Run the AI Agent (The "Student")**
Create a `.env` in the root containing your `GROQ_API_KEY`. Open a new, secondary terminal tab:
```bash
.\.venv\Scripts\Activate
python baseline.py
```

---

## 🏆 Official Baseline Results

Evaluated directly using **`llama-3.3-70b-versatile`** via Groq (Temperature: 0.1, 10 Steps). 

| Task | Difficulty | AI Performance |
|---|---|---|
| **Task 1 — Drop & Strip** | Easy | **0.7500** |
| **Task 2 — Standardize & Merge** | Medium | **0.9800** |
| **Task 3 — Impute & Aggregate** | Hard | **1.0000** |
| **Combined Average Score** | — | **0.9100** |

*Note: The AI achieved perfect math on the Hard task, relying exclusively on its ability to debug the `execution_output` stack traces when its initial code attempts failed in the sandbox.*