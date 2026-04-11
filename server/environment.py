# server/environment.py — Core logic: reset(), step(), state(), and graders
import io
import os
import sys
import uuid
import traceback
import contextlib
import pandas as pd
import numpy as np
from typing import Optional

from openenv.core.env_server import Environment

# ── path setup so we can import models from the project root ──────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models import DataAnalystAction, DataAnalystObservation, DataAnalystState  # type: ignore

# ── absolute path to the tasks/ directory ─────────────────────────────────────
TASKS_DIR = os.path.join(os.path.dirname(__file__), "..", "tasks")


# ─────────────────────────────────────────────────────────────────────────────
# Task Configuration
# ─────────────────────────────────────────────────────────────────────────────
TASK_CONFIG = {
    1: {
        "description": (
            "TASK 1 (Easy) — Drop & Strip\n"
            "You have a messy CRM sales export: 'input.csv'.\n"
            "Problems: extra whitespace in values & column names, duplicate rows, a junk 'Unnamed: 0' column.\n"
            "YOUR JOB: Strip whitespace from all column names and string values, "
            "drop all duplicate rows, drop the column named 'Unnamed: 0', "
            "and save the cleaned result to 'output.csv'.\n"
            "Files available: input.csv"
        ),
        "input_files": {"input.csv": "task_1_messy.csv"},
        "gold_file"  : "task_1_gold.csv",
        "grader"     : "grade_task_1",
    },
    2: {
        "description": (
            "TASK 2 (Medium) — Standardize & Merge\n"
            "You have two CSVs: 'users.csv' (with messy mixed date formats in 'join_date') "
            "and 'transactions.csv'.\n"
            "YOUR JOB:\n"
            "  1. Parse ALL date formats in users.csv['join_date'] into ISO-8601 (YYYY-MM-DD).\n"
            "     Hint: pd.to_datetime(df['join_date'], dayfirst=True, format='mixed') works well.\n"
            "  2. Left-join transactions.csv onto users.csv on 'user_id'.\n"
            "  3. Save the merged result to 'output.csv'.\n"
            "Files available: users.csv, transactions.csv"
        ),
        "input_files": {
            "users.csv"       : "task_2_users.csv",
            "transactions.csv": "task_2_transactions.csv",
        },
        "gold_file": "task_2_gold.csv",
        "grader"   : "grade_task_2",
    },
    3: {
        "description": (
            "TASK 3 (Hard) — Impute & Aggregate\n"
            "You have 'employees.csv' with ~15% missing 'department' and ~20% missing 'salary'.\n"
            "A helper mapping is in 'title_map.csv' (job_title → department).\n"
            "YOUR JOB:\n"
            "  1. Fill missing 'department' using the title_map.csv mapping.\n"
            "  2. Fill missing 'salary' with the MEDIAN salary of that employee's department.\n"
            "  3. Compute the MEAN salary per department.\n"
            "  4. Save a 2-column result to 'output.csv' with columns: department, mean_salary.\n"
            "     Round mean_salary to 2 decimal places.\n"
            "Files available: employees.csv, title_map.csv"
        ),
        "input_files": {
            "employees.csv": "task_3_messy.csv",
            "title_map.csv": "task_3_title_dept_map.csv",
        },
        "gold_file": "task_3_gold.csv",
        "grader"   : "grade_task_3",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Safe Code Execution (Sandboxed with restricted builtins)
# ─────────────────────────────────────────────────────────────────────────────
SAFE_BUILTINS = {
    "__builtins__": {
        "print": print, "range": range, "len": len, "list": list,
        "dict": dict, "set": set, "tuple": tuple, "str": str, "int": int,
        "float": float, "bool": bool, "enumerate": enumerate, "zip": zip,
        "map": map, "filter": filter, "sorted": sorted, "sum": sum,
        "min": min, "max": max, "abs": abs, "round": round,
        "isinstance": isinstance, "type": type, "repr": repr,
        "True": True, "False": False, "None": None,
        "__import__": __import__,   # needed for import pandas as pd etc.
    }
}

BLOCKED_KEYWORDS = ["os.system", "subprocess", "shutil.rmtree", "__import__('os')"]


def safe_exec(code: str, workdir: str) -> tuple[str, Optional[str]]:
    """
    Execute agent's Python code safely.
    Returns (stdout_output, error_message_or_None).
    Blocks dangerous operations via keyword blacklist + restricted globals.
    """
    # Block the most dangerous patterns upfront
    for kw in BLOCKED_KEYWORDS:
        if kw in code:
            return "", f"SecurityError: Use of '{kw}' is not allowed."

    stdout_capture = io.StringIO()
    error = None
    old_dir = os.getcwd()
    try:
        os.chdir(workdir)
        with contextlib.redirect_stdout(stdout_capture):
            exec(compile(code, "<agent_code>", "exec"), SAFE_BUILTINS.copy())  # noqa: S102
    except Exception:
        error = traceback.format_exc(limit=5)
    finally:
        os.chdir(old_dir)

    return stdout_capture.getvalue(), error


# ─────────────────────────────────────────────────────────────────────────────
# Per-Task Graders  (return float 0.0 – 1.0)
# ─────────────────────────────────────────────────────────────────────────────

def grade_task_1(output_path: str, gold_path: str) -> float:
    """Column-accuracy + row-integrity grader for Task 1."""
    try:
        agent = pd.read_csv(output_path)
        gold  = pd.read_csv(gold_path)
    except Exception:
        return 0.0

    score = 0.0
    total_cols = len(gold.columns)

    # 1. Column name match (0.0–0.25)
    agent_cols = set(c.strip() for c in agent.columns)
    gold_cols  = set(gold.columns)
    col_match  = len(agent_cols & gold_cols) / total_cols
    score += col_match * 0.25

    # 2. Row count match (0.0–0.25)
    if len(agent) == len(gold):
        score += 0.25

    # 3. Value accuracy per matching column (0.0–0.50)
    matched_cols = agent_cols & gold_cols
    if matched_cols:
        col_scores = []
        for col in matched_cols:
            try:
                a_vals = agent[col].astype(str).str.strip().reset_index(drop=True)
                g_vals = gold[col].astype(str).str.strip().reset_index(drop=True)
                common_len = min(len(a_vals), len(g_vals))
                match_pct  = (a_vals[:common_len] == g_vals[:common_len]).mean()
                col_scores.append(match_pct)
            except Exception:
                col_scores.append(0.0)
        score += (sum(col_scores) / len(col_scores)) * 0.50

    return round(min(1.0, max(0.0, score)), 4)


def grade_task_2(output_path: str, gold_path: str) -> float:
    """Date standardization + merge accuracy grader for Task 2."""
    try:
        agent = pd.read_csv(output_path)
        gold  = pd.read_csv(gold_path)
    except Exception:
        return 0.0

    score = 0.0

    # 1. Date format correctness (0.0–0.40)
    if "join_date" in agent.columns:
        try:
            gold_dates  = pd.to_datetime(gold["join_date"],  errors="coerce")
            agent_dates = pd.to_datetime(agent["join_date"], errors="coerce")
            if len(agent_dates) > 0:
                common = min(len(agent_dates), len(gold_dates))
                match  = (agent_dates[:common].dt.date == gold_dates[:common].dt.date).mean()
                score += match * 0.40
        except Exception:
            pass

    # 2. Merge correctness — row count + txn_id presence (0.0–0.40)
    if len(agent) == len(gold):
        score += 0.20
    if "txn_id" in agent.columns:
        score += 0.10
    if "amount" in agent.columns:
        score += 0.10

    # 3. Column completeness (0.0–0.20)
    gold_cols  = set(gold.columns)
    agent_cols = set(agent.columns)
    score += (len(gold_cols & agent_cols) / len(gold_cols)) * 0.20

    return round(min(1.0, max(0.0, score)), 4)


def grade_task_3(output_path: str, gold_path: str) -> float:
    """Aggregation accuracy grader for Task 3."""
    try:
        agent = pd.read_csv(output_path)
        gold  = pd.read_csv(gold_path)
    except Exception:
        return 0.0

    score = 0.0

    # 1. Correct columns (0.0–0.20)
    required = {"department", "mean_salary"}
    if required.issubset(set(agent.columns)):
        score += 0.20
    else:
        return round(score, 4)   # can't grade further

    # 2. Correct departments present (0.0–0.30)
    gold_depts  = set(gold["department"].str.strip())
    agent_depts = set(agent["department"].str.strip())
    dept_match  = len(gold_depts & agent_depts) / len(gold_depts)
    score += dept_match * 0.30

    # 3. Mean salary accuracy per department (0.0–0.50)
    try:
        agent_indexed = agent.set_index(agent["department"].str.strip())["mean_salary"]
        gold_indexed  = gold.set_index(gold["department"].str.strip())["mean_salary"]
        sal_scores = []
        for dept in gold_depts:
            if dept in agent_indexed.index:
                a_val = float(agent_indexed[dept])
                g_val = float(gold_indexed[dept])
                # Within 5% → full credit; within 15% → partial credit
                rel_err = abs(a_val - g_val) / max(abs(g_val), 1)
                if rel_err <= 0.05:
                    sal_scores.append(1.0)
                elif rel_err <= 0.15:
                    sal_scores.append(0.5)
                else:
                    sal_scores.append(0.0)
            else:
                sal_scores.append(0.0)
        score += (sum(sal_scores) / len(sal_scores)) * 0.50
    except Exception:
        pass

    return round(min(1.0, max(0.0, score)), 4)


# ─────────────────────────────────────────────────────────────────────────────
# Reward Function  (research-level, trajectory-aware)
# ─────────────────────────────────────────────────────────────────────────────

def compute_reward(
    task_score: float,
    had_error: bool,
    step_count: int,
    max_steps: int,
    best_so_far: float,
    is_repeated_action: bool = False,
) -> float:
    """
    Multi-signal reward combining:
      • Base accuracy score          (0.0–1.0)
      • Incremental improvement      (+0.20 if score improved)
      • Efficiency bonus             (+0.10 if solved within 3 steps)
      • Error penalty                (-0.30 for runtime/syntax errors)
      • Loop penalty                 (-0.20 if agent repeated same action)
      • Slowness penalty             (-0.05 after 70% of max steps used)

    Formula:
      reward = accuracy + incremental + efficiency - errors - loops - slowness
    """
    reward = task_score

    # ── Incremental improvement bonus ──────────────────────────────────────
    if task_score > best_so_far:
        reward += 0.20

    # ── Efficiency bonus: solved quickly ───────────────────────────────────
    if task_score >= 0.95 and step_count <= 3:
        reward += 0.10

    # ── Error penalty: syntax / runtime error in agent's code ──────────────
    if had_error:
        reward -= 0.30

    # ── Loop penalty: agent repeated the same action ──────────────────────
    if is_repeated_action:
        reward -= 0.20

    # ── Slowness penalty: taking too many steps ───────────────────────────
    if step_count > int(max_steps * 0.7):
        reward -= 0.05

    return round(min(1.0, max(0.0, reward)), 4)



# ─────────────────────────────────────────────────────────────────────────────
# Main Environment Class
# ─────────────────────────────────────────────────────────────────────────────

class DataAnalystEnvironment(Environment):
    """
    OpenEnv environment: Data Analyst Sandbox.
    The agent must write Pandas code to clean/transform messy CSV files.
    """
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        self._state      = DataAnalystState()
        self._task_id    = 1
        self._workdir    = ""  # temp working dir per episode
        self._gold_df    = None
        self._best_score = 0.0
        self._last_action = ""  # for loop detection

    # ── reset ─────────────────────────────────────────────────────────────────
    def reset(self, task_id: int = 1, seed=None, episode_id=None, **kwargs) -> DataAnalystObservation:
        import tempfile, shutil

        # Clean up previous workdir if any
        if self._workdir and os.path.isdir(self._workdir):
            shutil.rmtree(self._workdir, ignore_errors=True)

        task_id = int(task_id) if task_id in (1, 2, 3) else 1
        self._task_id    = task_id
        self._best_score = 0.0
        self._last_action = ""
        cfg              = TASK_CONFIG[task_id]

        # Create a fresh isolated temp directory for this episode
        self._workdir = tempfile.mkdtemp(prefix="da_env_")

        # Copy the relevant input CSVs into the workdir
        for agent_name, source_name in cfg["input_files"].items():
            src = os.path.join(TASKS_DIR, source_name)
            dst = os.path.join(self._workdir, agent_name)
            import shutil
            shutil.copy2(src, dst)

        # Load gold truth
        gold_path    = os.path.join(TASKS_DIR, cfg["gold_file"])
        self._gold_df = pd.read_csv(gold_path)

        # Reset state
        self._state = DataAnalystState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            task_id=task_id,
            max_steps=10,
            cumulative_penalty=0.0,
            best_score_so_far=0.0,
        )

        return DataAnalystObservation(
            done=False,
            reward=None,
            task_id=task_id,
            task_description=cfg["description"],
            execution_output="Environment ready. Write your Pandas code.",
            current_score=0.0,
            df_preview=None,
            error_message=None,
            steps_remaining=self._state.max_steps,
        )

    # ── step ──────────────────────────────────────────────────────────────────
    def step(self, action: DataAnalystAction, timeout_s=None, **kwargs) -> DataAnalystObservation:
        self._state.step_count += 1
        cfg         = TASK_CONFIG[self._task_id]
        grader_fn   = globals()[cfg["grader"]]
        gold_path   = os.path.join(TASKS_DIR, cfg["gold_file"])
        output_path = os.path.join(self._workdir, "output.csv")

        # Execute agent's code
        stdout, error = safe_exec(action.python_code, self._workdir)
        had_error     = error is not None

        # Detect repeated/looping actions
        is_repeated = (action.python_code.strip() == self._last_action.strip())
        self._last_action = action.python_code

        # Grade the output
        task_score = 0.0
        df_preview = None
        if os.path.exists(output_path):
            task_score = grader_fn(output_path, gold_path)
            try:
                preview_df = pd.read_csv(output_path)
                df_preview = preview_df.head(5).to_string(index=False)
            except Exception:
                pass
        elif not had_error:
            error = "output.csv was not created. Make sure to call df.to_csv('output.csv', index=False)"

        # Compute reward with multi-signal trajectory analysis
        reward = compute_reward(
            task_score=task_score,
            had_error=had_error,
            step_count=self._state.step_count,
            max_steps=self._state.max_steps,
            best_so_far=self._best_score,
            is_repeated_action=is_repeated,
        )

        if task_score > self._best_score:
            self._best_score = task_score

        # Update state
        if had_error:
            self._state.cumulative_penalty += 0.10
        self._state.best_score_so_far = self._best_score

        # Determine if episode is done
        done = (task_score >= 0.95) or (self._state.step_count >= self._state.max_steps)

        exec_output = stdout.strip() if stdout.strip() else "Code executed. No print output."
        if error:
            exec_output = f"ERROR:\n{error}"

        return DataAnalystObservation(
            done=done,
            reward=reward,
            task_id=self._task_id,
            task_description=cfg["description"],
            execution_output=exec_output,
            current_score=task_score,
            df_preview=df_preview,
            error_message=error,
            steps_remaining=max(0, self._state.max_steps - self._state.step_count),
        )

    # ── state ─────────────────────────────────────────────────────────────────
    @property
    def state(self) -> DataAnalystState:
        return self._state
