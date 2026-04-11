"""
inference.py — OpenEnv Hackathon strictly compliant agent code.

Uses the OpenAI Client with structured [START]/[STEP]/[END] logging.
Includes retry logic, progressive reasoning, and deterministic prompting.
"""
import os
import sys
import time
from typing import List, Optional

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI

# ── Environment Variables for Submission Compliance ──────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.getenv("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN     = os.getenv("HF_TOKEN", "")

# Load our local client. (Local testing works against port 7860)
sys.path.insert(0, os.path.dirname(__file__))
from client import DataAnalystEnv, DataAnalystAction  # type: ignore

client = OpenAI(
    api_key=HF_TOKEN or "dummy_key_if_missing",
    base_url=API_BASE_URL,
)

ENV_URL = os.getenv("ENV_URL", "http://localhost:7860")
MAX_STEPS = 10
MAX_RETRIES = 3   # Retry on rate-limit (429) or transient errors


# ── Smarter System Prompt for progressive, reasoning-based behavior ──────────
SYSTEM_PROMPT = """You are an expert Python Data Analyst solving data cleaning tasks.

WORKFLOW — Think step by step:
1. First, LOAD the CSV file(s) and inspect columns/dtypes/shape with print().
2. Then, CLEAN the data: strip whitespace, fix dtypes, handle missing values.
3. Then, TRANSFORM: merge, aggregate, or reshape as the task requires.
4. Finally, SAVE the result to 'output.csv' using df.to_csv('output.csv', index=False).

RULES:
- Respond ONLY with raw executable Python code. No markdown fences, no explanations.
- Always import pandas at the top of your code.
- Always save your final result to 'output.csv'.
- If you see an error in execution_output, carefully analyze the traceback and fix ONLY the broken part.
- If your score is < 1.0, re-read the task description carefully and refine your approach.
- NEVER repeat the exact same code twice — always improve something.
- Use print() to inspect intermediate results so you can debug effectively.

COMMON PATTERNS:
- Strip whitespace: df.columns = df.columns.str.strip(); df[col] = df[col].str.strip()
- Parse dates: pd.to_datetime(df['col'], dayfirst=True, format='mixed')
- Fill missing: df['col'].fillna(df.groupby('key')['col'].transform('median'))
- Merge: df1.merge(df2, on='key', how='left')
"""


def extract_code(text: str) -> str:
    """Strip markdown code fences if the LLM wraps its response."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def llm_call_with_retry(messages: list, retries: int = MAX_RETRIES) -> str:
    """Call the LLM with automatic retry on transient/rate-limit errors."""
    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.05,   # Near-deterministic for reproducibility
                max_tokens=2048,
            )
            return response.choices[0].message.content or "print('No code generated')"
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "rate" in error_str.lower():
                # Rate limited — exponential backoff
                wait_time = 2 ** attempt
                print(f"[DEBUG] Rate limited (attempt {attempt}/{retries}), waiting {wait_time}s...", flush=True)
                time.sleep(wait_time)
            elif attempt < retries:
                time.sleep(2)
            else:
                return f"print('LLM Error after {retries} retries: {error_str}')"
    return "print('LLM call failed')"


# ── Structured Logging (strict hackathon format) ─────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = str(error).replace("\n", " ").replace("\r", "") if error else "null"
    done_val = str(done).lower()
    action_val = repr(action)
    print(
        f"[STEP] step={step} action={action_val} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


# ── Main Task Runner ─────────────────────────────────────────────────────────

def run_task(task_id: int):
    task_name = f"task_{task_id}"
    log_start(task=task_name, env="data-analyst-sandbox", model=MODEL_NAME)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    try:
        with DataAnalystEnv(base_url=ENV_URL).sync() as env:
            result = env.reset(task_id=task_id)
            obs = result.observation

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": (
                    f"Task Goal:\n{obs.task_description}\n\n"
                    f"Step 1: Start by loading and inspecting the data. "
                    f"Print the columns, dtypes, and first 3 rows to understand the structure."
                )},
            ]

            for step in range(1, MAX_STEPS + 1):
                if result.done:
                    break

                # Call LLM with retry logic
                raw_reply = llm_call_with_retry(messages)
                python_code = extract_code(raw_reply)

                messages.append({"role": "assistant", "content": raw_reply})

                # Execute step in environment
                result = env.step(DataAnalystAction(python_code=python_code))
                obs = result.observation

                reward = result.reward or 0.0
                done = result.done
                error = obs.error_message
                score = obs.current_score

                rewards.append(reward)
                steps_taken = step

                log_step(step=step, action=python_code, reward=reward, done=done, error=error)

                # Build progressive feedback for the next step
                if done:
                    break

                if error:
                    feedback = (
                        f"Your code produced an error:\n{obs.execution_output}\n\n"
                        f"Fix the error and try again. Do NOT repeat the same code."
                    )
                elif score < 0.95:
                    feedback = (
                        f"Execution output:\n{obs.execution_output}\n"
                        f"Current score: {score:.2f}/1.00\n"
                        f"Steps remaining: {obs.steps_remaining}\n\n"
                        f"Your score is not perfect yet. Re-read the task description carefully "
                        f"and improve your code. Focus on what might be missing or incorrect."
                    )
                else:
                    feedback = f"Score: {score:.2f}. Great work!"

                messages.append({"role": "user", "content": feedback})

                time.sleep(2)

            success = score >= 0.8

    except Exception as e:
        print(f"[DEBUG] Environment execution error: {e}", flush=True)
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


def main():
    for task_id in [1, 2, 3]:
        run_task(task_id)


if __name__ == "__main__":
    main()
