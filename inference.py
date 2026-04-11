"""
inference.py — OpenEnv Hackathon strictly compliant agent code.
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

SYSTEM_PROMPT = """You are an expert Python Data Analyst.
You have ONE action available: submit Python/Pandas code.
Your code is executed in a secure sandbox.
Always save your final result to 'output.csv'.
Rules:
- Read input CSVs directly (e.g. 'input.csv', 'users.csv').
- Do NOT use markdown code fences in your reply! Respond ONLY with raw Python code.
- If you see an error in execution_output, fix it in your next response.
"""

def extract_code(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = str(error).replace("\n", " ").replace("\r", "") if error else "null"
    done_val = str(done).lower()
    action_val = action.replace("\n", " ").replace("\r", " ")
    print(
        f"[STEP] step={step} action={action_val} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

def run_task(task_id: int):
    task_name = f"task{task_id}"
    log_start(task=task_name, env="data_analyst_env", model=MODEL_NAME)
    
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
                {"role": "user", "content": f"Task Goal:\n{obs.task_description}"},
            ]

            for step in range(1, MAX_STEPS + 1):
                if result.done:
                    break
                    
                try:
                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=messages,
                        temperature=0.1,
                        max_tokens=2048,
                    )
                    raw_reply = response.choices[0].message.content or "print('No code generated')"
                    python_code = extract_code(raw_reply)
                except Exception as e:
                    python_code = f"print('LLM Error: {str(e)}')"
                    raw_reply = python_code

                messages.append({"role": "assistant", "content": raw_reply})

                result = env.step(DataAnalystAction(python_code=python_code))
                obs = result.observation
                
                reward = result.reward or 0.0
                done = result.done
                error = obs.error_message
                score = obs.current_score

                rewards.append(reward)
                steps_taken = step
                
                log_step(step=step, action=python_code, reward=reward, done=done, error=error)

                feedback = f"Execution output:\n{obs.execution_output}\nScore: {score}\nErrors: {obs.error_message}"
                messages.append({"role": "user", "content": feedback})
                
                time.sleep(2)
                
                if done:
                    break
                    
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
