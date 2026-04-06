"""
inference.py — OpenEnv Hackathon strictly compliant agent code.
"""
import os
import sys
import time
from typing import List, Optional

from openai import OpenAI

# ── Environment Variables for Submission Compliance ──────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.getenv("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN     = os.getenv("HF_TOKEN", "")

# Load our local client. (Local testing works against port 7860)
sys.path.insert(0, os.path.dirname(__file__))
from client import DataAnalystEnv, DataAnalystAction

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

def run_task(task_id: int):
    # Mandatory START structured log
    print("[START]", flush=True)
    
    score = 0.0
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
                # 1. Call LLM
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

            # 2. Add assistant response to history
            messages.append({"role": "assistant", "content": raw_reply})

            # 3. Execute step in environment
            result = env.step(DataAnalystAction(python_code=python_code))
            obs = result.observation
            score = obs.current_score
            
            # Mandatory STEP structured log
            # The standard hackathon format expects specific variables like `reward`, `done`, `step_count`
            print(f"[STEP] step_count={step}, action={repr(python_code[:50]) + '...'}, reward={result.reward}, done={result.done}", flush=True)

            # 4. Add environment feedback to history
            feedback = f"Execution output:\n{obs.execution_output}\nScore: {score}\nErrors: {obs.error_message}"
            messages.append({"role": "user", "content": feedback})
            
            # Rate limiting buffer since runtime allows up to 20 mins
            time.sleep(2)
            
            if result.done:
                break

    # Mandatory END structured log
    print(f"[END] final_score={score}", flush=True)

def main():
    for task_id in [1, 2, 3]:
        # The hackathon evaluator requires [START], [STEP], [END] per episode typically.
        # This will run all 3 tasks in sequence.
        run_task(task_id)

if __name__ == "__main__":
    main()
