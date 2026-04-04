"""
baseline.py — Reproducible baseline inference script for the Data Analyst Sandbox.

Uses Groq (FREE) with Llama 3.3 70B — no payment required.
Groq provides an OpenAI-compatible API, so we use the openai SDK with a different base_url.

Setup:
    1. Get free API key from https://console.groq.com/keys
    2. Run:  $env:GROQ_API_KEY = "gsk_your_key_here"
             python baseline.py
"""

import os
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

# Load the API key from the .env file automatically!
load_dotenv()

# ── Import our environment client and action model ────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from client import DataAnalystEnv, DataAnalystAction

# ── Config ────────────────────────────────────────────────────────────────────
BASE_URL   = os.environ.get("ENV_URL", "http://localhost:7860")
MAX_STEPS  = 10

# Groq API (FREE) — OpenAI-compatible endpoint
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    print("❌  Error: GROQ_API_KEY environment variable is not set.")
    print("   Get your FREE key at: https://console.groq.com/keys")
    print("   Then run:  $env:GROQ_API_KEY = \"gsk_your_key_here\"")
    sys.exit(1)

# Groq uses the same OpenAI SDK — just change base_url
client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

# Model: Llama 3.3 70B (best free model for code generation)
MODEL = "llama-3.3-70b-versatile"

# ── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert Python Data Analyst.
You have ONE tool available: execute_python(code: str).
When you respond, write ONLY raw Python/Pandas code — no markdown fences, no explanation, no comments about what you'll do.
Your code will be executed directly. Always save your final result to 'output.csv'.

Rules:
- Input files (like 'input.csv', 'users.csv', etc.) are already in your working directory.
- Use pandas (import pandas as pd) for all data work.
- If you see an error, fix it in your next response.
- Always end by saving results: df.to_csv('output.csv', index=False)
- Do NOT use os, subprocess, or any file system operations other than pd.read_csv / df.to_csv.
- Respond with ONLY code. No text before or after.
"""


def extract_code(response_text: str) -> str:
    """Strip markdown code fences if the model accidentally adds them."""
    text = response_text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last fence lines
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def run_task(task_id: int) -> float:
    """Run the agent on one task and return the final score."""
    print(f"\n{'='*60}")
    print(f"  TASK {task_id} — Starting...")
    print(f"{'='*60}")

    with DataAnalystEnv(base_url=BASE_URL).sync() as env:
        # Reset environment for this task
        result = env.reset(task_id=task_id)
        obs = result.observation

        messages = [
            {"role": "system",  "content": SYSTEM_PROMPT},
            {"role": "user",    "content": obs.task_description},
        ]

        final_score = 0.0

        for step in range(1, MAX_STEPS + 1):
            # Ask the model for its next action
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
            )
            raw_code = response.choices[0].message.content
            code     = extract_code(raw_code)

            print(f"\n  [Step {step}] Agent writes code ({len(code)} chars)")

            # Send action to environment
            result = env.step(DataAnalystAction(python_code=code))
            obs    = result.observation
            final_score = obs.current_score

            # Add assistant turn + environment feedback to message history
            messages.append({"role": "assistant", "content": raw_code})
            feedback = (
                f"Execution output:\n{obs.execution_output}\n\n"
                f"Current score: {obs.current_score:.4f}\n"
                f"Steps remaining: {obs.steps_remaining}"
            )
            if obs.df_preview:
                feedback += f"\n\nOutput preview (first 5 rows):\n{obs.df_preview}"
            if obs.error_message:
                feedback += f"\n\nError: {obs.error_message}"
            messages.append({"role": "user", "content": feedback})

            print(f"  Score: {obs.current_score:.4f} | Done: {result.done}")

            if result.done:
                if obs.df_preview:
                    print("\n  [FINAL CLEANED DATA PREVIEW]")
                    print("  " + "\n  ".join(obs.df_preview.split("\n")) + "\n")
                break

            # Groq free tier rate limit: ~30 req/min → small delay
            time.sleep(2)

    return final_score


def main():
    print("\n" + "="*60)
    print("  DATA ANALYST SANDBOX — Baseline Inference Script")
    print(f"  Model  : {MODEL} (via Groq — FREE)")
    print(f"  Env URL: {BASE_URL}")
    print("="*60)

    scores = {}
    for task_id in [1, 2, 3]:
        try:
            score = run_task(task_id)
            scores[f"task_{task_id}"] = score
        except Exception as e:
            print(f"\n❌  Task {task_id} failed with error: {e}")
            scores[f"task_{task_id}"] = 0.0

    print("\n" + "="*60)
    print("  BASELINE RESULTS")
    print("="*60)
    difficulties = {1: "Easy  ", 2: "Medium", 3: "Hard  "}
    for i in [1, 2, 3]:
        s = scores.get(f"task_{i}", 0.0)
        bar = "█" * int(s * 20) + "░" * (20 - int(s * 20))
        print(f"  Task {i} ({difficulties[i]}): [{bar}] {s:.4f}")

    avg = sum(scores.values()) / len(scores)
    print(f"\n  Average Score : {avg:.4f}")
    print("="*60)

    # Write results to file for reproducibility
    with open("baseline_results.txt", "w") as f:
        f.write(f"Model: {MODEL} (Groq)\n")
        for k, v in scores.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write(f"average: {avg:.4f}\n")
    print("\n  Results saved to baseline_results.txt ✅")


if __name__ == "__main__":
    main()
