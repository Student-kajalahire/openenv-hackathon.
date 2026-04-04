# models.py — Pydantic data contracts for the Data Analyst Sandbox environment
from typing import Optional
from openenv.core.env_server import Action, Observation, State


class DataAnalystAction(Action):
    """
    The only action an agent can take.
    Submit a string of Python/Pandas code to execute inside the sandbox.

    Example:
        DataAnalystAction(python_code=\"\"\"
            import pandas as pd
            df = pd.read_csv('input.csv')
            df = df.drop_duplicates()
            df.to_csv('output.csv', index=False)
        \"\"\")
    """
    python_code: str


class DataAnalystObservation(Observation):
    """
    What the agent sees after each step.
    'done' and 'reward' are inherited from the Observation base class.
    """
    task_id: int                            # 1, 2, or 3
    task_description: str                   # Natural language goal for the task
    execution_output: str                   # stdout / stderr from running the code
    current_score: float                    # Partial score so far  (0.0 – 1.0)
    df_preview: Optional[str] = None        # First 5 rows of output.csv (as string)
    error_message: Optional[str] = None     # None if code ran without errors
    steps_remaining: int = 10              # How many steps the agent has left


class DataAnalystState(State):
    """
    Episode-level metadata.
    'episode_id' and 'step_count' are inherited from the State base class.
    """
    task_id: int = 1
    max_steps: int = 10
    cumulative_penalty: float = 0.0
    best_score_so_far: float = 0.0
