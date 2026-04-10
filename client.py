# client.py — EnvClient subclass (what users import to connect to the environment)
from openenv.core.env_client import EnvClient
from openenv.core.client_types import StepResult
from models import DataAnalystAction, DataAnalystObservation, DataAnalystState  # type: ignore


class DataAnalystEnv(EnvClient[DataAnalystAction, DataAnalystObservation, DataAnalystState]):
    """
    Client for the Data Analyst Sandbox environment.

    Usage (sync):
        with DataAnalystEnv(base_url="http://localhost:7860").sync() as env:
            obs = env.reset(task_id=1)
            result = env.step(DataAnalystAction(python_code="..."))

    Usage (async):
        async with DataAnalystEnv(base_url="http://localhost:7860") as env:
            obs = await env.reset(task_id=1)
            result = await env.step(DataAnalystAction(python_code="..."))
    """

    def _step_payload(self, action: DataAnalystAction) -> dict:
        return {"python_code": action.python_code}

    def _parse_result(self, payload: dict) -> StepResult:
        obs_data = payload.get("observation", {})
        return StepResult(
            observation=DataAnalystObservation(
                done=payload.get("done", False),
                reward=payload.get("reward"),
                task_id=obs_data.get("task_id", 1),
                task_description=obs_data.get("task_description", ""),
                execution_output=obs_data.get("execution_output", ""),
                current_score=obs_data.get("current_score", 0.0),
                df_preview=obs_data.get("df_preview"),
                error_message=obs_data.get("error_message"),
                steps_remaining=obs_data.get("steps_remaining", 10),
            ),
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: dict) -> DataAnalystState:
        return DataAnalystState(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
            task_id=payload.get("task_id", 1),
            max_steps=payload.get("max_steps", 10),
            cumulative_penalty=payload.get("cumulative_penalty", 0.0),
            best_score_so_far=payload.get("best_score_so_far", 0.0),
        )
