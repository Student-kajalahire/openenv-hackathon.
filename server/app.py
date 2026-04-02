# server/app.py — FastAPI setup using OpenEnv's create_fastapi_app()
import sys
import os

# Ensure both server/ dir and project root are on the path
server_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(server_dir)
sys.path.insert(0, server_dir)
sys.path.insert(0, project_root)

from openenv.core.env_server import create_fastapi_app
from environment import DataAnalystEnvironment
from models import DataAnalystAction, DataAnalystObservation

app = create_fastapi_app(
    env=DataAnalystEnvironment,
    action_cls=DataAnalystAction,
    observation_cls=DataAnalystObservation,
)
