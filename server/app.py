# server/app.py — FastAPI setup using OpenEnv's create_app()
import sys
import os

# Ensure both server/ dir and project root are on the path
server_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(server_dir)
sys.path.insert(0, server_dir)
sys.path.insert(0, project_root)

from openenv.core.env_server.http_server import create_app
from environment import DataAnalystEnvironment
from models import DataAnalystAction, DataAnalystObservation

app = create_app(
    DataAnalystEnvironment,
    DataAnalystAction,
    DataAnalystObservation,
    env_name="data_analyst",
    max_concurrent_envs=5,
)

@app.get("/")
def read_root():
    return {"status": "ok", "message": "Data Analyst OpenEnv Server is Running!"}


def main(host: str = "0.0.0.0", port: int = 7860):
    import uvicorn
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    main()
