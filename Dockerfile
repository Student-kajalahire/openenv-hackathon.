# Dockerfile for the Data Analyst Sandbox OpenEnv environment
# Compatible with Hugging Face Spaces (port 7860)

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install server dependencies first (cached layer)
COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy entire project (models.py, tasks/ CSVs, server/ code)
COPY . .

# HF Spaces requires port 7860
EXPOSE 7860

# Start the FastAPI server via uvicorn
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
