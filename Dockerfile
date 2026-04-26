FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy pyproject.toml and install dependencies
COPY pyproject.toml ./
RUN pip install --no-cache-dir .

# Copy the entire codebase
COPY . .

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV ENABLE_WEB_INTERFACE=true
ENV PORT=7860

EXPOSE 7860

# Start the combined FastAPI + Gradio UI server
CMD ["uvicorn", "orchestrate_env.server.app:app", "--host", "0.0.0.0", "--port", "7860"]
