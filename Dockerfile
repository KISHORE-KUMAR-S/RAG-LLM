FROM python:3.12-slim-bookworm

WORKDIR /app

# Install required system packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    wget \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -fsSL https://ollama.ai/install.sh | sh

# Install uv (fast Python package manager)
RUN pip install uv

# Copy dependency files first (Docker layer caching)
COPY pyproject.toml .
COPY uv.lock* .

# Install dependencies
RUN uv sync --frozen --no-dev

# Copy application code
COPY app/ app/

# Create non-root user for security
RUN useradd --create-home appuser
USER appuser

# Expose Ports
EXPOSE 8000 11434

# Health check for API
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start Ollama in background and run the API
CMD ollama serve & sleep 5 && ollama pull llama3.2 & \
    uv run uvicorn app.main:app --host 0.0.0.0 --port 8000