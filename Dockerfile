# Dockerfile
FROM python:3.13-slim

# Prevents Python from writing .pyc files and buffers stdout/stderr less
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System deps (keep minimal; add build-essential only if you need compiled wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
  && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install --no-cache-dir uv

# Copy only dependency files first for better Docker layer caching
COPY pyproject.toml ./
# If you have uv.lock, copy it too (recommended)
COPY uv.lock ./

# Install dependencies into the system environment (not a venv)
# --frozen ensures it follows uv.lock exactly (if present)
RUN uv sync --frozen --no-dev

# Now copy the rest of the app
COPY . .

# Ensure your Chroma persist dir exists (your code uses ./chroma_langchain_db)
RUN mkdir -p /app/chroma_langchain_db

EXPOSE 8000

# Run FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
