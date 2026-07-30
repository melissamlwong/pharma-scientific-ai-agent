FROM python:3.12-slim

WORKDIR /app

# Use the committed lockfile so local container builds resolve the same dependencies.
RUN pip install --no-cache-dir uv==0.11.32
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY . .
RUN uv sync --frozen --no-dev

EXPOSE 8501
CMD ["uv", "run", "--no-sync", "streamlit", "run", "streamlit_ui/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
