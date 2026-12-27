FROM python:3.11-slim

WORKDIR /workspace

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source (mount LFS artifacts / HF downloads at runtime).
COPY app ./app
COPY model_demo ./model_demo
COPY scripts ./scripts
COPY docs ./docs
COPY pyproject.toml README.md ./

ENV PYTHONPATH=/workspace
EXPOSE 8000

CMD ["uvicorn", "app.src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
