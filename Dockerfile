FROM python:3.11-slim

WORKDIR /workspace

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# App code + small demo assets (mount Kaggle/ artifacts at runtime).
COPY app ./app
COPY model_demo ./model_demo

ENV PYTHONPATH=/workspace/app
EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
