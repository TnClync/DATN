FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY app/frontend/dist ./app/frontend/dist

ENV DATN_ROOT=/app
ENV DATN_ARTIFACTS_DIR=/app/artifacts

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
