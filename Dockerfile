FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir uv && uv pip install --system --no-cache .

COPY src ./src
COPY frontend ./frontend
COPY docs ./docs

ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uvicorn", "cad2real.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
