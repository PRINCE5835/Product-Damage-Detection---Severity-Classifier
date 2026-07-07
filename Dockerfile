FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV TF_CPP_MIN_LOG_LEVEL=3
ENV PYTHONUNBUFFERED=1
EXPOSE 5000
CMD gunicorn backend.wsgi:app --bind 0.0.0.0:$PORT --timeout 120 --workers 1 --log-level debug
