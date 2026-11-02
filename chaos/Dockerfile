FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY faults.py proxy.py ./
RUN useradd --create-home appuser
USER appuser

EXPOSE 8100
CMD ["python", "proxy.py"]