FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Standard library only. report.py computes pass rates the same way as the CLI.
COPY agent/report.py metrics/exporter.py ./
RUN useradd --create-home appuser
USER appuser

EXPOSE 9108
CMD ["python", "exporter.py"]
