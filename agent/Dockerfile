FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent.py scorer.py report.py judge.py compare.py guardrails.py tasks.json tasks_retail.json \
     retail_policy.md retail_policy_careful.md \
     scenarios.json judge_calibration.json ./
RUN useradd --create-home appuser && mkdir -p /app/results && chown appuser /app/results
USER appuser

ENTRYPOINT ["python", "agent.py"]