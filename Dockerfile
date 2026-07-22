FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/adoptai/.cache/huggingface

RUN groupadd --system adoptai && useradd --system --gid adoptai --create-home adoptai

WORKDIR /app
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY --chown=adoptai:adoptai . .
RUN mkdir -p /home/adoptai/.cache/huggingface && chown -R adoptai:adoptai /home/adoptai

USER adoptai
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=10s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
