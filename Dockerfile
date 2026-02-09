FROM python:3.12-slim

# 1) System deps for matplotlib + fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libfreetype6-dev \
    libpng-dev \
    fonts-dejavu \
    tzdata \
  && rm -rf /var/lib/apt/lists/*

# 2) App directory
WORKDIR /app

# 3) Python deps (install directly; no extra files needed)
RUN pip install --no-cache-dir \
    aiogram==3.* \
    aiosqlite==0.* \
    httpx==0.* \
    matplotlib==3.*

# 4) Copy code
COPY bot.py /app/bot.py

# 5) Environment defaults
ENV PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    TZ=UTC

# 6) Run
CMD ["python", "/app/bot.py"]
