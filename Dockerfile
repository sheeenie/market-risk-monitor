FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY data/events.csv ./data/events.csv

# reports/ and data/cache/ are written at run time: mount them to keep the output, e.g.
#   docker run --rm -v "$PWD/reports:/app/reports" -e ANTHROPIC_API_KEY market-risk-monitor run
RUN useradd --create-home app && mkdir -p reports data/cache data/news && chown -R app /app
USER app

ENTRYPOINT ["mrm"]
CMD ["run", "--ticker", "NVDA"]
