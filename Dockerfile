FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.lock ./
COPY packages/echo_sar_core packages/echo_sar_core
COPY packages/echo_sar_analysis packages/echo_sar_analysis
COPY packages/echo_sar_api packages/echo_sar_api

RUN pip install --no-cache-dir -r requirements.lock \
    && pip install --no-cache-dir --no-deps \
        ./packages/echo_sar_core \
        ./packages/echo_sar_analysis \
        ./packages/echo_sar_api

ENTRYPOINT ["echo-sar"]
CMD ["--help"]
