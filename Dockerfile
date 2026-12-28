# Local & Home-Server / NAS (Tailscale) Multi-Stage Container for Ebenezer Money
# Installs pinned dependencies from `requirements.lock` and preserves `ebenezer/**/*.py` source files.

FROM python:3.12-slim AS builder

WORKDIR /build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml requirements.lock README.md LICENSE ./
COPY ebenezer ./ebenezer

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps -r requirements.lock


FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="Ebenezer Money" \
      org.opencontainers.image.description="Free, self-hosted, local-first personal finance register, portfolio backtester & US retirement tax simulator" \
      org.opencontainers.image.url="https://ebenezermoney.com/" \
      org.opencontainers.image.source="https://github.com/ebenezermoneyllc/ebenezer" \
      org.opencontainers.image.vendor="Ebenezer Money LLC" \
      org.opencontainers.image.licenses="FSL-1.1-ALv2" \
      io.modelcontextprotocol.server.name="io.github.ebenezermoneyllc/ebenezer"

WORKDIR /app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EBENEZER_DATA_DIR=/data

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /build/ebenezer ./ebenezer
COPY docs ./docs
COPY LICENSE ./LICENSE

RUN groupadd --gid 1000 ebenezer \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/ebenezer --shell /usr/sbin/nologin ebenezer \
    && install -d -m 0700 -o ebenezer -g ebenezer /data /data/files /data/logs

USER ebenezer:ebenezer

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD ["/opt/venv/bin/python", "-c", "import json, sys, urllib.request; opener = urllib.request.build_opener(urllib.request.ProxyHandler({})); resp = opener.open('http://127.0.0.1:8080/api/state/revision', timeout=3.0); body = json.loads(resp.read(4096).decode('utf-8')); resp.close(); rev = body.get('state_revision'); sys.exit(0 if resp.status == 200 and isinstance(rev, int) and not isinstance(rev, bool) else 1)"]

CMD ["uvicorn", "ebenezer.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-proxy-headers"]
