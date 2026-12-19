FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY pyproject.toml bridge.py ./
RUN pip install --no-cache-dir . \
 && groupadd --gid 65532 gpuvortex \
 && useradd --uid 65532 --gid 65532 --no-create-home --shell /sbin/nologin gpuvortex \
 && chown -R 65532:65532 /app

USER 65532:65532

EXPOSE 8090

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
  CMD python3 -c "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=2); sys.exit(0 if r.status == 200 else 1)"

ENTRYPOINT ["aisimulate-bridge"]
CMD ["serve", "--host", "127.0.0.1", "--port", "8090"]
