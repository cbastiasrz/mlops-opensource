FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GIT_PYTHON_REFRESH=quiet

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 jovyan && \
    useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash jovyan

COPY docker/requirements-jupyter.txt /tmp/requirements-jupyter.txt
RUN pip install --no-cache-dir -r /tmp/requirements-jupyter.txt && \
    rm -f /tmp/requirements-jupyter.txt

RUN mkdir -p /workspace/notebooks /workspace/src && \
    chown -R jovyan:jovyan /workspace
WORKDIR /workspace

USER jovyan

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser"]
