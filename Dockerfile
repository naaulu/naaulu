FROM ubuntu:26.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git curl ca-certificates pkg-config \
    libhdf5-dev libnetcdf-dev \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

WORKDIR /opt/naaulu
COPY . .
RUN ./install.sh

FROM ubuntu:26.04

# curl is invoked by gauge.py for the GHCN station list and inventory
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/naaulu /opt/naaulu
COPY --from=build /root/.local/share/uv/python /root/.local/share/uv/python

ENV PATH="/opt/naaulu/.venv/bin:$PATH" \
    VIRTUAL_ENV="/opt/naaulu/.venv" \
    PYTHON_GIL=0
