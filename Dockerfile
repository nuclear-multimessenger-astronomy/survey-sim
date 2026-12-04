# Multi-stage container image for survey-sim (Rust core + PyO3 Python bindings).

FROM python:3.11-slim-bookworm AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/root/.cargo/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        libhdf5-dev \
        patchelf \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable

RUN pip install --no-cache-dir "maturin[patchelf]>=1.0,<2.0"

WORKDIR /build
COPY Cargo.toml Cargo.lock config.defaults.yaml ./
COPY src ./src
COPY python ./python
COPY scripts ./scripts

RUN cd /build/python \
    && maturin build --release --compatibility linux --interpreter python3 --out /wheels

FROM python:3.11-slim-bookworm AS runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libhdf5-103-1 \
        libhdf5-hl-100 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /wheels/*.whl /tmp/wheels/
COPY config.defaults.yaml /app/config.defaults.yaml
COPY scripts /app/scripts

RUN pip install --no-cache-dir \
        /tmp/wheels/*.whl \
        numpy \
        huggingface_hub \
        pyyaml \
    && rm -rf /tmp/wheels

RUN python3 -c "import survey_sim; print('survey_sim ready')"

CMD ["python3"]
