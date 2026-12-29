FROM rust:1-slim-bookworm AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
COPY web ./web
COPY scripts ./scripts
RUN cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /app/target/release/fieldlog-node /usr/local/bin/fieldlog-node
COPY brand ./brand
ENV FIELDLOG_DATA_DIR=/app/data
EXPOSE 8787
CMD ["fieldlog-node"]
