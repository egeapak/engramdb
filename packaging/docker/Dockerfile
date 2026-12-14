# syntax=docker/dockerfile:1
#
# The EngramDB network server (`engramdb serve --listen`) in a container.
#
# Two ways to get the binary into the image, chosen with the build argument
# BINARY_SOURCE:
#
#   build     (default) compile it from this checkout, inside Docker:
#               docker build -f packaging/docker/Dockerfile -t engramdb .
#   prebuilt  copy a binary that was already built for each platform, from
#             dist/<arch>/engramdb in the build context (amd64, arm64). The
#             release workflow uses this, so the image holds exactly the
#             binary that the release archives hold:
#               docker buildx build -f packaging/docker/Dockerfile \
#                 --build-arg BINARY_SOURCE=prebuilt \
#                 --platform linux/amd64,linux/arm64 .
#
# The runtime image is Debian 13 (trixie), not 12 (bookworm): the release
# binaries are built on Ubuntu 24.04 and need glibc 2.39, and bookworm has 2.36.
# The binary needs glibc, not musl: the model sweeper returns freed memory to
# the system with glibc's `malloc_trim`.
#
# Every setting comes from the environment (ENGRAMDB_*), a mounted global
# config file (/config/config.toml), or flags after `serve --listen`. See
# docs/users/server.md.

ARG BINARY_SOURCE=build

# ---- compile from source -------------------------------------------------
FROM rust:1-trixie AS bin-build
RUN apt-get update \
 && apt-get install -y --no-install-recommends protobuf-compiler lld \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
# rust-toolchain.toml names the exact compiler; rustup installs it here.
RUN cargo build --release --locked --bin engramdb \
 && install -D -m 0755 target/release/engramdb /out/engramdb

# ---- a binary built outside Docker ---------------------------------------
FROM scratch AS bin-prebuilt
ARG TARGETARCH
COPY dist/${TARGETARCH}/engramdb /out/engramdb

FROM bin-${BINARY_SOURCE} AS bin

# ---- runtime ---------------------------------------------------------------
FROM debian:trixie-slim
# ca-certificates: the first start downloads the models from Hugging Face.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 engramdb \
 && useradd --system --uid 10001 --gid 10001 --home-dir /home/engramdb --create-home \
      --shell /usr/sbin/nologin engramdb \
 && mkdir -p /data /config /models \
 && chown 10001:10001 /data /config /models \
 && chmod 0700 /data /config /models
COPY --from=bin --chmod=0755 /out/engramdb /usr/bin/engramdb

# /data    every store, op log, transcript copy and the registry
# /config  the global config.toml (optional; the environment can set everything)
# /models  the model cache, so a new container does not download them again
ENV ENGRAMDB_DATA_DIR=/data \
    ENGRAMDB_CONFIG_DIR=/config \
    ENGRAMDB_MODEL_CACHE_DIR=/models \
    ENGRAMDB_SERVER_LISTEN=0.0.0.0:7443 \
    HOME=/home/engramdb
VOLUME ["/data", "/config", "/models"]
EXPOSE 7443
USER 10001:10001

# /readyz answers 200 once every store was opened (and migrated) at start.
# Plain bash, so the image needs no HTTP client. The Host header must be one
# the server accepts; localhost always is. When ENGRAMDB_SERVER_LISTEN moves
# the port, set ENGRAMDB_HEALTH_PORT to the same port.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD ["bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/${ENGRAMDB_HEALTH_PORT:-7443} && printf 'GET /readyz HTTP/1.0\\r\\nHost: localhost\\r\\n\\r\\n' >&3 && head -n1 <&3 | grep -q ' 200 '"]

ENTRYPOINT ["/usr/bin/engramdb"]
CMD ["serve", "--listen"]
