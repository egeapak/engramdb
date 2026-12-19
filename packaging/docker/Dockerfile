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
# The runtime image is distroless Debian 13 (trixie), not 12 (bookworm): the
# release binaries are built on Ubuntu 24.04 and need glibc 2.39, and bookworm
# has 2.36.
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

# ---- the directories the runtime image needs ---------------------------
# The runtime image has no shell, so they are made here and copied in.
# Directories have no architecture: build the stage on the build machine,
# so an arm64 image needs no emulation for it.
FROM --platform=$BUILDPLATFORM debian:trixie-slim AS dirs
RUN mkdir -p /out/data /out/config /out/models /out/home/engramdb \
 && chown 10001:10001 /out/data /out/config /out/models /out/home/engramdb \
 && chmod 0700 /out/data /out/config /out/models /out/home/engramdb \
 && chmod 0755 /out/home

# ---- runtime ---------------------------------------------------------------
# Distroless: glibc, libgcc, CA certificates (the first start downloads the
# models from Hugging Face) and nothing else. No shell, no package manager.
# The binary links only libc, libm and libgcc_s. To debug inside a running
# container, build with the `:debug` tag of the same image, which adds a
# busybox shell.
FROM gcr.io/distroless/cc-debian13
# COPY --from keeps each directory's owner and mode as the stage set them.
COPY --from=dirs /out/ /
COPY --from=bin --chmod=0755 /out/engramdb /usr/bin/engramdb

# The user is a number, not a name: the image has no entry for it in
# /etc/passwd, and nothing needs one (HOME is set below). It stays 10001, the
# uid of the 0.10.0 image, so existing volumes keep working.
ENV ENGRAMDB_DATA_DIR=/data \
    ENGRAMDB_CONFIG_DIR=/config \
    ENGRAMDB_MODEL_CACHE_DIR=/models \
    ENGRAMDB_SERVER_LISTEN=0.0.0.0:7443 \
    HOME=/home/engramdb
VOLUME ["/data", "/config", "/models"]
EXPOSE 7443
USER 10001:10001

# /readyz answers 200 once every store was opened (and migrated) at start.
# `engramdb health` asks it, so the image needs no shell or HTTP client. When
# ENGRAMDB_SERVER_LISTEN moves the port, set ENGRAMDB_HEALTH_PORT to the same
# port.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD ["/usr/bin/engramdb", "health"]

ENTRYPOINT ["/usr/bin/engramdb"]
CMD ["serve", "--listen"]
