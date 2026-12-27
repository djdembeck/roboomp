# Tern (stencil-hq/tern) agent image: a thin layer over robomp's `:dev` image
# (C toolchain, clang/libclang, cmake, libssl-dev) adding only the system
# libraries Tern's headless Linux `just test` / `just tern-shots` need: Mesa's
# software Vulkan (lavapipe) / EGL / GL drivers for wgpu, the Wayland and
# xkbcommon client libraries, a baseline font, and the mold linker CI uses.
#
# Rust (rustup + the pinned nightly), Bun, just, uv, Go and cargo-nextest are
# NOT baked here: `robomp provision` installs them at boot from the profile's
# [toolchains] in ./robomp.toml, into the shared /data caches.
FROM ghcr.io/stencil-hq/roboomp:dev

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        mesa-vulkan-drivers libvulkan1 libegl1 libegl-mesa0 libgl1-mesa-dri \
        libwayland-client0 libwayland-cursor0 libxkbcommon0 xkb-data \
        fonts-dejavu-core jq mold \
    && rm -rf /var/lib/apt/lists/*

# Compile cache for Rust; `[workspace.env]` in robomp.toml turns it on.
RUN case "$(uname -m)" in \
        x86_64) sum=8777f1ed84f04a5951e1d556599e5ab5fbd25ce7f547e324a9392b7c82db958f ;; \
        aarch64) sum=5e7e27f5fedf0370003ea36f1c18b5493d58f0802830026a6d818fd2748cf7f0 ;; \
    esac \
    && curl -fsSLo /tmp/kache.tar.gz "https://github.com/kunobi-ninja/kache/releases/download/v2.6.0/kache-$(uname -m)-unknown-linux-musl.tar.gz" \
    && echo "$sum  /tmp/kache.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/kache.tar.gz -C /usr/local/bin --no-same-owner kache kache-engine \
    && rm /tmp/kache.tar.gz

# cc invokes `ld` from COMPILER_PATH first: link with mold, as in Tern's CI.
ENV COMPILER_PATH=/usr/libexec/mold
