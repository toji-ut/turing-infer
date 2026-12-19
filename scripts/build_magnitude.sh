#!/bin/sh
# Builds Magnitude's engine from the source of release 0.3.36 for bench_magnitude.py, which needs it for
# a tuning budget above 60 seconds. Takes about 25 minutes and 11 GB. Dependencies are downloaded first;
# the build itself runs in a sandbox without network or home folder. The source and the program are kept.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
dir=$root/third_party/magnitude-src
rust=$(rustc --print sysroot)
mkdir -p "$dir/src" "$dir/cargo-home"
[ -f "$dir/src/inference/Cargo.toml" ] || curl -fsSL \
    'https://codeload.github.com/magnitudedev/magnitude/tar.gz/refs/tags/%40magnitudedev%2Fcli%400.3.36' |
    tar xz -C "$dir/src" --strip-components=1
(cd "$dir/src/inference" && CARGO_HOME=$dir/cargo-home RUSTUP_TOOLCHAIN=stable cargo fetch --locked)
"$root/scripts/capped.sh" bwrap --ro-bind / / --tmpfs /home --tmpfs /run/user --tmpfs /tmp --dev /dev --proc /proc \
    --ro-bind "$rust" "$rust" --bind "$dir" "$dir" --setenv HOME "$dir" --setenv CARGO_HOME "$dir/cargo-home" \
    --setenv PATH "$rust/bin:/usr/bin:/bin" --setenv CARGO_TARGET_DIR "$dir/build" --unsetenv RUSTUP_TOOLCHAIN \
    --setenv CC /usr/bin/gcc-13 --setenv CXX /usr/bin/g++-13 \
    --setenv CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER /usr/bin/g++-13 \
    --unshare-net --unshare-pid --die-with-parent --chdir "$dir/src/inference" \
    cargo build --release --locked --offline -j 6 -p magnitude-engine-cli
mkdir -p "$dir/target/release"
mv "$dir/build/release/magnitude-engine" "$dir/target/release/"
rm -rf "$dir/build" "$dir/cargo-home"
