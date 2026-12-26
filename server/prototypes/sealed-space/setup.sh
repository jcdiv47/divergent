#!/bin/bash
# setup.sh <work folder>: a copy of divergent-host with the prototype patched in, built twice (plain SQLite and SQLCipher).
# Needs Rust, a C compiler, Bun, `bun install` run in core/, and on Linux OpenSSL's headers. Changes nothing here.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); [ $# = 1 ] || { echo "usage: setup.sh <work folder>"; exit 2; }
mkdir -p "$1"; work=$(cd "$1" && pwd); [ ! -e "$work/host" ] || { echo "$work/host exists: name a new folder"; exit 2; }
mkdir "$work/host"
cp -R "$here/../../divergent-host/"{Cargo.toml,build.rs,bytecode.rs,src,assets} "$work/host/"
cp "$here/../../Cargo.lock" "$work/Cargo.lock"
patch -s -d "$work/host" -p1 < "$here/host.patch"
cp "$here/sealed.rs" "$work/host/src/"; mkdir "$work/host/src/bin"; cp "$here"/bin/*.rs "$work/host/src/bin/"
cp "$here"/{kill.sh,keep.sh,compare.sh,idle.py} "$work/"
printf '[workspace]\nresolver = "3"\nmembers = ["host"]\n[profile.release.build-override]\nstrip = "none"\n' > "$work/Cargo.toml"
bun "$here/js/build.ts" "$work"
cd "$work"
take() { for b in probe keeper dbbench; do cp -f "$(find -L target/release -maxdepth 1 -name $b)" "$b-$1"; done; }
cargo build --release --bins && take plain
cargo build --release --bins --features divergent-host/sqlcipher && take cipher
echo "ready in $work"
