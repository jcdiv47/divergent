#!/bin/bash
# build.sh <new folder>: what the scripts here run: the probe, the test bundles of the core, and the server.
# Needs Rust, a C compiler, OpenSSL's headers on Linux, and Bun with `bun install` run in core/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); [ $# = 1 ] || { echo "usage: build.sh <new folder>"; exit 2; }
mkdir -p "$1"; work=$(cd "$1" && pwd)
bun "$here/js/build.ts" "$work"
cd "$here/.."
built() { python3 -I -c 'import json,sys; print([m["executable"] for m in map(json.loads,sys.stdin) if m.get("executable")][-1])'; }
cp "$(cargo build --release -p divergent-host --features sealed --example probe --message-format=json | built)" "$work/probe"
cp "$(cargo build --release -p divergent-server --message-format=json | built)" "$work/divergent-server"
cp "$here"/{compare.sh,kill.sh,idle.py} "$work/"
echo "ready in $work"
