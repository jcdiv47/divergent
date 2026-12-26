#!/bin/bash
# build.sh <new folder>: libtailcat.so for arm64 Android 8 and later, and the .aar NSH packages it from.
set -euo pipefail
[ $# = 1 ] || { echo "usage: build.sh <new folder>"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$1"; out=$(cd "$1" && pwd)
module="$here/../../../ext/divergent-native/tailcat"
ndk=$(ls -d "$ANDROID_HOME"/ndk/* | tail -1); clang=$(ls "$ndk"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android26-clang)
go -C "$module" mod download github.com/tailscale/tailcat
tags=$(cat "$(go -C "$module" list -m -f '{{.Dir}}' github.com/tailscale/tailcat)/build-tags.txt")
# Pages of 16 KB: newer phones load nothing else.
CGO_ENABLED=1 GOOS=android GOARCH=arm64 CC="$clang" go -C "$module" build -trimpath -buildmode=c-shared -tags "$tags" \
  -ldflags "-s -w -extldflags '-Wl,-soname,libtailcat.so -Wl,-z,max-page-size=16384'" -o "$out/libtailcat.so" github.com/tailscale/tailcat/cmd/libtailcat
mkdir -p "$out/aar/jni/arm64-v8a"; cp "$out/libtailcat.so" "$out/aar/jni/arm64-v8a/"; cd "$out/aar"
echo '<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="dev.divergent.tailcat"><uses-sdk android:minSdkVersion="26"/></manifest>' > AndroidManifest.xml
printf 'Manifest-Version: 1.0\n\n' > manifest.txt; "$JAVA_HOME/bin/jar" cfm classes.jar manifest.txt; : > R.txt
zip -qr "$out/tailcat.aar" AndroidManifest.xml classes.jar R.txt jni
