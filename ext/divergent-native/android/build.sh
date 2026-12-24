#!/bin/sh
# Compiles the app's Java (android/src) into android/alerts.jar, which NSH packages (Cargo.toml's
# [package.metadata.nsh.android]). Run it after changing the Java; the jar comes out the same for the same source.
set -eu
cd "$(dirname "$0")"
: "${ANDROID_HOME:?the Android SDK}" "${JAVA_HOME:?JDK 17}"
classes=$(mktemp -d)
trap 'rm -rf "$classes"' EXIT
"$JAVA_HOME/bin/javac" --release 11 -Xlint:all,-options -classpath "$ANDROID_HOME/platforms/android-35/android.jar" -d "$classes" src/dev/divergent/*.java
"$JAVA_HOME/bin/jar" --create --file alerts.jar --date=2026-01-01T00:00:00Z --no-manifest -C "$classes" .
