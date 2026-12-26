# The tunnel on Android

Go builds no static archive for Android (`-buildmode=c-archive not supported on android/arm64`), so tailcat has to be a shared library there. NSH packages only its own `libnsh.so`, but takes the native code inside an `.aar` that `libraries` names. `app.patch` links the shared library and turns the iPhone's tunnel client on for Android.

It builds, links and is packaged. It has never run on a phone or an emulator: loading, connecting and battery use are untested.

```sh
export ANDROID_HOME=… JAVA_HOME=…                 # as in DEVELOPMENT.md
server/prototypes/android-tunnel/build.sh /tmp/divergent-android     # libtailcat.so and tailcat.aar
# Then in a copy of the repository, never this checkout:
git apply server/prototypes/android-tunnel/app.patch
cp /tmp/divergent-android/tailcat.aar ext/divergent-native/android/
ANDROID_TAILCAT=/tmp/divergent-android nsh package --target android --abi arm64-v8a --id dev.divergent.app.qa --name "Divergent QA"
```
