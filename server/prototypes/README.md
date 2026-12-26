# Prototypes

Experiments the server's design was tested with. Nothing here is in a build, a release or CI, and nothing shipped may depend on it: take the idea or the code into `server/`, with tests, and delete the prototype once it is there.

| Folder | What it shows |
| --- | --- |
| [sealed-space](sealed-space/README.md) | A space encrypted beneath the unchanged agent core (SQLCipher and one sealed file per vault file), the keeper, and the scripts that measure both |
| [android-tunnel](android-tunnel/README.md) | tailcat built for arm64 Android, linked and packaged into the app |
