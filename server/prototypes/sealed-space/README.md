# A sealed space

The real agent core on `divergent-host`, with everything at rest encrypted beneath it, and the keeper that holds the key. The core is unchanged: `host.patch` touches only the bindings (`sqlite.rs`, `vault.rs`), and `sealed.rs` does the work. Pi's scripted model stands in for a provider, so no key is needed.

```sh
(cd core && bun install --frozen-lockfile)
server/prototypes/sealed-space/setup.sh /tmp/divergent-sealed    # Rust, a C compiler, Bun; on Linux OpenSSL's headers
cd /tmp/divergent-sealed
./probe-cipher c sealed storage.js '{}' '{"op":"conformance"}'   # Pi Durable's storage suite on SQLCipher
./compare.sh                                                     # the same vault work, plain and sealed
./kill.sh ./probe-cipher sealed k                                # SIGKILL in the middle of an answer
./keep.sh ./keeper-cipher ./probe-cipher keep                    # the keeper
# Speed, one after the other on a quiet machine:
./probe-plain bp plain storage.js '{}' '{"op":"bench","ms":150}'; ./probe-cipher bs sealed storage.js '{}' '{"op":"bench","ms":150}'
./probe-plain tp plain probe.js '{}' '{"op":"turns","n":600}' '{"op":"search","n":15}'
./probe-cipher ts sealed probe.js '{}' '{"op":"turns","n":600}' '{"op":"search","n":15}'
./dbbench-plain tp/tenant/store/runtime.sqlite -; ./dbbench-cipher ts/tenant/store/runtime.sqlite key
# Memory and idle work of real servers (cargo build --release -p divergent-server, in server/):
python3 idle.py <divergent-server> /tmp/divergent-idle tp/tenant
```

## What a shipped version must do differently

- **Wrap the runtime store's key.** Here it is derived from the space key, so replacing the space key would mean encrypting the whole store again. The spec wants random keys, wrapped: only the wrapping changes then.
- **Protect the space process too.** The keeper locks its page and forbids tracing and core dumps. The space process has the key as well, and here it does none of that.
- **Remove a bot's folder.** `vaultTrash` still works on the plain folder, and a server has no Trash.
- **Seal the rest.** Keys (`FileStore`), `approved-*.json` and the other small JSON files in the data folder are still plain.
- **Export and backup** have to go through the sealed files: `backup.rs` reads the plain vault.
- **Flush the folder** after a rename, so that a power cut can't lose the newest file. Only killing the process was tested, never cutting the power.
- **Keep the key out of arguments and logs.** SQLCipher takes it as SQL text (`PRAGMA key`), which has to be wiped.

The keeper speaks over a socket pair the space inherits as descriptor 3, so there is no path anyone else could connect to. `SIGHUP` replaces it by the program on disk. Under systemd, the keeper is the unit's main process and the space its child.
