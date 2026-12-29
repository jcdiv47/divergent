# Tests and measurements of a space

The real agent core on `divergent-host`, on plain files as in the app or in a sealed space as on the server, with Pi's scripted model in place of a provider, so no key is needed.

```sh
(cd core && bun install --frozen-lockfile)
server/bench/build.sh ~/.cache/divergent-bench && cd ~/.cache/divergent-bench   # on a real disk: a RAM disk flushes for free
./probe c sealed storage.js '{}' '{"op":"conformance"}'   # Pi Durable's storage suite on SQLCipher
./compare.sh                                              # the same vault work, plain and sealed
./kill.sh sealed k                                        # SIGKILL in the middle of an answer
# Speed, one after the other on a quiet machine (or with sealed in place of plain):
./probe b plain storage.js '{}' '{"op":"bench","ms":150}'
./probe t plain probe.js '{}' '{"op":"turns","n":600}' '{"op":"search","n":15}'
./probe t plain probe.js '{}' '{"op":"profile","n":25}'   # where a turn's time goes, by host call and SQL statement
# Memory and idle work of real servers; the last is a space with many turns (./probe ts sealed …):
python3 idle.py ./divergent-server idle ts/space
```

The scripted messages use a few dozen words, so nearly every message matches a recall search: turns in a long Thread are slower here than with real text.
