#!/bin/bash
# compare.sh: the same notes, files, datasets and queries on a plain and a sealed space, then again after reopening.
cd "$(dirname "$0")"; d=$(mktemp -d ./compare.XXXXXX)
for k in plain sealed; do b=./probe-plain; [ $k = sealed ] && b=./probe-cipher
 (SILENT=25 $b $d/$k $k probe.js '{}' '{"op":"files"}' > $d/$k.1 2> $d/$k.err; SILENT=25 $b $d/$k $k probe.js '{}' '{"op":"look"}' > $d/$k.2 2>> $d/$k.err) & done; wait
python3 -I - $d <<'PY'
import json,sys
v=[json.loads(open(f"{sys.argv[1]}/{f}").readline()) for f in("plain.1","sealed.1","plain.2","sealed.2")]
if any("value" not in x for x in v): sys.exit(json.dumps(v)[:2000])
v=[x["value"] for x in v]
for k in v[0]:
    # The last guard names a function only SQLCipher has: both refuse it, in other words.
    w=[x[k][:-1] if k=="guards" else x[k] for x in v]
    print(f"{k:10}", "same" if all(x==w[0] for x in w) else "DIFFERENT")
PY
echo "readable on the sealed disk: $(grep -rlaE 'Trip|window seats|expenses|SQLite format' $d/sealed | grep -v old-plain | wc -l | tr -d ' ') files"
