#!/bin/bash
# compare.sh: the same notes, files, datasets and queries on plain files and in a sealed space, then again after reopening.
cd "$(dirname "$0")"; d=$(mktemp -d ./compare.XXXXXX)
for k in plain sealed; do
 (SILENT=25 ./probe $d/$k $k probe.js '{}' '{"op":"files"}' > $d/$k.1 2> $d/$k.err; SILENT=25 ./probe $d/$k $k probe.js '{}' '{"op":"look"}' > $d/$k.2 2>> $d/$k.err) & done; wait
python3 -I - $d <<'PY'
import json,sys
v=[json.loads(open(f"{sys.argv[1]}/{f}").readline()) for f in("plain.1","sealed.1","plain.2","sealed.2")]
if any("value" not in x for x in v): sys.exit(json.dumps(v)[:2000])
v=[x["value"] for x in v]
for k in v[0]: print(f"{k:10}", "same" if all(x[k]==v[0][k] for x in v) else "DIFFERENT")
PY
echo "readable on the sealed disk: $(grep -rlaE 'Trip|window seats|expenses|SQLite format' $d/sealed | wc -l | tr -d ' ') files"
