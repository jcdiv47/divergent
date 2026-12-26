#!/bin/bash
# kill.sh <probe> <plain|sealed> <folder>: SIGKILL after 1, 2, 5, 12 and 25 partial answers; each time the store reopens
# and the run finishes by itself.
cd "$(dirname "$0")"; mkdir -p "$3"
one() { d=$3/$2-$4
 SILENT=20 $1 $d $2 probe.js '{"tps":200}' '{"op":"turns","n":1}' '{"op":"slow","words":300}' kill:$4 > $d.1 2> $d.e1
 SILENT=20 $1 $d $2 probe.js '{"tps":2000}' '{"op":"settle"}' > $d.2 2> $d.e2
 echo "$2: $(grep -o 'killed after.*' $d.e1); reopened: $(python3 -I -c "
import json,sys
v=json.loads(open(sys.argv[1]).readline())['value']; a=[x for x in v if x[0]=='answer']; print('one whole answer to each message' if v[-1][0]=='answer' and len(a)*2>=len(v) and all(x[1]>1000 for x in a) else v)" $d.2)"; }
for n in 1 2 5 12 25; do one "$1" "$2" "$3" $n 2>/dev/null & done; wait
