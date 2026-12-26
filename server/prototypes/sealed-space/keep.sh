#!/bin/bash
# keep.sh <keeper> <probe> <new folder>: a device unlocks the space once; the space is killed, the keeper is replaced by
# the program on disk, and the space is killed again. On Linux it also shows that nobody of the same account can read the
# keeper.
cd "$(dirname "$0")"; d=$3; log=$d.log
SILENT=600 $1 $2 $d kept probe.js '{}' '{"op":"files"}' kill:999999 > $d.out 2> $log & k=$!
sleep 3; space() { pgrep -P $k; }
[ -n "$(space)" ] || { cat $log; exit 1; }
echo "keeper $k, space $(space)"; kill -9 $(space); sleep 1.5
kill -HUP $k; sleep 0.5; s=$(space); kill -9 $s; sleep 1.5
if [ -d /proc/$k ]; then grep -E "VmRSS|VmLck|VmSwap" /proc/$k/status | tr '\n' ' '; echo; cat /proc/$k/environ 2>&1 | head -c 80; echo; head -c1 /proc/$k/mem 2>&1; else ps -o rss=,time= -p $k; fi
grep -vE "step|LOG" $log; grep -c '"op":"files"' $d.out
kill $(space); kill $k; 
