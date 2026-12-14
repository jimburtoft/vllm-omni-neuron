#!/bin/bash
# res_sampler.sh <out file> <pid-pattern-file or ""> [interval_s=60]
# Every interval: for each server process (descendants of the serve_launcher, plus the client), log
#   epoch pid comm rss_kb fds threads; and the Neuron device memory in use (neuron-top/neuron-monitor JSON once).
OUT=$1; IV=${3:-60}
: > $OUT
NM=$(command -v neuron-monitor)
while true; do
  T=$(date +%s)
  ROOT=$(pgrep -f "moshi_neuron.serving.serve_launcher serve" | head -1)
  ALL="$ROOT"; FR="$ROOT"
  for d in 1 2 3 4 5 6; do NX=""; for c in $FR; do NX="$NX $(pgrep -P $c | tr '\n' ' ')"; done; ALL="$ALL $NX"; FR="$NX"; done
  ALL="$ALL $(pgrep -f 'rel_client|duplex_client' | tr '\n' ' ')"
  for p in $ALL; do
    [ -d /proc/$p ] || continue
    rss=$(awk '/VmRSS/ {print $2}' /proc/$p/status 2>/dev/null)
    th=$(awk '/Threads/ {print $2}' /proc/$p/status 2>/dev/null)
    fd=$(sudo ls /proc/$p/fd 2>/dev/null | wc -l)
    echo "$T P $p $(cat /proc/$p/comm 2>/dev/null | tr ' ' '_') ${rss:-0} $fd ${th:-0}" >> $OUT
  done
  if [ -n "$NM" ]; then
    # one neuron-monitor sample: device memory used per NeuronCore (bytes)
    timeout 8 $NM -c <(echo '{"period":"1s","neuron_runtimes":[{"tag_filter":".*","metrics":[{"type":"memory_used"}]}],"system_metrics":[{"type":"memory_info"}]}') 2>/dev/null \
      | head -1 | python3 -c "
import sys, json
try:
    d = json.loads(sys.stdin.readline())
except Exception:
    sys.exit()
tot = 0
for rt in d.get('neuron_runtime_data', []):
    m = rt.get('report', {}).get('memory_used', {}).get('neuron_runtime_used_bytes', {})
    tot += int(m.get('neuron_device', 0) or 0)
mi = d.get('system_data', {}).get('memory_info', {})
print('$T D', tot, mi.get('memory_used_bytes', 0), mi.get('swap_used_bytes', 0))
" >> $OUT
  fi
  sleep $IV
done
