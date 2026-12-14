#!/bin/bash
# rel_run.sh <tag> -- start the record-config server (B=104, buckets 96/100/104), the resource sampler and rel_client.
# Env: SLOTS, DURATION_S, SESSION_S (0 = random MIN_S..MAX_S), P_ABORT, P_IDLE, GAP_S, SAVE_N, SEED, B, BUCKETS,
#      EXTRA_OPTS (added to the record config env), KEEP_SERVER=1 (leave the server up after the client).
TAG=$1
A0=${PIN_API:-0,6}; B0=${PIN_ORCH:-1,7}; REST=${PIN_REST:-2,3,4,5,8,9,10,11}; ALL=0-11
export OMNI_OVERLAY=$HOME/ov GIL_PROFILE=0 STACK=032 DEVN=0 PORT=8000 MOSHI_ROOT=${MOSHI_ROOT:-$HOME/moshi} INIT_TIMEOUT=21600 CTX_BUCKETS=768
BB=${B:-104}; BK=${BUCKETS:-96,100,104}
BASE_ENV="NKILIB_VA_BATCH=1 MOSHI_DEC_PAD_BUCKETS=$BK MOSHI_DEFER_DEC=1 MOSHI_SINGLE_STAGE=1 MOSHI_DEP_NKI_MINB=1 MOSHI_DEP_FUSED=1 MOSHI_KV_BLOCK=12"
OPTS="MOSHI_MM_PACK=1 MOSHI_COMPACT_SO=1 MOSHI_PCM_PACK=1 MOSHI_GC_FREEZE=1 MOSHI_RAW_PCM=1 ${EXTRA_OPTS:-}"
R=$HOME/runs/$TAG; mkdir -p $R
# server only: pp_run with WARM=0 and an empty session list starts the server and returns after pinning
B=$BB BUCKETS=$BK EXTRA_ENV="$BASE_ENV $OPTS" EXTRA_SERVE="--duplex-engine-backend-as-process" \
  PIN_API=$A0 PIN_ORCH=$B0 PIN_REST=$REST SERVER_CPUS=$ALL bash ~/pp_run.sh $TAG "" > $R/start.log 2>&1
grep -q " up (" $R/start.log || { echo "SERVER_FAILED"; tail -20 $R/start.log; exit 1; }
bash ~/res_sampler.sh $R/res.txt "" ${RES_IV:-60} & RS=$!
pidstat -u -t -h 10 > $R/pidstat.log 2>&1 & PSID=$!
# SPY_AT="<s>,<s>": py-spy the orchestrator child for 20 s at each time (seconds after the client starts)
if [ -n "${SPY_AT:-}" ]; then
  OP=$(awk '/pinned orchestrator process/ {print $4}' $R/pin.txt | tail -1)
  ( T0=$(date +%s); for t in ${SPY_AT//,/ }; do
      while [ $(( $(date +%s) - T0 )) -lt $t ]; do sleep 2; done
      sudo ~/py-spy record --pid $OP -d 20 -r 100 -f raw --threads --nonblocking -o $R/spy_orch_$t.txt > /dev/null 2>&1; done ) &
fi
source /opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_29_0_0_2_0/bin/activate 2>/dev/null
CLIENT_PY=${CLIENT_PY:-python}
# client host process: sample its resources too, plus a heartbeat of active sessions
PERSONA="You work at Jerusalem Shakshuka, a restaurant. Take the customer's order and answer questions about the menu."
cd ${MOSHI_ROOT:-$HOME/moshi}
PYTHONPATH=${MOSHI_ROOT:-$HOME/moshi} taskset -c $REST $CLIENT_PY -m moshi_neuron.serving.rel_client --wav ~/q240.wav \
  --slots ${SLOTS:-84} --duration-s ${DURATION_S:-600} --session-s ${SESSION_S:-600} --min-s ${MIN_S:-5} --max-s ${MAX_S:-600} \
  --p-abort ${P_ABORT:-0} --p-idle ${P_IDLE:-0} --gap-s ${GAP_S:-0} --stagger-s ${STAGGER:-1} --save-every-n ${SAVE_N:-0} \
  --seed ${SEED:-0} --max-sessions ${MAX_SESSIONS:-0} ${OFFSET0:+--offset0} --voice ${VOICE:-NATM1.pt} --instructions "$PERSONA" --out $R/cl > $R/client.log 2>&1
kill $RS $PSID 2>/dev/null
cp $R/../$TAG/serve.log $R/serve_snapshot.log 2>/dev/null
if [ "${KEEP_SERVER:-0}" != "1" ]; then sudo docker rm -f $(sudo docker ps -q) >/dev/null 2>&1; fi
sudo chown -R ubuntu $R
echo "REL_DONE_$TAG"
