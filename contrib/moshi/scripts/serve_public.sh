#!/bin/bash
# serve_public.sh <tag> [sessions] -- serve PersonaPlex on the PUBLIC SDK 2.34 DLAMI vLLM-Omni venv (no Docker, no
# internal image). Starts the server with the published record config, pins the orchestrator loop to its own physical
# core, and (if a session count is given) runs rel_client against it. Reads the model from HF (gated).
set -u
TAG=$1; N=${2:-}
V=${VENV:-/opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_32_0_0_3_0}
MR=$(cd "$(dirname "$0")/.." && pwd)   # the repo's contrib/moshi dir
R=$HOME/runs/$TAG; mkdir -p $R
[ -f $V/bin/activate ] && source $V/bin/activate
export MOSHI_OMNI032=1 NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/neuron_moshi}
# ---- record config (publishable: everything runs on the public venv with the vendored patches) ----
B=${B:-96}; BK=${BUCKETS:-96,100,104}; PORT=${PORT:-8000}
export MOSHI_B=$B MOSHI_TP0=4 MOSHI_DEV0=0,1,2,3 MOSHI_DEV1=0 MOSHI_CONTEXT=1500 MOSHI_KV_SLOTS=1536 MOSHI_CTX_BUCKETS=768 MOSHI_BUCKETS=$BK
# KV=fp8 (default, record config) or KV=bf16 (BF16 KV cache: fewer sessions, slightly better accuracy)
if [ "${KV:-fp8}" = bf16 ]; then KVF="MOSHI_FP8_KV=0 MOSHI_FP8_PACKED=0"; else KVF="MOSHI_FP8_KV=1 MOSHI_FP8_PACKED=1"; fi
export $KVF MOSHI_KV_BLOCK=12 MOSHI_DEP_NKI_MINB=1 MOSHI_DEP_FUSED=1 MOSHI_ENC_SHARD=1
# the fused depformer split across the two physical cores of each LNC2 logical core (kernels/depformer_fused_lnc2.py):
# ~1 ms off the device LM step, which lifts the real-time session ceiling by a bucket. Bitwise-equal output. Set
# MOSHI_DEP_FUSED_SPLIT=0 to fall back to the unsplit fused kernel.
export MOSHI_DEP_FUSED_SPLIT=${MOSHI_DEP_FUSED_SPLIT:-1}
export MOSHI_DEP_STEPS=16 MOSHI_DEP_RUN=8 MOSHI_DEP_SHARD=1 MOSHI_MLP_XW=1 MOSHI_NC_COUNT=4
export MOSHI_EMB_INPUTS=1 MOSHI_PP_PREFILL=1 MOSHI_S0_DECODE=1 MOSHI_SINGLE_STAGE=1
export MOSHI_DEFER_DEC=${MOSHI_DEFER_DEC:-1} MOSHI_DEC_PAD_BUCKETS=$BK
export MOSHI_FRAMESYNC=1 MOSHI_FS_PERIOD_MS=60 MOSHI_COMPACT_SO=1 MOSHI_GC_FREEZE=1 MOSHI_PCM_PACK=1 MOSHI_RAW_PCM=1
export MOSHI_MM_PACK=1 MOSHI_CONS_FIX=1 MOSHI_MARKS_FIX=1 MOSHI_SNAP_FIX=1 MOSHI_MARK_COALESCE=1 MOSHI_STAGE_EVENTS_CAP=64
export MOSHI_PCM_FAST=1 MOSHI_API_TORCH_THREADS=4 MOSHI_WS_NO_DEFLATE=1 MOSHI_FAST_APPEND=1 MOSHI_WORKER_THREADS=1 MOSHI_GC_FULL=0
export NKILIB_VA_BATCH=${NKILIB_VA_BATCH:-1}
# The worker/stage processes are spawned with a scrubbed env; drop the MOSHI_*/NKILIB_* config to a file the plugin
# loads in every process (see moshi_neuron/plugin.py).
env | grep -E "^(MOSHI_|NKILIB_|NEURON_LOGICAL_NC_CONFIG=)" > "$HOME/.moshi_env"
cd $MR
SUDO=sudo; [ "$(id -u)" = 0 ] && SUDO=""
# resolve the gated model to a local snapshot so the worker finds voices.tgz / the checkpoint
MODEL=${MODEL:-$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('nvidia/personaplex-7b-v1'))" 2>/dev/null | tail -1)}
[ -d "$MODEL" ] || { echo "MODEL_NOT_RESOLVED"; exit 1; }
python -m moshi_neuron.serving.make_deploy $R/deploy.yaml > $R/deploy.log 2>&1 || { echo NODEPLOY; tail -5 $R/deploy.log; exit 1; }
ALL=${ALL_CPUS:-0-11}; REST=${REST_CPUS:-2,3,4,5,8,9,10,11}
nohup setsid taskset -c $ALL python -m moshi_neuron.serving.serve_launcher serve "$MODEL" \
  --deploy-config $R/deploy.yaml --port $PORT --omni --init-timeout 21600 --stage-init-timeout 21600 \
  --duplex-engine-backend-as-process > $R/serve.log 2>&1 &
for i in $(seq 1 1400); do grep -q "Application startup complete" $R/serve.log 2>/dev/null && break
  grep -qiE "initialization failed|Traceback" $R/serve.log 2>/dev/null && { sleep 10; break; }; sleep 10; done
grep -q "Application startup complete" $R/serve.log || { echo NOSTART; grep -iE "error|traceback" $R/serve.log | head -20; exit 1; }
 echo "$TAG up"
 # pin: API on CPU 0, orchestrator process on CPU 6, its busiest (event-loop) thread alone on CPU 1
 AP=$(pgrep -f "serve_launcher serve.*--port $PORT" | while read p; do [ "$(cat /proc/$p/comm)" = python ] && echo $p; done | head -1)
 $SUDO taskset -a -p -c 0 $AP >/dev/null 2>&1
 # MOSHI_PIN_PERCORE=1 (default): give each of the 4 TP workers its own physical core (vCPU n and its SMT sibling n+6)
 # instead of a shared 8-vCPU set. On trn2.3xlarge (6 cores / 12 vCPUs) the 4 workers otherwise contend for the same
 # cores and the per-frame host cycle stalls; dedicating one core per worker removes the contention and is what makes
 # the ceiling real-time (measured: p50 ~65 ms pinned vs ~1200 ms shared at the same session count).
 if [ "${MOSHI_PIN_PERCORE:-1}" = 1 ]; then
   # workers -> cores 2,3,4,5 (+siblings 8,9,10,11); the stage engine core shares core 5; API=0/6, orchestrator=1/7
   WK_CORES="2,8 3,9 4,10 5,11"; i=0
   for p in $(pgrep -x -f "VLLM::Worker_TP" 2>/dev/null || pgrep -f "VLLM::Worker_TP"); do
     set -- $WK_CORES; eval c=\${$((i % 4 + 1))}
     $SUDO taskset -a -p -c $c $p >/dev/null 2>&1; i=$((i + 1))
   done
   for p in $(pgrep -f "VLLM::StageEngi|resource_tracker"); do $SUDO taskset -a -p -c 5,11 $p >/dev/null 2>&1; done
 else
   for p in $(pgrep -f "VLLM::|resource_tracker"); do $SUDO taskset -a -p -c $REST $p >/dev/null 2>&1; done
 fi
for p in $(pgrep -P $AP); do
  if ! grep -q "VLLM::" /proc/$p/comm 2>/dev/null && tr '\0' ' ' < /proc/$p/cmdline | grep -q spawn; then
    for t in $(ls /proc/$p/task); do $SUDO taskset -p -c 6 $t >/dev/null 2>&1; done
    ( sleep 90; best=$(for t in $(ls /proc/$p/task); do echo "$(awk '{print $14+$15}' /proc/$p/task/$t/stat 2>/dev/null) $t"; done | sort -nr | head -1 | cut -d' ' -f2)
      $SUDO taskset -p -c 1 $best >/dev/null 2>&1 ) &
  fi
done
echo "$TAG pinned"
[ -z "$N" ] && { echo "server only ($TAG)"; exit 0; }
PERSONA="You work at Jerusalem Shakshuka, a restaurant. Take the customer's order and answer questions about the menu."
taskset -c $REST python -m moshi_neuron.serving.rel_client --wav ${WAV:-$HOME/q240.wav} --slots $N \
  --session-s ${SESSION_S:-240} --max-sessions ${MAX_SESSIONS:-1} --duration-s ${DURATION_S:-240} --stagger-s 1 \
  --voice NATM1.pt --instructions "$PERSONA" --out $R/cl > $R/client.log 2>&1
python $MR/scripts/rel_analyze.py $R --window-s 900 2>&1 | sed -n '1,4p'
echo "REL_DONE_$TAG"
