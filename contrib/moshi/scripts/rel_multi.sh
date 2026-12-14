#!/bin/bash
# rel_multi.sh <tag> <phase spec> [<phase spec> ...]
# One server (record config, env as rel_run.sh), then client phases run one after another against it.
# Phase spec: "name|rel_client args" e.g. "b1|--slots 1 --session-s 20 --max-sessions 1 --offset0 --save-every-n 1"
TAG=$1; shift
A0=${PIN_API:-0,6}; B0=${PIN_ORCH:-1,7}; REST=${PIN_REST:-2,3,4,5,8,9,10,11}; ALL=0-11
export OMNI_OVERLAY=$HOME/ov GIL_PROFILE=0 STACK=032 DEVN=0 PORT=8000 MOSHI_ROOT=${MOSHI_ROOT:-$HOME/moshi} INIT_TIMEOUT=21600 CTX_BUCKETS=768
BB=${B:-104}; BK=${BUCKETS:-96,100,104}
BASE_ENV="NKILIB_VA_BATCH=1 MOSHI_DEC_PAD_BUCKETS=$BK MOSHI_DEFER_DEC=1 MOSHI_SINGLE_STAGE=1 MOSHI_DEP_NKI_MINB=1 MOSHI_DEP_FUSED=1 MOSHI_KV_BLOCK=12"
OPTS="MOSHI_MM_PACK=1 MOSHI_COMPACT_SO=1 MOSHI_PCM_PACK=1 MOSHI_GC_FREEZE=1 MOSHI_RAW_PCM=1 ${EXTRA_OPTS:-}"
R=$HOME/runs/$TAG; mkdir -p $R
B=$BB BUCKETS=$BK EXTRA_ENV="$BASE_ENV $OPTS" EXTRA_SERVE="--duplex-engine-backend-as-process" \
  PIN_API=$A0 PIN_ORCH=$B0 PIN_REST=$REST SERVER_CPUS=$ALL bash ~/pp_run.sh $TAG "" > $R/start.log 2>&1
grep -q " up (" $R/start.log || { echo "SERVER_FAILED"; tail -20 $R/start.log; exit 1; }
bash ~/res_sampler.sh $R/res.txt "" ${RES_IV:-60} & RS=$!
source /opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_29_0_0_2_0/bin/activate 2>/dev/null
PERSONA="You work at Jerusalem Shakshuka, a restaurant. Take the customer's order and answer questions about the menu."
cd ${MOSHI_ROOT:-$HOME/moshi}
for spec in "$@"; do
  name=${spec%%|*}; args=${spec#*|}
  echo "[phase $name] $(date -u +%T) $args" >> $R/phases.txt
  PYTHONPATH=${MOSHI_ROOT:-$HOME/moshi} taskset -c $REST python -m moshi_neuron.serving.rel_client --wav ${WAV:-$HOME/q240.wav} \
    --voice ${VOICE:-NATM1.pt} --instructions "${INSTR:-$PERSONA}" --out $R/$name $args > $R/client_$name.log 2>&1
  echo "[phase $name] done $(date -u +%T) rc=$?" >> $R/phases.txt
done
kill $RS 2>/dev/null
[ "${KEEP_SERVER:-0}" = "1" ] || sudo docker rm -f $(sudo docker ps -q) >/dev/null 2>&1
sudo chown -R ubuntu $R
echo "MULTI_DONE_$TAG"
