#!/bin/bash
# install.sh -- set up the Moshi / PersonaPlex vLLM-Omni Neuron plugin on the public AWS SDK 2.34 DLAMI.
# Run once per instance (idempotent). Must be run from the repo's contrib/moshi directory.
set -eu
V=${VENV:-/opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_32_0_0_3_0}
[ -x "$V/bin/python" ] || V=$(python3 -c "import sys; print(sys.prefix)")
SP=$("$V/bin/python" -c "import site; print(site.getsitepackages()[0])")
SUDO=""; [ -w "$SP" ] || SUDO="sudo"
echo "   (site-packages $SP, sudo=${SUDO:-none})"
HERE=$(cd "$(dirname "$0")" && pwd)

echo "== 1/4 pip install the plugin (entry point + package)"
$SUDO "$V/bin/pip" install -e "$HERE" --no-deps -q

echo "== 2/4 install the bootstrap .pth (registers the pipeline in every process, incl. the spawned engine child)"
$SUDO cp "$HERE/moshi_neuron/moshi_neuron_bootstrap.pth" "$SP/moshi_neuron_bootstrap.pth"

echo "== 3/4 apply the vendored vLLM-Omni perf patch (upstream duplex CPU PRs not yet in 0.32.0.0.3.0)"
if ! grep -q "encode_audio: bool = True" "$SP/vllm_omni/engine/duplex/commands.py"; then
  $SUDO patch -p1 -d "$SP" < "$HERE/patches/vllm_omni_032_perf.patch"
else echo "   (already applied)"; fi

echo "== 4/4 apply the vendored nkilib attention patch (NKILIB_VA_BATCH; pending upstream nkilib CR)"
if ! grep -q "NKILIB_VA_BATCH" "$SP/nkilib/core/attention/attention_tkg.py"; then
  $SUDO patch -p1 -d "$SP" < "$HERE/patches/nkilib08_attention_tkg_va_batch.patch"
else echo "   (already applied)"; fi

echo "== done. Activate the venv and serve:  source $V/bin/activate"
