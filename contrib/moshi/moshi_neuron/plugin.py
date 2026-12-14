"""vLLM / vLLM-Omni general-plugin entry point.

Registered under `vllm_omni.general_plugins` and `vllm.general_plugins` (see pyproject.toml). vLLM's
`load_general_plugins()` runs it once per process -- including the spawned duplex-engine child -- so the
`moshi_neuron` pipeline, the host-side patches, the frame-sync import hook and the GC tuning are all installed before
the deploy config is read. Importing `_hostpatches` runs the same top-level setup the fs_site `sitecustomize` did,
plus it registers the pipeline (via `backports032.apply()`), so no PYTHONPATH/sitecustomize shim is needed.
"""
from __future__ import annotations

import os


def register() -> None:
    # The worker / stage-engine processes are spawned by vLLM with a scrubbed environment, so the MOSHI_* / NKILIB_*
    # config the launcher exported does not reach the processes that build and trace the model. The launcher writes
    # them to $MOSHI_ENV_FILE (default ~/.moshi_env); load them here (every process runs this plugin) with setdefault
    # so an explicitly set var still wins.
    envf = os.environ.get("MOSHI_ENV_FILE") or os.path.expanduser("~/.moshi_env")
    try:
        with open(envf) as _f:
            for line in _f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k, v)
    except FileNotFoundError:
        pass
    if os.environ.get("MOSHI_OMNI032", "0") != "1":
        return
    try:
        from .serving import _hostpatches  # noqa: F401 -- runs the framesync hook, GC tuning and backports032.apply()
    except Exception as e:  # noqa: BLE001 -- never break vLLM startup
        import sys
        sys.stderr.write(f"[moshi_neuron] plugin register failed: {e!r}\n")
