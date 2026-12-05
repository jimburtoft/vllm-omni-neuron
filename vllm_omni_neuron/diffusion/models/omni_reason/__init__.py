# SPDX-License-Identifier: Apache-2.0
"""Neuron implementation of the Omni-Reason-1 video-to-video pipeline."""

from .pipeline_omni_reason import (
    PIPELINE_REGISTRY,
    NeuronOmniReasonPipeline,
    get_omni_reason_post_process_func,
)

def _register_serving_metadata() -> None:
    """Serving metadata (vLLM-Omni keeps it in static tables keyed by pipeline class name).

    * mixed references: ``input_references`` uploads keep videos as files and images as images
      (the reference media loader needs the original container to resample to 24 fps);
    * reference-image size: the pipeline resizes and crops references itself (the reference
      center crop), so the server must not pre-resize them.
    """
    try:
        from vllm_omni.diffusion import model_metadata as mm
        from vllm_omni.model_extras import registry as extras

        mm._DIFFUSION_MODEL_METADATA.setdefault("OmniReasonPipeline", mm.DiffusionModelMetadata(
            supports_multimodal_inputs=True, supports_mixed_reference_inputs=True, final_output_type="video"))
        extras._EXTRA_SPECS.setdefault("OmniReasonPipeline", {
            "reference_image_size_resolver": extras._always_preserve_reference_image_size})
    except (ImportError, AttributeError):  # older / newer vLLM-Omni layouts
        pass


_register_serving_metadata()

__all__ = ["PIPELINE_REGISTRY", "NeuronOmniReasonPipeline", "get_omni_reason_post_process_func"]
