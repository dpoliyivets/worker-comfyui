# ComfyUI worker (Pony base) + Attention-Couple (ComfyUI-ppm) — SMOKE branch.
#
# Mirrors the production base image-gen endpoint (worker-comfyui 5.5.1, commit d29f0bc, built
# 2025-11-10) but additively adds the pamparamm/ComfyUI-ppm node so the AttentionCouplePPM
# class_type is available for §37 Smoke C (regional prompting).
#
# Models are NOT baked — they load from the attached network volume (5k8e4cnkpv) at
# /runpod-volume, exactly like the production endpoint.
#
# Node pin rationale (>=90% confidence):
#   ComfyUI-ppm HEAD imports comfy.model_base.Anima / CosmosPredict2 (added to ComfyUI on
#   2026-01-21) and uses the v3 comfy_api.latest schema (ppm migrated 2025-12-15). The 5.5.1
#   base ships the 2025-11-10 ComfyUI, which predates BOTH — so HEAD would fail to import and
#   the node would never register. Commit 8c9dd41 (2025-09-28) is the last ppm revision that
#   registers AttentionCouplePPM via the classic NODE_CLASS_MAPPINGS (v1) API and imports only
#   stable old symbols (comfy.model_management, comfy.comfy_types.node_typing,
#   comfy.model_patcher) — fully compatible with the 5.5.1 base.

FROM runpod/worker-comfyui:5.5.1-base

# Install the Attention-Couple node additively, pinned to a 5.5.1-compatible commit.
# Pure-Python node: its only runtime dep (torch) is already provided by the ComfyUI base.
ARG PPM_COMMIT=8c9dd41
RUN cd /comfyui/custom_nodes \
    && git clone https://github.com/pamparamm/ComfyUI-ppm.git \
    && cd ComfyUI-ppm \
    && git checkout ${PPM_COMMIT}
