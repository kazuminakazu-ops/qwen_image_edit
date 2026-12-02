# PATCH NOTES — LoRA support for qwen_image_edit worker

Fork of wlsdml1114/qwen_image_edit with one change: jobs may carry an optional
`loras` array so the RunPod generation app can apply user LoRAs to Qwen image
generation / editing.

## Input

```json
"loras": [
  { "url": "hf:owner/repo/path/file.safetensors", "strength": 0.8 },
  { "url": "https://.../file.safetensors", "strength": 1.0 }
]
```

- Max 3 entries. `strength` defaults to 1.0.
- `hf:` URLs expand to `https://huggingface.co/<owner>/<repo>/resolve/main/<path>`.
- Files are downloaded with wget into `/ComfyUI/models/loras`
  (the folder where the Dockerfile places the baked-in Lightning LoRA, and the
  folder `LoraLoaderModelOnly` resolves `lora_name` against). An existing
  non-empty file with the same basename is reused (worker-lifetime cache, same
  approach as the Wan worker). Gated HF repos fail anonymously and return
  `{"error": ...}` naming the URL.
- Known limitation (same as the Wan worker): two different LoRAs sharing a
  basename share one cache file.

## Injection

The workflow model chain in all three workflows (1/2/3 images) is identical:
UNETLoader(37) → LoraLoaderModelOnly(89, Lightning 4-step) →
ModelSamplingAuraFlow(66). `inject_loras()` inserts additional
`LoraLoaderModelOnly` nodes (ids 900–902) in series after node 89 and repoints
node 66 at the last one. User LoRAs therefore stack on top of the Lightning
distill LoRA; strengths may interact.

With no `loras` input the workflow is passed through completely unchanged.

## Test

`test_inject.py` extracts `inject_loras` via AST (handler.py has import-time
side effects: CUDA check + serverless start) and verifies, for all three
workflow JSONs: the injected chain (66 ← 901 ← 900 ← 89 ← 37), node fields,
input-dict purity, and the empty-list no-op.
