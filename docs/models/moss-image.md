# MOSS-Image native text-to-image

**Status: implemented and verified on local INT8 weights.** Native `tela render` supports single-image text-to-image generation for MOSS-Image with explicit `--checkpoint`, `--text-encoder`, `--tokenizer`, and `--vae` paths. Editing, LoRA, ControlNet, non-Euler samplers, and batched CFG execution remain outside this implementation.

## Scope and reference identity

First implement native single-image text-to-image generation. Image references, editing, cached reference KV, layout/control nodes, Spectrum patches and arbitrary ComfyUI graph execution are deferred. Reject LoRA, non-Euler samplers and other unsupported options before weight allocation. Reject references and masks at render entry before request GPU work. Qwen-Image 2.1 and MiniMax-H3-Image generation **and editing** remain the following phase.

| Source | Pin | Role |
| --- | --- | --- |
| Tela | `f606750be9eb8a3dc5a6f14f314ebca2c767b374` | Existing runtime and interfaces |
| Local ComfyUI | `f0c5e28f8d8e083bff003c144175964b94e40eaf` | Observed MOSS inference contract |
| Local Diffusers | Version text `0.42.0`; hashes below | Apache-2.0 Flux2 codec reference, not a MOSS pipeline |
| Local Transformers | `models/qwen3_5/modeling_qwen3_5.py` | Apache-2.0 Qwen3.5 recurrence reference; package/source identity still needs pinning |
| Official MOSS-Image-SFT | [Hugging Face revision `daf706d2e1c7a6369c17b6d1658671aee6db1ebe`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/tree/daf706d2e1c7a6369c17b6d1658671aee6db1ebe) | Apache-2.0 standalone pipeline source and component configs |

All source paths below are relative to their project roots. Revision pins do not exclude working-tree modifications; capture source hashes and dirty status with the numerical reference. No source was imported or executed during inspection.

| Diffusers source | SHA-256 of inspected file |
| --- | --- |
| `models/autoencoders/autoencoder_kl_flux2.py` | `1afe08d76a93e994a453bd9036b57d173516211c2e6b9794ea64f485bea57f57` |
| `pipelines/flux2/pipeline_flux2.py` | `2782c9a4b3271492fed8d47184c43a8e977fffcedb804ffe7e0b7dde81f2afcd` |

No MOSS pipeline was found in the installed Diffusers package. The official `pipeline_moss_image.py` includes a standalone transformer and a nearest-training-grid Euler schedule. That schedule is not the ComfyUI `simple` table selection described below. The local DiT uses a fused ConvRot QKV matrix; the official transformer exposes separate Q, K and V projections. A loader must validate row order and slice matching scales before binding those projections. ComfyUI and the inspected Spectrum plugin are GPL-3.0; do not copy their implementation into Tela. Permissive encoder/codec source licenses do not establish MOSS weights, tokenizer or decoder licenses. Verify the official model inference source and component licenses before implementation; add required attribution to `THIRD_PARTY_NOTICES.txt` if code is incorporated.

## Initial local checkpoint set

Paths are relative to `K:/comfyui/models/`. Sizes are on-disk GiB, not VRAM measurements.

| Role | Candidate | Size | Observed INT8 layout |
| --- | --- | ---: | --- |
| DiT | `diffusion_models/moss/moss_image_sft_int8_convrot.safetensors` | 5.042 | 168 I8 matrices with F32 `[out,1]` scales and explicit group 256 |
| Text | `text_encoders/moss/qwen3.5_9b_int8_convrot.safetensors` | 9.079 | 317 I8 matrices with F32 `[out,1]` scales. Groups 256, 64 and 16 occur 209, 81 and 27 times |
| Decode | `vae/moss/flux2-vae.safetensors` | 0.313 | F32 codec candidate with packed-channel BN statistics |

The 201 quantized matrices under `model.language_model` all use group 256. Eight additional group-256 matrices belong to the LM head or MTP branch. All 81 group-64 and 27 group-16 matrices are in `model.visual`, which text-to-image does not execute. The text-only loader must recognize and skip those unused branches without allocating them; this is not a general guarantee for other checkpoints.

Use explicit `--checkpoint` selection and validate each alternative with the same schema. Never dispatch by fine-tune filename. The [INT8 comparison plan](../specs/krea2.md) applies to both families.

## Encoder contract

MOSS uses Qwen3.5-9B, not Tela's existing dense Qwen3-VL encoder. The observed architecture has hidden width 4096 and 32 layers. Every fourth layer is full attention: eight full-attention layers and 24 gated DeltaNet layers. See ComfyUI `comfy/text_encoders/qwen35.py:162-207`.

Required distinctions:

- Gated DeltaNet has causal depthwise Conv1D state, recurrent matrix state and gated RMS normalization. Full-attention layers use output gating and partial RoPE.
- Preserve the reference FP32 recurrence and decay arithmetic. The installed Apache-2.0 Transformers source provides `torch_recurrent_gated_delta_rule`, `Qwen3_5GatedDeltaNet` and FP32 `A_log` decay computation in `models/qwen3_5/modeling_qwen3_5.py:327,371,518`.
- Derive and validate head counts, head dimensions, Conv1D width, layer types, normalization conventions and tokenizer special IDs from the exact checkpoint/configuration. Do not reinterpret Qwen3.5 weights as Qwen3-VL.
- Inference state belongs to one request/device. Reset recurrent and convolution state before a new prompt or negative prompt. Never share state implicitly between requests or CFG branches.

Default raw text is trimmed and wrapped with a user turn followed by an assistant turn and an open `<think>` block. Already templated input follows a distinct path. See `comfy/text_encoders/moss_image.py:9-13`. This is conditioning text, not a request to generate a reasoning transcript.

The wrapper selects the normalized final encoder state, not Krea's layer stack. `comfy/text_encoders/moss_image.py:16-19` chooses `layer="last"`; `comfy/text_encoders/qwen35.py:191,542-543,883-885` enables final RMSNorm and delegates to the common forward; `comfy/text_encoders/llama.py:1304-1319` returns the normalized state; `comfy/sd1_clip.py:282-285` selects that output as FP32. The `layer_norm_hidden_state=False` flag affects intermediate outputs, not removal of this final norm. **Lock prerequisite:** capture exact tokenizer/configuration, masking, token stripping, normalized state and downstream dtype conversions against the selected checkpoint.

An independent Transformers smoke test matched all 426 language model tensor names and shapes to the pinned official text config. On RTX 4070 it encoded positive and empty negative prompts separately with the local INT8 weights, staging one dequantized matrix at a time. Both final encoder outputs were finite, with shapes `[1,33,4096]` and `[1,10,4096]`. This is a component execution check, not a precision or ComfyUI parity verdict.

## DiT contract

These are observed reference dimensions. Keep validated family dimensions in its configuration, not shared layers.

| Boundary | Contract | ComfyUI source evidence |
| --- | --- | --- |
| Backbone | 42 blocks; width 3072; FFN width 8192 | `comfy/ldm/moss_image/model.py:159-170` |
| Attention | 24 heads with head width 128 | Same file `:160-165` |
| Input | Text width 4096; image latent width 128 | Same file `:160-167` |
| Text adapter | Linear projection plus two transformer blocks | Same file `:109-122` |
| FFN | SiTU soft-capped gated activation, not SwiGLU | Same file `:16-18,101-106,153-156` |
| Modulation | Shared six-way block modulation, separate head shift/scale | Same file `:168-173,237-239` |
| RoPE | Split-half rotation; four axes of 32 dimensions | Same file `:57-72,164-165,175-197` |
| Output | Image tokens only; preserve output velocity sign | Same file `:282-283` plus model sampling wrapper |

Without references, image tokens precede text tokens in the joint sequence. Image rows/columns are centered; image time-axis position depends on the true text length; text positions run along that axis. See `model.py:175-197,225,252,262`.

Positive and negative prompts of different lengths must run separately. Do not repeat-pad them to batch CFG. See `comfy/model_base.py:2957-2962`. Run each branch separately in v1 even if lengths match. Do not retain conditioning or graphs between requests.

Checkpoint loader policy must distinguish fused and unfused QKV, widened input adapters and unsupported quantized layouts. Comfy's loader removes `rope.bands`; that is not permission to ignore arbitrary unknown tensors. Define explicit allowed optional keys and reject incompatible shapes. Control-adapter formats are not supported in this phase merely because they can be padded.

## Codec contract: raw 32 versus packed 128

The matched Flux2 codec has 32 raw latent channels at spatial compression 8. A 2-by-2 spatial pack produces 128 channels at compression 16. The diffusion model consumes the packed representation. Do not construct a raw 128-channel decoder.

The identified local `flux2-vae.safetensors` header contains:

```text
decoder.conv_in.weight       [512, 32, 3, 3]
encoder.conv_out.weight      [64, 512, 3, 3]
post_quant_conv.weight      [32, 32, 1, 1]
bn.running_mean             [128]
```

The header-only scan recorded its SHA-256 is `87f9d471e9e5e7cc57f56c43f6901c7d36da62ff88264f46395995b69dd0fe44`; this is **not** a full-checkpoint hash or integrity proof for tensor payloads.

Diffusers `autoencoder_kl_flux2.py:67-139` specifies the raw codec, post-quant convolution and non-affine batch-normalization statistics over packed channels. `pipeline_flux2.py:457-465,611-617,1017-1024` specifies spatial packing and normalization.

Decode ordering must be proven for the selected MOSS reference: unpack token layout, invert normalization with the checkpoint's running mean and `sqrt(running_var + eps)`, unpatchify to 32 channels, apply the matched codec and RGB postprocessing. The inspected Diffusers default epsilon is `1e-4`; validate against the actual component configuration. Do not invent scale/shift constants or use Tela's 48-channel Wan codec.

A standalone RTX 4070 smoke test loaded 143 decoder and BN tensors from this file into Diffusers and decoded a synthetic latent. It checked all 3,072 inverse-pack entries against explicit strided channel indexing, then produced finite RGB at 96 × 64. Peak PyTorch allocated memory including the resident decoder was 226.5 MiB. This checks execution and layout, not RGB parity or text-to-image output.

## Sampling and guidance

ComfyUI MOSS uses `ModelType.FLOW`, multiplier 1 and rational shift 5. See `comfy/model_base.py:135-137,2952-2954`, `comfy/supported_models.py:2093-2096` and `comfy/model_sampling.py:300-340`. This is not Krea's exponential `mu=1.15` shift.

Lock an exact Euler sigma vector, denoised/velocity conversion, timestep mapping, final step and CFG convention against the original inference implementation. Positive/negative true lengths must survive the entire path. Do not assume that Tela's default schedule or a similarly named ComfyUI sampler has identical endpoints or step arithmetic.

### Existing ComfyUI runs

A read-only scan found execution metadata in 63 local MOSS output PNGs. One 768 × 1360 image used all three candidate files listed above, one `euler`/`simple` pass, 50 steps, CFG 3.5 and denoise 1.0. Its sampler was fed through `SkipLayerGuidanceDiTSimple`, with single layer 22 and percent interval 0.0–0.5. It is evidence of a runnable ComfyUI route for these files, not an unpatched parity target. Removing that node changes the CFG computation. Across the 63 files, tracing model inputs found 16 sampler nodes using the candidate DiT: eight Euler and eight `er_sde`. All 16 were connected through the skip-layer patch. The current saved workflow has the observed single-pass sampler and patch disabled, so its defaults do not identify that run. `er_sde` and multi-stage sampling remain outside the first native scope.

For the supported unpatched `simple` schedule, index the 1000-entry FP32 flow table at `999 - floor(i * (1000 / steps))` for step indices starting at zero, then append an exact zero. Populate the table from `t = (index + 1) / 1000` and `sigma = 5*t / (1 + 4*t)`. At 50 steps the first and last sampled table entries come from `t=1` and `t=0.02`, followed by zero. Sources: `comfy/samplers.py:656-663` and `comfy/model_sampling.py:300-340`. Do not substitute a linspace over the shifted endpoints. An approved unpatched canonical recipe and runtime comparison are still missing.

## Proposed implementation placement and lifetime rules

- `native/src/models/moss_image/`: configuration, options, prompt formatting, DiT, weights, matched codec and pipeline; single-family device operations remain local.
- Keep Qwen3.5 under `models/moss_image/` until there is a second consumer. Do not broaden `qwen3vl` to support DeltaNet.
- Verify the candidate decoder against the existing Flux2 codec at `models/ideogram4/vae.{h,cpp}`. Its live consumer is `models/ideogram4/pipeline.cpp`. Extract only the verified common raw decode path rather than duplicating the codec or linking families. Keep inverse BN and unpatchifying in MOSS. Capture floating RGB before the existing uint8 conversion for parity.
- Add one registry entry and explicit CMake targets only together with a renderable pipeline. Family options use `OptionDef` and `Options::extra`; preserve the C ABI.
- Use the [common staged lifetime contract](../specs/krea2.md#pipeline-lifetime) with eager execution only. Recurrent and convolution state remain branch-local.

## Required tests and release evidence

These are proposed tests, not existing green targets.

| Test | Must measure |
| --- | --- |
| `moss_image_probe_and_validation` | Production probe/validation against valid, truncated and conflicting shapes; fused/unfused QKV; unsupported adapter/quant layouts; missing components; rejected editing/control inputs |
| `moss_image_prompt_contract` | Actual formatter/tokenizer IDs, masks, positions, final normalization and exact true lengths for empty, Unicode, long and already templated input |
| `qwen35_recurrence` | Production Conv1D, DeltaNet decay/update and gated RMSNorm against independent FP32 references; reset, multi-prompt, negative-prompt, request-isolation and padding boundaries |
| `moss_image_math` | Production SiTU over saturation/extreme inputs; split-half RoPE and odd/even grids; modulation; CFG with unequal lengths; schedule and velocity conversion |
| `moss_image_codec` | Exact channel/spatial packing inverse, BN epsilon/statistics, post-quant convolution and decoded floating RGB against the matched local codec |
| `moss_image_pipeline_parity` | Encoder state, both adapter blocks, every DiT step, final latents, decoded floating RGB and final PNG |
| `moss_image_residency` | Two tight-budget requests across resident, parked and fully streamed paths; state reset, cancellation, failed-load unwind and zero leaks |

Exact structural assertions use zero tolerance. Numerical tolerances must be fixed from repeated same-checkpoint reference measurements before optimization; they are not yet measured. Freeze identical initial noise tensors as well as seed/configuration so RNG differences cannot masquerade as model errors.

The fixture manifest must identify the exact INT8 weights and full component hashes/licenses, source hashes, tokenizer/configuration, exact prompt bytes, resolution, one frame, steps, full sigmas, CFG, initial noise, attention backend and expected stage tensors. Register a maintainer-approved recipe in `docs/calibration/canonical_scenes.md`; never invent a substitute.

Require zero-skip production CPU tests, appropriate host sanitizers and concurrency tests, L0 GPU oracles, CUDA sanitizers, zero hot spills, production kernel reachability and same-input, same-checkpoint INT8 parity for local acceptance. Inspect the actual full image and native face/eye/hand/edge crops. Configuration, checkpoint detection and numerical summaries alone cannot establish usable image support.

## Native implementation and verification

Implemented under `native/src/models/moss_image/` with shared INT8 linear kernels and the verified Flux2 VAE decoder. MOSS INT8 weights are already stored in ConvRot/H256-rotated layout, while Tela's shared activation quantizer applies the matching H256 rotation on input activations. The native loader therefore uploads INT8 codes and scales unchanged and must not rotate them a second time.

Local RTX 4070 verification with the selected INT8 checkpoints:

| Check | Signal |
| --- | --- |
| `test_moss_math` | schedule, time features, RoPE pass; tokenizer IDs match reference `33 + 10` |
| `test_moss_checkpoint` | DiT, text encoder, VAE schema validation and probe pass |
| `test_moss_text` | positive relative L2 `0.032052`, negative `0.046206` |
| `test_moss_dit` | step-1 conditional relative L2 `0.010647`, negative `0.008225`; 30-step final latent relative L2 `0.145948` |
| `test_moss_vae` | unpatchify relative L2 `0.0000000`; decode relative L2 `0.005687`, max byte diff `7` |
| Native render | 768x768, 30 steps, CFG 3.0, seed 427: 18.4 s internal, about 21 s wall; deterministic PNG SHA-256 |

Edge-case renders at 1360x768, 512x768, and 256x256 with default steps and CFG produced valid images and passed sidecar visual inspection. No 1:1 defect was confirmed; minor softness in distant background detail and a slightly ambiguous tail/connection in the landscape fox image were noted.

```powershell
build\msvc-cu128\tela.exe render `
  --checkpoint K:/comfyui/models/diffusion_models/moss/moss_image_sft_int8_convrot.safetensors `
  --text-encoder K:/comfyui/models/text_encoders/moss/qwen3.5_9b_int8_convrot.safetensors `
  --tokenizer K:/comfyui/comfy/text_encoders/qwen35_tokenizer `
  --vae K:/comfyui/models/vae/moss/flux2-vae.safetensors `
  --prompt "An enamel camping kettle resting on a gray stone by a mountain lake, sunrise mist above the water, documentary photograph." `
  --width 768 --height 768 --steps 30 --seed 427 `
  --quant dit=int8 --quant text=int8 --preview off --metadata none `
  -o build/moss-local/moss-native-768-final.png
```

See [the Krea2 contract](krea2.md) for the first implemented family. General ComfyUI graph execution and SAM segmentation remain out of scope.
