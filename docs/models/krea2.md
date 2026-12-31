# Krea2 native text-to-image contract

**Status: draft; implementation HOLD.** Tela does not yet implement this family. This document records verified source behavior and the evidence needed to lock the implementation. It is not a support announcement or a runnable render recipe.

## Scope

First deliver native, single-image text-to-image inference through the existing `engine::Family` and `Pipeline` interfaces. Preserve the selected checkpoint's text processing, latent layout, schedule, guidance and decoder. Do not execute ComfyUI graphs or start ComfyUI to provide inference.

References, image editing, LoRA, conditioning-rebalance nodes, custom attention patches, upscaling and acceleration caches are outside this first implementation. Reject those requests explicitly rather than silently ignoring them. Qwen-Image 2.1 and MiniMax-H3-Image generation **and editing** remain the next phase; this scope does not remove H3 editing.

## Reference identity

| Source | Pin | Role |
| --- | --- | --- |
| Tela | `f606750be9eb8a3dc5a6f14f314ebca2c767b374` | Existing native interfaces and reusable components |
| Local ComfyUI | `f0c5e28f8d8e083bff003c144175964b94e40eaf` | Workflow-compatibility behavior |
| Local Diffusers | Version text `0.42.0`; file hashes below | Apache-2.0 implementation reference |
| Official Krea | [krea-ai/krea-2](https://github.com/krea-ai/krea-2) and [Krea-2-Turbo weights at `98e0fe1`](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7) | Official inference source and distinct upstream checkpoint. Pin the code revision before an official capture. |

Paths below are relative to their respective source roots. A package version alone does not identify local modifications. The ComfyUI revision was read with `git rev-parse HEAD`; local source behavior must also be checked for working-tree changes before capturing golden tensors.

| Diffusers source | SHA-256 of inspected file |
| --- | --- |
| `pipelines/krea2/pipeline_krea2.py` | `ed8759b1afd7b74b1f6f4faa7da577216db10710514ffeb1957de85875e5f3f4` |
| `models/transformers/transformer_krea2.py` | `133681079150283f7a931645b326f6facae31b1a0562950b97b3c8ced7cb53ad` |
| `models/autoencoders/autoencoder_kl_qwenimage.py` | `f8f235a00f4e2f7d3fab7c6eab3d6d965a1a1881cac97d5aa319181e91df945d` |

The inspected Diffusers files carry Apache-2.0 headers. This does not establish the license or provenance of any checkpoint, tokenizer or decoder. Do not copy GPL ComfyUI implementation into Tela. Record attribution in `THIRD_PARTY_NOTICES.txt` if permissive source is incorporated.

## Initial local checkpoint set

Paths are relative to `K:/comfyui/models/`. Sizes are on-disk GiB, not VRAM measurements.

| Role | Candidate | Size | Observed INT8 layout |
| --- | --- | ---: | --- |
| DiT | `diffusion_models/krea2/Krea2-kreamania_v3_int8.safetensors` | 11.948 | 264 I8 matrices, no ConvRot; 263 F32 `[out,1]` scales and one scalar scale |
| Text | `text_encoders/krea2/qwen3vl_4b_uncensored_int8_convrot.safetensors` | 4.717 | 337 I8 matrices with F32 `[out,1]` scales and explicit group 256 |
| Decode | `vae/krea2/krea2RealVae_v10.safetensors` | 0.473 | F32 codec used in the local reference; not the official VAE weight file |

Use the existing explicit `--checkpoint` selection instead of assuming this fine-tune by name. A replacement must pass the same family schema checks; do not associate fine-tunes with fixed dimensions, sampler overrides or licenses based on the filename. The shared [INT8 comparison plan](../specs/krea2.md) distinguishes disk format from execution arithmetic and defines the staged run.

## Verified model boundaries

These are observed reference dimensions, not constants to put in shared runtime code. The family configuration must validate supported checkpoint shapes and reject incompatible files before GPU allocation.

| Boundary | Contract | Source evidence |
| --- | --- | --- |
| Encoder | Qwen3-VL-4B; hidden width 2560; 12 tapped states | ComfyUI `comfy/text_encoders/krea2.py:1-32` |
| Conditioning | Token-major, layer-major, hidden-major order; flattened width 30720 | Same file `:57-66` |
| Fusion | Two layer-axis transformer blocks, learned 12-to-1 projection, two token refiners | `comfy/ldm/krea2/model.py:147-169` |
| DiT | Width 6144; 28 blocks; 48 query heads; 12 KV heads; head width 128 | Same file `:237-261` |
| FFN and norms | DiT FFN width 16384; text FFN width 6912; zero-centered RMSNorm with FP32 normalization | Diffusers `transformer_krea2.py:37-51,386-410` |
| Image tokens | Latent channels 16; spatial patch 2; 64 features per image token | Same file `:238-259,292-302` |
| Position encoding | Three axes; dimensions 32/48/48; theta 1000 | Same file `:238-256` |
| Decoder | Qwen-Image-style 16-channel codec; spatial compression 8 | Diffusers `pipeline_krea2.py:139-160` |

The existing Tela Wan decoder is not interchangeable: `native/src/models/wan_vae/wan_vae.h:23-44` defines a 48-channel codec, compression 16 and different channel statistics. Do not adapt it by changing only `z_dim`.

Official [`autoencoder.py`](https://github.com/krea-ai/krea-2/blob/main/autoencoder.py) loads the Qwen-Image VAE. It inserts a singleton time axis and applies `latent * latents_std + latents_mean` immediately before decode. The official [VAE config](https://huggingface.co/Qwen/Qwen-Image/raw/main/vae/config.json) specifies 16 channels, base width 96, multipliers `[1,2,4,4]`, two residual blocks and the same channel statistics as the local Diffusers reference. Independently applying that transform to the saved unpacked local latent matched the recorded FP32 decoder input exactly. The local custom codec matched 108 decoder and post-quant tensor shapes; neither check identifies its weights or license as the official codec.

## Text contract and interface gap

The reference hidden-state indices are:

```text
Reference: 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35
Tela:      1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34
```

ComfyUI snapshots before decoder layer `i` in `comfy/text_encoders/llama.py:1248-1253`. Tela snapshots after layer `i` in `native/src/models/qwen3vl/qwen3vl.cpp:1194,2001-2017`. Translate at the Krea family boundary. Preserve the existing `encode_taps()` semantics and leave final normalization disabled for these taps.

The pipeline must transpose Tela's layer-major tap output into the token-major conditioning layout. A checked tensor shape alone will not detect a wrong transpose or an off-by-one layer selection.

The compatibility target is the unpatched local ComfyUI generation path, preserving the existing workflow preference. Diffusers supplies component evidence, not substitute pipeline defaults. The exact checkpoint and workflow recipe still need locking.

There are two distinct text-processing paths; do not combine their defaults:

- ComfyUI uses variable-length tokenization without max-length padding, searches the user-opening boundary, strips that prefix and slices any returned attention mask. See `comfy/text_encoders/qwen3vl.py:154-158` and `comfy/text_encoders/krea2.py:19-20,39-66`. Its Krea model wrapper does not forward a text mask in `comfy/model_base.py:2928-2943`; test the chosen path rather than assuming padded conditioning works.
- Official [`encoder.py`](https://github.com/krea-ai/krea-2/blob/main/encoder.py) pads the prefix plus prompt to 541 tokens, appends the five suffix tokens, strips 34 prefix tokens and returns 512 positions with a validity mask. It selects the same 12 hidden-state indices. Diffusers also pads before appending the suffix and derives positions by cumulative valid-token count. See `pipeline_krea2.py:202-212,225-260`. The unpadded local recipe is therefore a separate compatibility test, not an official parity fixture.
- Tela `TapBatch` currently exposes token IDs, positions, tap layers and final-norm selection, but no attention-mask field. See `native/src/models/qwen3vl/qwen3vl.h:330-335`.

For v1 use a single variable-length, all-valid sequence per encoder call. Preserve the assistant suffix and strip only the reference-detected prefix; reject nontrivial masks rather than silently substituting positions or token repetition. No `TapBatch` mask extension is planned. Before locking, verify exact token IDs, positions and post-strip length against the selected tokenizer and capture the 12 raw states for the reference run.

## Sampling contract

ComfyUI Krea2 selects `ModelType.FLUX`, which uses the exponential `ModelSamplingFlux` schedule. Its default shift is `mu=1.15`. This is not the rational shift used by MOSS. See `comfy/model_base.py:147-149,2920-2922`, `comfy/model_sampling.py:424-454` and `comfy/supported_models.py:2065-2068`.

Diffusers distinguishes base and distilled checkpoints. Base uses a resolution-dependent shift; distilled uses fixed `mu=1.15`. Its guidance expression is `positive + guidance_scale * (positive - negative)`, not an identically numbered conventional CFG setting. See `pipeline_krea2.py:615-666`. ComfyUI's unpatched CFG is `negative + scale * (positive - negative)` in `comfy/samplers.py:603-609`. Preserve the ComfyUI convention; do not transfer guidance numbers unchanged from Diffusers.

Initial sampler support should be limited to an explicitly validated Euler recipe. Record the complete sigma vector, prediction convention, timestep mapping, final step and guidance convention. Reuse Tela's sampler arithmetic only after proving that contract. In particular, do not inherit the `shifted_schedule()` final-step default from `native/src/models/common/sampler.h:132-133` without comparison.

A read-only scan found execution metadata in 33 local `Krea2-2ST` PNGs. These were multi-pass recipes. One used an 8-step `euler`/`simple` first pass at CFG 1 and a 4-step second pass at denoise 0.54. It used a different INT8 DiT and an FP8 encoder, so it does not verify the exact checkpoint set above. Match the first-pass path independently; do not compare it with a refined or upscaled PNG.

**Local implementation reference:** the pinned fine-tune uses one 512×512 frame, eight Euler updates with `mu=1.15`, and positive conditioning only. Its explicit float64 sigma vector is `[1.0, 0.9567237271222464, 0.9045307667386397, 0.8403488020923522, 0.7595109169491111, 0.6545668033876179, 0.5128441015091338, 0.3109010566906254, 0.0]`. Pass the current sigma as the model timestep and apply `x += (next_sigma - sigma) * velocity`. The existing capture supplies the exact noise tensor, not just a seed. This recipe is not canonical and does not establish whether the fine-tune derives from Raw or Turbo.

Official [`sampling.py`](https://github.com/krea-ai/krea-2/blob/main/sampling.py) uses a float32 schedule and draws noise on the execution device. Its Turbo recipe uses eight steps, fixed `mu=1.15` and `--cfg 0` to disable the negative branch. For Raw the official README recommends 52 steps and `--cfg 3.5`, using `cond + guidance * (cond - uncond)`. Do not reuse the local captured noise or rounded PNG as evidence of official pipeline parity.

## Proposed implementation placement

- `native/src/models/krea2/`: configuration, options, prompt formatting, fusion/DiT, weights, decoder and pipeline. Keep single-family kernels here.
- Reuse `models/qwen3vl/` for the compatible encoder math. Any shared encoder API change must include all existing caller regressions and a separately reviewed contract.
- Keep the new image codec family-local initially. Promote a proven shared primitive only when a second implemented consumer exists; do not couple it to the future Qwen-Image 2.1 RGBA codec by name.
- Add one family registration and explicit CMake target only when the pipeline can actually render. Preserve the C ABI and route family options through `OptionDef` and `Options::extra`.
- Use the [common staged lifetime contract](../specs/krea2.md#pipeline-lifetime) with eager execution only. Reject unsupported configure options before weight allocation and raw references at render entry before request GPU work.

## Required tests and evidence

The names below are proposed tests, not existing passing targets.

| Test | Must measure |
| --- | --- |
| `krea2_probe_and_validation` | Real family probing; supported and malformed shapes; misleading names; unknown quant metadata; missing components; unsupported references/options rejected before GPU allocation |
| `krea2_prompt_contract` | Actual production formatter and tokenizer; empty/Unicode/long prompts; exact token IDs, masks, positions and suffix placement |
| `krea2_tap_contract` | Exact index translation and layout; production `encode_taps()` states against reference tensors; intentionally wrong offset and transpose must fail |
| `krea2_math` | Production zero-centered RMSNorm, gated GQA, fusion, RoPE, patch pack/unpack, schedule and guidance against independent FP32/FP64 oracles |
| `krea2_pipeline_parity` | Text output, fusion output, every denoise step, decoded floating RGB and final PNG against the independent same-checkpoint INT8 reference |
| `krea2_residency` | Two consecutive renders with resident, parked and fully streamed weights; tight budget; cancellation and failed-load unwind; no retained scratch or leaks |

Freeze numerical tolerances from repeated same-checkpoint reference measurements before optimizing; no thresholds have been measured or approved. Exact token/index/layout assertions are zero-tolerance. Use identical initial noise tensors for numerical parity; matching seed integers alone do not establish cross-runtime RNG equivalence.

The fixture manifest must pin component file hashes and licenses, tokenizer configuration, source revisions, prompt bytes, resolution, one frame, steps, full sigmas, guidance, initial noise, attention implementation and expected stage tensors. Add the approved recipe to `docs/calibration/canonical_scenes.md` before canonical rendering. Do not invent a scene or silently reuse an H3 recipe.

CPU tests must be zero-skip and call production code. CUDA work additionally needs L0 oracle tests, sanitizer checks, spills, production reachability, real target-GPU evidence and full-image plus native-resolution face/hand/edge inspection. A configure success or checkpoint probe cannot satisfy these gates.

## Current evidence and HOLD conditions

- Header-only inspection covered 16 Krea DiT files and two Krea encoder files in the identified local component directories. None was an unquantized BF16/F16/F32-only candidate. This is not a search of every disk location.
- Original weights are unavailable locally and not required for this investigation. Same-checkpoint INT8 results cannot establish original BF16 fidelity or satisfy the contributor release gate.
- Local file hashes, token IDs and stage tensors are recorded. Krea publishes its official weights under the [Krea 2 community license](https://www.krea.ai/krea-2-licensing); the local fine-tune and codec provenance and redistribution permissions remain unverified.
- The canonical registry contains no Krea2 recipe. The local inputs above are not a replacement for it.
- The existing native Windows build and CPU gates passed without Krea2 code. No native Krea2 execution, numerical parity or visual verdict exists.
- Four pre-code reviews must pass before implementation. Until the unresolved reference and fixture decisions are settled, keep the spec and native support on HOLD.

See [the MOSS contract](moss-image.md) for the other first-phase family. Installer-integrity edits are independent and preserved; non-loopback server authentication remains separate pending work.
