# Local INT8 reference plan

**Status: draft; native implementation not approved.** Family contracts: [Krea2](../models/krea2.md), then [MOSS-Image](../models/moss-image.md). Later waves cover Qwen-Image 2.1 and MiniMax-H3-Image generation and editing. The local investigation uses existing INT8 assets only. It does not change Tela's model-port gate.

## Reference and memory budget

- Compare the same local weight files and workflow semantics in Tela and an independent reference process. Never start a ComfyUI service, import ComfyUI, or write to its installation. No downloads, dependency installs, publications or changes to the installer work.
- Pin full component hashes, tokenizer/config files, source and backend identities, prompt bytes, output dimensions, step count, all sigmas, CFG and the identical initial noise tensor. A matching seed alone is insufficient. Do not mix Diffusers defaults with ComfyUI behavior. Canonical render acceptance needs a recipe registered in `docs/calibration/canonical_scenes.md`; neither family has one yet.
- Run the reference and Tela sequentially, never on the GPU at the same time. Admission checks use free VRAM immediately before each phase, not total VRAM. Account for the live inputs and outputs, staged weights, any temporary conversion tile, attention workspace and allocator reserve. Check host RAM and disk-backed staging separately. Do not instantiate a full floating-point model. If the next block and its workspace cannot fit together, stop with the stage and required bytes instead of silently changing arithmetic or quality.
- The RTX 4070 reported 12,281 MiB total and 11,107 MiB free in the probe. The Krea DiT alone is 11.948 GiB on disk, larger than that free budget before accounting for any activations. Block staging is needed. These figures are not estimates of peak execution memory.
- Keep on-disk INT8 weights and stage only active layers or tiles. A bounded floating-point temporary is permitted to match a reference operation; do not persist an expanded checkpoint. Record reference backend, weight and activation dtypes, rotation and scale application, accumulation and rounding. If the reference uses a different activation path than Tela's existing INT8 kernels, report the difference and test it explicitly rather than declaring equivalence.

## Local tokenizer files

Both local wrappers use `Qwen2Tokenizer`. These SHA-256 values identify the exact bytes under `K:/comfyui/comfy/text_encoders/`; they do not establish license clearance or verify prompt output.

| File | Krea2 `qwen25_tokenizer` | MOSS `qwen35_tokenizer` |
| --- | --- | --- |
| `merges.txt` | `8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5` | `a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d` |
| `tokenizer_config.json` | `49292bd4a58a43382bf01311bc3ed7a151a7f16fe07d155e900ea1af281555db` | `49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c` |
| `vocab.json` | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` | `ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003` |

### Isolated component checks

- **Krea2 tokenizer:** Using the pinned local tokenizer in an offline Transformers process, plain inputs `""`, `blue` and `蓝色` produced 39, 40 and 40 tokens including the full template. All three found the user opening `[151644, 872, 198]` and stripped 34 prefix tokens. The empty input kept `[151645, 198, 151644, 77091, 198]`; the other cases kept a single content token followed by that same suffix. This checks local tokenization and the strip boundary, not ComfyUI weighting or Tela encoder parity.
- **MOSS Flux2 codec:** The local decoder asset header matched all 251 parameter/buffer names and shapes in the installed Diffusers `AutoencoderKLFlux2` default model on the meta device. That configuration sets BN epsilon to `1e-4`. No tensor payloads were read. This establishes schema compatibility with the independent codec, not matching decoded RGB or native Tela compatibility.

## Private standalone repeatability

The two exploratory previews were repeated in fresh processes on RTX 4070 with the same local INT8 assets and per-operation floating compute. Both output PNGs matched their previously delivered files byte for byte. The repeated Krea2 runs matched all 23 captured tensors at 512×512 and 8 steps. The repeated MOSS runs matched all 98 at 768×768 and 30 steps. Captures cover token IDs, encoder outputs, exact initial noise, sigma schedules, every denoising update and decoded float RGB. MOSS used ordinary CFG at scale 3 with block 22 skipped in the negative branch throughout the run, not the saved ComfyUI workflow's guidance patch.

The private receipts under `build/moss-local/` record full SHA-256 for the six weight files, tokenizer assets, runtime versions and source files. These runs establish repeatability on one device and backend. They do not establish upstream BF16 fidelity, ComfyUI parity, visual acceptance or Tela engine support.

### Private integer denoising previews

Two additional standalone previews used signed INT8 activations and weights with INT32 accumulation for every stored INT8 DiT projection. Activations were quantized per row; MOSS applied ConvRot before quantization. Krea2 streamed the executing matrix and used zero padding for the `[1,12]` scalar-scale projector. Text conditioning, initial noise and sigma schedules matched the prior captures bit for bit. The text encoder, non-quantized operations and VAE were unchanged.

| Model | Dimensions | Steps | INT8 matmuls | First conditional relative L2 | Final latent relative L2 | Decoded float RGB relative L2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Krea2 | 512×512 | 8 | 2,112 | 8.28% | 8.55% | 9.84% |
| MOSS-Image | 768×768 | 30 | 9,960 | 1.06% | 7.35% | 4.66% |

The comparison uses the same on-disk INT8 weights with the previous floating-compute projections as the denominator. The numbers describe tensor differences, not visual scores or acceptance thresholds. No official checkpoint was loaded. No Tela or ComfyUI parity claim follows from these private outputs.

## Initial loader boundary

For the proposed first Krea2 wave, require explicit `--checkpoint`, `--text-encoder`, `--tokenizer` and a family-local `--vae`. The tokenizer value names the directory of the three pinned files. Validate the selected set as a unit and fail on a missing or mismatched component; do not retry another filename, model directory or preset. The first acceptance fixture pins file hashes, but the DiT selector remains a path, not a hardcoded fine-tune name. Other weights must pass the same schema and require separate parity evidence. Reject unsupported sampler choices, LoRA, extra conditioning and nonfinite/out-of-range options during configure. Reject refs/masks and frame-source/sink input at render entry. No C ABI changes.

Use the existing safetensors reader and canonical `models/common/quantize` metadata and scale helpers. The initial local subset is rank-2 I8 matrices with `format=int8_tensorwise` and F32 scalar or `[out,1]` scales. Check every scale for finite, positive values. For the selected text-to-image checkpoints, require explicit top-level group 256 on executed ConvRot matrices, always dividing the input width. MOSS group 16 and 64 records belong to the unused vision branch, not to text execution. Krea DiT is unrotated. A group accepted by the parser does not imply an existing native kernel supports it. Nested metadata, implicit group sizes, unsupported formats, mismatched scales and contradictory resolved metadata must be rejected in the initial strict path; do not change existing readers' callers silently. This is not support for arbitrary INT8 files. Allow validated floating tensors belonging to the exact family schema, never blanket mixed-dtype acceptance.

Before any GPU allocation, validate component identity and require each accepted tensor key, role, rank, shape, dtype and byte span. Reject repeated or conflicting roots, truncated or overlapping spans, overflow, invalid dimensions, mixed fused/split layouts and unexpected adapter keys. A family-specific finite key/shape map, including ignored optional keys, is still needed before coding. Add producer-derived fingerprints and exact tokenizer files to the signed-off fixture before reference capture.

### Pinned checkpoint intake evidence

The private `build/moss-local/checkpoint-schema.json` records every stored key, shape and dtype for the six pinned assets. This is an observed inventory, not an allowlist for new fine-tunes. `build/moss-local/int8-checkpoint-probe.json` records the quantized subset. Each INT8 matrix in the inventory had exactly one matching `.comfy_quant` tensor and `.weight_scale` tensor. All scales were positive, finite F32.

| Asset | Quantized matrices used in text-to-image | Quantized matrices outside the text-to-image path |
| --- | --- | --- |
| Krea2 DiT | 263 unrotated with row scales; one unrotated `txtfusion.projector.weight` of shape `[1,12]` with a rank-0 scale | None |
| Krea2 text encoder | 245 ConvRot-256 with row scales | 92 vision matrices |
| MOSS-Image DiT | 168 ConvRot-256 with row scales | None |
| MOSS text encoder | 201 ConvRot-256 with row scales | 81 vision matrices in group 64, 27 vision matrices in group 16, seven MTP matrices, one LM head |

The Krea files set `per_row: true` even for the scalar projector. Determine the scale layout from its shape; do not require `[out,1]` based on that flag alone. The MOSS files omit `per_row`. Neither observation supports accepting unknown fields or nested metadata in the proposed strict loader.

A separate linear probe used five actual matrix slices and synthetic inputs. It matched all 4,128 CUDA integer accumulations to the CPU integer oracle. Relative L2 versus the unrounded floating reference was 0.42–0.96% for those slices. The tiny projector required zero padding to exercise the test kernel; that does not prescribe the native dispatch. Ten malformed metadata and scale mutations were rejected by the private checker. No native loader, full integer denoising, or image-quality parity is tested by this probe.

## Pipeline lifetime

| Phase | Ownership and release |
| --- | --- |
| Configure | Pipeline owns validated component descriptors and device-specific residency state. Stage replacement before committing; preserve prior ready state if staging fails. If a same-device swap must release the old state first, failure leaves a clean not-ready pipeline. |
| Encode | Request owns prompt tokens, scratch and outgoing conditioning. Krea tap storage is freed after checked transposition. MOSS recurrent state lives only for one branch. Preserve conditioning through the last denoising step, not across renders. |
| Sample | Request owns both conditionings, current latent and denoising scratch. Stream immutable layer weights against the measured budget. Preserve only the final latent across the decode boundary. |
| Decode | Request owns final latent and codec scratch. Return owning image data; release device scratch before request completion. |

Serialize configure/render/residency changes per pipeline. Fence in-flight transfers and kernels before reusing or destroying their buffers. Cancel or fail at safe boundaries and unwind request-owned state without leaving published partial output. `free_vram` evicts device state while preserving descriptors for a rebudgeted restore. `release_vram` is no-throw teardown of device allocations; a later configure must reestablish readiness if state was discarded. Eager-only v1: no graph capture, cross-request conditioning cache or warm-shape cache. Graph parity and invalidation checks apply if graph support is introduced later.

## Acceptance and review

Run production-path tests, not duplicate math in the test harness. Structural assertions are exact. Mutate each guard or transform to demonstrate the named test fails: offset and transpose for Krea taps; omitted norm and state reset for MOSS; wrong split-half rotation, pack permutation, inverse-BN direction, velocity sign and schedule endpoint. Compare both CFG orders at unequal text lengths and MOSS A/B/A encodes to fresh-state results. Assert an independent packing permutation, not just a pack/unpack round trip.

Exercise the one-byte-over-budget failure, two consecutive renders in parked and streamed modes, `park → rebudget → restore → evict`, cancelled or failed stage transitions, cleanup and another render. Use barrier-synchronized 8–16 thread host tests for independent handles, shared immutable assets and cancellation isolation. Run the CTest `mt` label five times under TSan and the CPU checks with no skips; use the host and CUDA sanitizer commands in [CONTRIBUTING.md](../../CONTRIBUTING.md#step-2--build--local-gates).

Record repeat-reference variability and document per-stage limits before judging Tela outputs. Inspect the actual RGB image and native-detail crops. Local INT8 technical evidence does not substitute for original BF16 visual parity, approvals or supported-GPU release coverage. No measured numerical limits or end-to-end outputs exist yet.

Earlier draft reviews did not approve runtime work. Four updated pre-code reviews must pass before any new native pipeline is coded. `AGENTS.md` also requires BF16 fidelity before a native quantized port; the local INT8 investigation does not waive that rule. Local token IDs, step tensors, inventories and preview receipts are captured. The audited semantic key map, upstream fidelity receipt, canonical still recipe and component provenance are still open. See the [Krea2 review handoff](krea2-port-review.md) for the decision needed to proceed. The configured MSVC/CUDA tree is not a build pass, and the premerge scripts previously stopped on an unrelated release-gate fixture.
