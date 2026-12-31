# Krea2 native port: decision for maintainers

**Status: not approved.** No native code, registration, or release claim is included.

## Decision requested

Can Tela accept an INT8-only Krea2 port using stage-by-stage comparison on the same checkpoint? The current model-port rule requires an official BF16 comparison. The local RTX 4070 cannot run that model at original precision. The proposed INT8 route requires a formal change to the acceptance rule; the local results do not waive it. If the rule stays, the official comparison needs a maintainer machine that can run it. No BF16 run is requested on the local machine.

## First deliverable

One still from `tela render` with explicitly selected Krea2 INT8 DiT, text encoder, tokenizer directory and VAE. Start with Krea2 only. MOSS-Image follows as a separate wave. No ComfyUI service or graph runner, reference images, adapters, LoRA, second pass, graph capture or ABI change.

| Task | Acceptance signal |
| --- | --- |
| A1: intake | CPU validation before GPU allocation; negative fixtures for wrong roots, missing keys, conflicting quant metadata, wrong scale shapes and nonfinite scales. Explicit options and no fallback. |
| A2: text | Exact token IDs and prefix removal; verify the twelve taps and their axis order against the independent capture. |
| A3: denoise | Compare the first prediction and every Euler update using identical initial noise and complete sigma sequence. Check the tiny scalar-scale projector independently. |
| A4: decode and CLI | Check the unpacked pre-VAE tensor and float RGB, then run the canonical still through the real CLI and inspect its full image and native-detail crops. No model registration before usable inference. |
| A5: lifetime | Test failed allocation and restore, cancellation, repeat renders and zero device leaks; add the required sanitizer and supported-GPU receipts before release. |

## Inputs and evidence

The [family contract](../models/krea2.md) and [local reference plan](krea2.md) define the proposed scope. The first fixture identifies the exact assets by full SHA-256. A different DiT remains explicitly selectable and needs its own compatibility evidence.

| Component | Stored keys | Initial loader scope | Fixture SHA-256 |
| --- | ---: | --- | --- |
| Krea2 DiT | 958 | `model.diffusion_model.`. 430 parameters plus 528 quant companion records. | `6bd02a63d464d3dd639300434d338ec8e3635adcd6fb5ea218587579468f4df5` |
| Qwen3-VL text | 1724 | 398 language parameters, 490 quant companion records, 245 `input_scale` records unused by the current reference, and 591 unused vision records. | `b48d98ed3d0b78ae9876335b0dd21aa8e40afc696272efee3ad5520751ff10ad` |
| Krea2 VAE | 194 | Load 106 `decoder.` and two `conv2.` records. Skip 84 `encoder.` and two `conv1.` records. | `0dbbe0baeca04c2b98d2f3809c6f595608939809c88b695ba971368f17c874b8` |

The local captures establish repeatability in fresh processes and show that dynamic INT8 denoising can run with the same input tensors. They do not establish acceptance tolerances, upstream fidelity or visual equivalence. Keep the test's numerical limits independent of the first Tela run. The CPU-only export `build/krea2-local/semantic-bindings.json` records the local reference binding for all 2,876 stored records, including source and destination shapes. It matches the three checkpoint inventories. This is not a native loader allowlist: confirm the meaning of `input_scale` before deciding whether the native encoder may ignore it. The four pre-code reviews are still required. Before calling the port supported, also require provenance, a registered canonical recipe and the production gates. No checkpoints, images, or private prompts need to be included in the review request.
