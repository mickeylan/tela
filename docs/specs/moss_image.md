# MOSS-Image local INT8 work plan

**Status: draft; native implementation not approved.** See the [MOSS-Image family contract](../models/moss-image.md) for source pins, the candidate checkpoint set and model-specific behavior. The [local INT8 reference plan](krea2.md) defines the shared loader, lifetime and verification requirements. Neither document replaces the repository's BF16 model-port and canonical visual gates.

| Stage | Deliverable |
| --- | --- |
| Source and assets | Pin the independent reference implementation, exact tokenizer and component configurations, licenses, hashes and recipe. Do not import ComfyUI or alter its installation. |
| Encoder | Validate the Qwen3.5 hybrid schema and same-checkpoint normalized encoder states. Keep recurrent state family-local and reset it between branches. |
| Denoiser | Verify SiTU, true-length CFG, four-axis split-half RoPE and Euler at the exact reference sigma values. Reject unsupported layouts and adapters. |
| Decode | Verify the existing Flux2 decoder against the selected local codec. Extract only the common decoder once compatibility is proven and keep MOSS BN and packing explicit. |
| Integration | Register only a complete and verified native pipeline. Exercise staged residency, rejection, cancellation and repeated requests in production paths. |

Qwen-Image 2.1 and MiniMax-H3-Image follow the first two families, with **both generation and editing** in scope. Qwen-Image 2.1 needs its own Qwen3-VL-8B conditioning contract, ordered `image_slots` and 64-channel RGBA codec. Resolve alpha through an additive interface rather than reinterpreting existing RGB24 buffers. Reuse H3's existing image path. Test instruction editing, reference conditioning and masked inpainting as distinct modes.

No inference or native model code was executed for this draft. Canonical recipes, numerical captures and the four pre-code approvals are still missing.
