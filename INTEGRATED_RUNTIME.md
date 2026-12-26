# Integrated runtime migration

The validated headless probe is the basis for the fixed generation runtime. The legacy RunModal toolbar button is retired; use the normal ComfyUI Queue with Modal Generate. Modal Setup, legacy backend compatibility and pending-job recovery remain. Opening the canvas no longer triggers unconditional legacy health/version calls; setup and execution still validate on demand. The branch registers Modal Generate / Modal Video I2V / Modal LoRA / Modal Model Choice / Modal Recover Result / Modal Recover Video and includes the authenticated integrated CPU/GPU functions in the existing deployment. This is source integration, not proof of a deployed runtime.

The former NAS Compose 0.48.2b contained startup reconciliation of routes.py, web/modal_bridge.js, node_sync.py, config.py and modal_volume.py. It rejects unknown source fingerprints and versions other than 0.8.60. The branch carries the reviewed English logs/UI, single-run seed randomization, legacy SaveImage preview registration/verification, JST completion-date folders and legacy seed/timestamp filenames, and Danbooru history preparation/accepted-job recording in tracked source. Do not remove the existing guard until the replacement source and Compose are deployed together. Preserve all mounts, CPU dependencies, UID/GID and VPN routing. Do not publish the user's Compose or workflow exports.

Priority: working integrated queue path, persistent asset cache, cross-container exclusion, durable job reservation/recovery and setup integration first. Same-seed legacy comparison and individual eight-reference, two-character, Init and LoRA GPU experiments follow implementation; these remain functional requirements.

## Companion history integration

Use the matching `main` branch of ComfyUI-Danbooru-Anima-Prompt (the integrated runtime changes are merged into main). It supplies modal_history_for and defers history for active integrated dependencies. No change to ordinary local history or the legacy archive contract is intended. Multi-output graphs that add a lazy edge to a browser already evaluated for another independent output in the same prompt still need provenance regression coverage. Never count inactive presets by scanning the entire workflow. CI runs the offline regression contract on main; actual Modal deployment and paid GPU validation are separate. Compose must no longer run the 0.8.60 reconciliation script. Preserve the local generated deployment manifests (_custom_nodes_data.py, _local_nodes_data.py, extra_model_paths.yaml) rather than replacing them from Git.

## Asset transfer and performance trace

NAS computes the canonical tensor ID before compression and reuses intact encoded local cache payloads; duplicate sockets share one representation, and corrupt local payloads are re-encoded from the live tensor. Reservation pins the selected content IDs and returns the integrity-checked missing set. NAS transfers that set in one binary batch. One `prepare` action validates all staged objects, publishes repairs/new assets and commits the prepared job in one journal transaction; no per-image publish or cleanup RPC. A hit is checked for the stored manifest, size and encoded SHA-256 before GPU allocation. The GPU still validates decoded identity. A known preparation failure can release pins only before the coordinator's begin-spawn transition.

Successful GPU execution commits its immutable tensor/result descriptor and returns immediately, without waiting for a CPU receipt RPC. The CPU status path validates the committed artifact and updates the journal; it reloads again after terminal call evidence to avoid racing a late commit. An acknowledged success with unavailable artifact remains unresolved, never an automatic second spawn. If a committed artifact becomes visible after an SDK terminal failure or cancellation, an explicit status/recovery can still receive it for the original call identity.

The NAS logs one structured integrated job trace with cache hits/misses, staged and downloaded payload bytes (not protocol overhead), input-to-ready and input-to-durable-receipt time, actual GPU name and per-stage worker durations. The NAS trace and local receipt also include setup timings from worker entry through the first generation operator: request identity, coordinator begin-compute, progress initialization, both Volume reloads, cold bootstrap, model path setup, SnapRef source/import/lookup and generation preflight, plus whether the runtime was cold and whether SnapRef was already imported. These are monotonic, non-overlapping checkpoint durations; lazy weight loading inside a generation stage remains attributed to that stage. The GPU logs worker elapsed time including separately timed result write and Volume commit and sampling start. This is application timing, not Modal billed allocation/idle time; compare actual provider usage separately. Standard SaveImage runs after the node returns, so receipt time does not include downstream SaveImage.

## Live sampling progress and job settings

The integrated GPU uses ComfyUI's actual KSampler callback (not previews or estimated percentages). Only numeric sampler counts are published, throttled at two seconds plus final step, to the existing Modal Dict keyed by job, request digest and worker call ID. The progress key is bound independently of the SnapRef cache digest: reassigning the same captured variable previously routed every update after bootstrap to the SnapRef source key. The existing CPU status poll returns the latest real sample with no additional calls; the NAS passes it to `comfy.utils.ProgressBar.update_absolute(step, total)`, exactly the native ComfyUI progress interface. ComfyUI alone renders node progress and Queue summary, with no custom UI DOM, event, widget, fake phase milestones, or overlay. Before the first remote callback, standard ComfyUI node progress stays at its normal initial value; previews are not transported. Missing telemetry never fails or retries generation. Worker and NAS traces retain actual sample counts, publication statistics and last observed sample for diagnosis.

Connect the second output, `settings` (STRING), from Modal Generate or Modal Recover Result to the native Preview as Text node. The first output remains IMAGE at index 0. The settings JSON reads the exact resolved request from the local receipt, including the actual seed, prompts, model/LoRA choice, SnapRef/Init parameters, asset identities, sampler settings and GPU tier. New receipts also record actual GPU, ComfyUI tag, output shape and worker timings; older receipts still provide their original request, with unavailable execution metadata shown as null. Modal Job Settings can read any known local job ID without a GPU or image recovery, even after its tensor is expired. The settings are local job data, not embedded automatically into the PNG or uploaded as an additional artifact. Never put private job settings in GitHub.

## CI and recovery

The existing push/PR CI runs the new CPU regression tests along with the old suite. Execution tests run in a network namespace with only loopback and a clean environment; dependency installation is a separate step. No Modal credentials, deploy, remote, spawn or GPU are used by CI. Actual cloud verification is a separate explicitly authorized activity and is not part of the automatic suite.

For an ambiguous or interrupted job, the NAS log contains the integrated job ID. Modal Recover Result can be connected directly to SaveImage/PreviewImage and given that ID. It reads an acknowledged local tensor without contacting Modal when available; otherwise it can observe status, fetch a completed tensor and acknowledge receipt through the existing CPU coordinator. It never reserves, stages or submits GPU work. This is an operational recovery path, not an automated paid test. Clean coordinator locks can be reclaimed only after positive terminal evidence for the exact owner call and a successful journal reload. A per-lock nonce claim serializes recovery. A dirty lock (including a failed/ambiguous Volume commit), legacy lock with no phase, missing/expired owner output, or an ambiguous recovery removal remains fail-closed. Never clear the Dict or delete the journal based on age. Such cases require operator reconciliation of writers/Volume and jobs before any unlock; a successful CI run is not live Modal validation.

## Setup and deployment

Use the existing Modal Setup and Deploy button. The integrated functions are included in the same app; Cheap / Primary / Top use the configured GPUs, not new defaults. The integrated node requires a fixed tier; changing between those tiers does not require a deploy. Changing a GPU mapping, code fingerprint, ComfyUI tag, worker timeout, scaledown or dynamic VRAM setting requires a redeploy. The integrated CPU health response is compared against those actual deployment parameters and the existing model Volume / derived Transfer Volume. Setup's explicit connection test checks both routes; periodic legacy health requests do not wake the integrated CPU function. A successful deployment is not reported if the integrated identity does not match. Each generation calculates the expected deployment identity locally and verifies it in the existing reserve request before model or asset upload and GPU spawn, eliminating a separate health RPC per Queue job. The old standalone legacy GPU compatibility probe remains available separately; normal Deploy no longer runs it automatically. No GPU job is launched by the integrated health check.

For isolated interactive jobs that do not depend on warm GPU reuse, set the existing `scaledown_window` in the local config to 2 seconds (Modal's supported minimum) and deploy once. Retain explicit settings for other deployments. The integrated CPU coordinator retains its independent 12-second window to serve the existing rapid status polling without cold-start churn. GPU work, output persistence and receipt/recovery semantics are unchanged; actual GPU allocation time is measured by Modal billing, not the requested idle window.

## Manual workflow migration (fixed graph boundary)

Do not export private prompts or widget values to GitHub. The new node must use the normal Queue button, not RunModal. Preserve all upstream text/preset/selection nodes and downstream SaveImage/PreviewImage. Only the generation subgraph is replaced.

- UNET Loader, CLIP Loader, VAE Loader: copy the actual model identifiers and loader settings to Modal Generate. Do not substitute defaults.
- CLIP Text Encode: connect the same positive and negative STRING sources to Modal Generate; copy constants verbatim from the local graph.
- KSampler: copy seed and control-after-generate, steps, CFG, sampler, scheduler and denoise, including linked controls. Empty Latent Image supplies width, height and batch size. Preserve any linked resolution selector and execution count.
- Init: keep the original image-selection and resize path on NAS. Connect its pre-VAE IMAGE to init_image and the existing boolean switch to init_enabled (verify the original switch polarity); preserve the denoise switch separately. The integrated runtime reproduces VAE Encode followed by Repeat Latent Batch. Set optional init_repeat to the original Repeat Latent Batch count (0 means reuse Batch Size); the empty-latent batch count and Init repeat remain independent when required.
- SnapRef Mix Sockets: transfer the four IMAGE connections in their semantic order (character, character_2, style, style_2), adapter, mode, strengths, fidelity, and two-character flag. Keep existing lazy preset/router paths. For an unconditional SnapRef graph use snapref_enabled=true; for a model-choice graph derive the boolean from the exact existing choice.
- LoRA: for a model-only loader, set strength_clip=0 and retain the model strength and enable flag; for model+CLIP use both strengths. Chain Modal LoRA descriptors in the original order only for sequential LoRAs. A model-choice graph with alternative LoRAs must select one descriptor using the same existing selector, not chain the mutually exclusive alternatives. Replace only the old MODEL BranchNode with Modal Model Choice. Connect the same upstream STRING selector to `selection` and copy the exact existing three LoRA labels and SnapRef label. Connect the three Modal LoRA descriptors to their corresponding sockets; connect both outputs (`loras`, `snapref_enabled`) to Modal Generate. This selects a single descriptor lazily or enables SnapRef with no alternative LoRA, without relying on third-party BranchNode support for MODAL_LORAS.
- Connect the IMAGE output to the original downstream standard SaveImage. With the NAS container TZ=Asia/Tokyo, use the standard backend filename tokens `%year%-%month%-%day%/` before the original basename/prefix to retain the SwarmUI JST date folders at save time (do not duplicate an existing date prefix). Standard SaveImage uses its own counter, not RunModal’s legacy filename pattern. Confirm the original metadata, output count and history on a deliberately authorized run.

A redacted graph inspection can establish wiring, but cannot recreate omitted widget values or original choice labels. The migration is not complete until both original local graphs are edited and tested. Do not replace the originals or claim output equivalence from this guide alone.

## Style cycling inside one true batch (Issue #6)

Keep the existing companion Style Reference Sets wired to **Style Preset
Switch**. Connect its new **Style Plan** output to Modal Generate's
`style_plan` input once. Existing Chara A/B routing remains unchanged.
There is no bank of preset sockets or separate selector on Modal Generate.

The existing Switch **choice** combo is the sole source of selection. A normal
scalar selection keeps the existing single-style path and noise behavior.
Choose **複数選択…**, click the connected preset titles in the desired order,
and Apply. The same combo persists the ordered list. Switch selection, Style2
and strength as usual without changing wires. The original three outputs keep
their indexes and work for single-style local workflows; multiple choices
require the new Style Plan connection (legacy IMAGE outputs are blocked rather
than silently picking one style).

For the standard Queue, the Bridge lowers a direct Switch-to-Modal link with
a literal ordered selection into internal lazy preset edges before prompt
validation. Neither the canvas nor its saved workflow is rewritten. Only the
required selected presets are evaluated, bounded by Batch Size and by actual
remaining Chara/Style reference budget. A known Style Reference Set's unused
reference2 edge is omitted when Style2 is literally OFF. Indirect links or
programmatically linked choice values can instead use the typed evaluated plan;
in that fallback, selected references may be evaluated locally before trimming
but only the retained references are transferred to Modal.

With batch size 4 and selected A, B, C, output rows use A, B, C, A.
The first three share initial noise derived from the normal seed; the fourth
uses a new deterministic pseudorandom seed. Each wrap starts a new seed.
Settings records resolved order and every cycle seed. Stochastic samplers
may inject additional noise during sampling.

Eight is the number of actual SnapRef **input references**, not output images.
Shared Chara references have priority (at least one style reference reserved).
Reserve reference1 for each selected active Style in click order before using
remaining slots for optional reference2, also in click order. With two shared
Chara pictures and four two-picture Styles, retain all four Styles with
reference counts 2, 2, 1, 1 instead of dropping the fourth Style. Drop trailing
Styles only if primary references alone exceed the shared budget; warn with
counts of omitted Chara pictures, Style2 pictures and whole Styles. Batch size
itself is unchanged. The NAS logs the integrated style plan (job ID, selected
and active slots, retained references, batch size and seed cycle count); the
durable request receipt remains the source of truth for actual submitted
references.

The GPU still reuses SnapRef's existing Mix engine and attention implementation
with a Bridge-owned, per-job row-class policy; no upstream files are modified.
A single Modal job calls the sampler once on the full latent batch; Init repeat
must be 0 or equal to Batch Size. An incompatible SnapRef factory or unknown
CFG layout is an explicit error. Actual GPU memory and speed must be validated
on the installed runtime. Install the corresponding Danbooru companion revision
and redeploy from Modal Setup if the worker runtime version changed.

## Video jobs (Issue #7)

**Modal Video I2V** generates a video from one picture: LoadImage -> Modal Video I2V -> SaveVideo,
with the standard Queue. Wan 2.2 I2V-A14B and MiniMax H3 are included. The Node:

- `video_model` lists every registered Adapter/Profile. ComfyUI's own DynamicCombo shows the fields
  of the selected one only and saves them as `video_model.<field>`. Fields, defaults and limits come
  from the Adapter's settings; a new registration needs no change in the Node or in JavaScript.
- `prompt` and `seed` are the same inputs for every model and keep their value and connection when
  the model changes. An Adapter receives them by having settings with these names, which therefore
  must have this meaning. All other fields belong to one choice, even under an equal name.
- While a workflow is open, ComfyUI remembers the values of the choices you switch away from. A
  saved workflow contains the selected choice only.
- An optional file shows `none`. A default file missing on the NAS remains selectable, because it
  may already be on the Modal Volume; otherwise the job is refused before a GPU starts.
- The GPU is the one selected in Modal Setup. `settings` is the same receipt as for images.

The parts:

- `modal_app/video_contract.py`: request version 2 (common job fields, task / adapter /
  profile / schema, and the Adapter's own typed settings). Image requests remain version 1,
  with the same wire form and digest. `request_digest` is the common entry for both.
- `modal_app/video_registry.py`: Task, Profile, the Adapter protocol, resolution and GPU
  eligibility. The same check runs on the NAS, at `reserve`, at `submit` before
  `begin_spawn`, and in the worker. A refusal carries one code (`request`, `runtime`,
  `unregistered`, `schema`, `settings`, `inputs`, `gpu`, `models`) and starts no GPU.
- `modal_app/video_adapters.py`: the bundled Adapters and the only list of runtime sources.
  A module named in `ADAPTER_MODULES` is registered, bundled and fingerprinted together.
- `modal_app/video_runtime.py`: what an Adapter's `generate()` receives, and the manifest
  measured from the finished file (size, frame rate, frame count, sound).

- `modal_app/video_wan22_i2v.py`: Wan 2.2 I2V-A14B. The profile `standard` has the values of the
  official ComfyUI workflow, at 832x480; `lightx2v-4steps` is that workflow's optional 4-step LoRA
  setting. Both run on H200 only and have not been run on a real GPU yet.
- `modal_app/video_minimax_h3.py`: MiniMax H3, first frame to video with stereo sound (FL2VA). One
  sampling pass, always 24 fps, `17k+5` frames, width and height in steps of 32. The profile
  `standard` has the values of the official ComfyUI workflow (1344x768, 124 frames, 20 steps);
  `turbo-8steps` is that workflow's optional Turbo LoRA. As in the official node, the picture is
  stretched to width x height, so choose its aspect ratio. The files are those of
  [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3); check the model's license
  before commercial use. H200 only and not run on a real GPU yet.

A fixed GPU tier that is not eligible is an error, never replaced. Auto uses the Adapter's own
GPU order; the image rule (L4 / A10) does not apply to videos.

The result stays a file. The NAS downloads it to a private `.part`, checks size and SHA-256,
publishes it under `integrated/videos/` next to the local receipt database, and only then
acknowledges it. A damaged download remains recoverable from the same job. Received videos are
removed after 30 days like image tensors; the receipt stays. Modal Recover Result handles
images only and refuses a video job before contacting Modal.

**Modal Recover Video** receives the video of an existing job: enter the job ID from the NAS log,
connect `video` to SaveVideo and use the standard Queue. It returns the same `video` and `settings`
as Modal Video I2V, never starts a GPU job, and refuses an image job before contacting Modal.
