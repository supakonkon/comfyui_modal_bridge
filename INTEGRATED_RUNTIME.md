# Integrated runtime migration

The validated headless probe is the basis for the fixed generation runtime. Existing RunModal remains available. These modules are not yet exposed as a deployed endpoint or registered UI node; wire them only after the durable job/asset controller is in place.

Current NAS Compose 0.48.2b contains startup reconciliation of routes.py, web/modal_bridge.js, node_sync.py, config.py and modal_volume.py. It rejects unknown source fingerprints and versions other than 0.8.60. Before installing this branch, migrate the reviewed English logs/UI, single-run seed randomization, legacy SaveImage preview registration/verification, JST completion-date outputs, and Danbooru history preparation/accepted-job recording into tracked source. Do not remove the existing guard until the replacement source and Compose are deployed together. Preserve all mounts, CPU dependencies, UID/GID and VPN routing. Do not publish the user's Compose or workflow exports.

Priority: working integrated queue path, persistent asset cache, cross-container exclusion, durable job reservation/recovery and setup integration first. Same-seed legacy comparison and individual eight-reference, two-character, Init and LoRA GPU experiments follow implementation; these remain functional requirements.

## Companion history integration

Use the matching `feature/integrated-modal-runtime` branch of ComfyUI-Danbooru-Anima-Prompt, based on the installed fda7363 version. It supplies modal_history_for and defers history for active integrated dependencies. No change to ordinary local history or the legacy archive contract is intended. Multi-output graphs that add a lazy edge to a browser already evaluated for another independent output in the same prompt still need provenance regression coverage. Never count inactive presets by scanning the entire workflow. Run `python tests/test_integrated_runtime.py` before deploying. Compose must no longer run the 0.8.60 reconciliation script. Preserve the local generated deployment manifests (_custom_nodes_data.py, _local_nodes_data.py, extra_model_paths.yaml) rather than replacing them from Git.

## CI and recovery

The existing push/PR CI runs the new CPU regression tests along with the old suite. Execution tests run in a network namespace with only loopback and a clean environment; dependency installation is a separate step. No Modal credentials, deploy, remote, spawn or GPU are used by CI. Actual cloud verification is a separate explicitly authorized activity and is not part of the automatic suite.

For an ambiguous or interrupted job, the NAS log contains the integrated job ID. Modal Recover Result can be connected directly to SaveImage/PreviewImage and given that ID. It reads an acknowledged local tensor without contacting Modal when available; otherwise it can observe status, fetch a completed tensor and acknowledge receipt through the existing CPU coordinator. It never reserves, stages or submits GPU work. This is an operational recovery path, not an automated paid test. A stuck coordinator lock still fails closed; do not clear a lock merely because its age is large.
