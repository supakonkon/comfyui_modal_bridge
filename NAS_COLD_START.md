# NAS cold-start transport (0.8.63+supakon.1)

The NAS remains the control plane; a GPU worker is allocated only for a submitted workflow. Existing GPU tiers, worker timeout, model Volume, output protocol and scaledown window are unchanged.

- `nas_fast_path`: opt in to a five-minute authenticated health/manifest cache and job-scoped binary input staging. Deploys invalidate the cache; node deployment plans are revalidated. Model presence checks remain live. This switch requires a matching deployed Bridge version, app, Volume and GPU mapping before staging inputs.
- `nas_direct_sdk`: additionally invoke the existing GPU/CPU worker through the Modal SDK instead of the HTTP /run dispatcher. It uses the existing job Dict and atomic call reservation. A lost response is unknown; there is no automatic second spawn or fallback after reservation.
- Input assets are stored under `_outputs/<job_id>/_inputs/<sha256>` and covered by existing job/orphan garbage collection. Content hashes are checked on the worker; input filenames are unchanged. Repeated content can benefit from the Volume upload backend's deduplication; cross-job upload savings require measurement.
- Performance traces are emitted to existing NAS and Modal logs. Worker progress is a first-progress event, not an exact GPU kernel timestamp.
- Both optimization switches are off by default until explicitly enabled in the existing server-side config. No UI, Compose, model, GPU or credential changes are necessary. The updated cloud worker requires a matching deployment before activation.

Run the existing compile and regression suite before production activation. Confirm the configured Modal SDK and HTTP endpoint identify the same application. Test one cold workflow, then repeat it with unchanged reference images, compare timings and output behavior, and exercise cancellation/unknown response handling. Do not resubmit an unknown job with a new ID.
