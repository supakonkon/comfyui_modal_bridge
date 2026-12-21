# Saving image batches on the NAS

ComfyUI's standard Save Image supports date folders already: set its filename
prefix to `%year%-%month%-%day%/ComfyUI`. Its regular output is PNG.

For lossless still WebP and actual Style Plan ordering, replace the standard
Save Image with **Modal Save Image** (category Modal Bridge). Connect the
`images` output from Modal Generate directly to it. No additional wire or
Modal Deploy is required. Defaults:

- `date_folder=true`: local server date (YYYY-MM-DD), under the configured
  ComfyUI output directory.
- `filename_prefix={chara} - {style}`: use preset node titles, with numbered
  choice fallbacks where available. Literal text can be appended. For cycling
  styles the resolved request on the NAS provides the actual retained style
  sequence. Unknown names fall back to Chara/Style rather than guessing.
  Optional Init identity: `{init_sha\6} - {chara} - {style}` uses the first six
  hex digits of the existing resolved `assets.init_image.id` (SHA-256 of the
  canonical input tensor, not the source file or compressed transport bytes).
  `{init_sha}` expands all 64 digits; `{init_sha\N}` supports 1–64 digits.
  The same Init image ID applies to the entire batch, including style cycling.
  Disabled Init becomes `NoInit`; unavailable/invalid identity becomes
  `InitUnknown`. The default prefix is unchanged. Short prefixes are for
  display/grouping, not guaranteed-unique keys.
- `format=webp_lossless`: one still WebP per batch image, preserving the native
  ComfyUI prompt and workflow EXIF convention. PNG is also available.

The companion Danbooru Anima Prompt queue extension interprets the existing
native toolbar count as Modal Generate batch_size on full workflows containing
a connected enabled Modal Generate. The native queue receives one request.
The toolbar takes precedence over the node's Batch Size value and Init Repeat;
canvas fields and saved workflow links are not rewritten. Non-Modal workflows,
partial execution and deliberate Danbooru Queue Each retain their queue
semantics (Queue Each gets the requested image batch per selection).

## Converting existing PNGs

On Windows, place both tools/png_to_webp.cmd and tools/png_to_webp.py in the
root of the output network folder. Python 3 and current Pillow with WebP support
are required (install with `py -3 -m pip install -U Pillow` if needed). Do not
run against a directory actively being written. Double-click the CMD, or invoke
it with `--dry-run` to list eligible files without writing/deleting anything.

Recursively converts still, at most 8-bit PNGs, excludes symlinks/junctions,
compares decoded pixels including transparent RGB, keeps ICC/XMP, stores
original PNG ancillary chunks in EXIF, and preserves ComfyUI prompt/workflow
and SwarmUI parameters. PNG removal occurs only after verified, non-overwriting
WebP publication. Collisions, unsupported files and failed verification keep
the PNG. The original PNG bitstream is not preserved. Output modification
timestamps are preserved. No NAS datasets, snapshots, permissions or paths
are changed.
