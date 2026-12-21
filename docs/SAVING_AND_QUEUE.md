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
