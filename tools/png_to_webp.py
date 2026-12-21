"""Convert still 8-bit PNGs in place. Delete only after verified publication."""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import stat
import sys
import uuid

from PIL import Image, features


class Skip(Exception):
    pass


def ancillary(path):
    """Keep original non-pixel chunks as recoverable metadata."""
    result = []
    with path.open("rb") as stream:
        if stream.read(8) != b"\x89PNG\r\n\x1a\n":
            raise Skip("not a PNG")
        while True:
            header = stream.read(8)
            if len(header) != 8:
                raise Skip("invalid PNG header")
            size = int.from_bytes(header[:4], "big")
            kind = header[4:]
            if kind == b"IDAT":
                stream.seek(size + 4, os.SEEK_CUR)
                continue
            if size > 32 * 1024 * 1024:
                raise Skip("oversized metadata")
            data = stream.read(size)
            crc = stream.read(4)
            if len(data) != size or len(crc) != 4:
                raise Skip("truncated PNG")
            if kind == b"IHDR":
                if len(data) != 13 or data[8] > 8:
                    raise Skip("16-bit/unsupported PNG")
            elif kind in (b"acTL", b"fcTL", b"fdAT"):
                raise Skip("animated PNG")
            elif kind == b"IEND":
                return result
            else:
                result.append([kind.decode("ascii"), base64.b64encode(data).decode("ascii")])


def fingerprint(path):
    s = path.lstat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def is_link(path):
    s = path.lstat()
    return path.is_symlink() or bool(
        getattr(s, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def set_tag(exif, key, value):
    if key in exif and exif[key] != value:
        raise Skip(f"conflicting EXIF tag {key:#x}")
    exif[key] = value


def encode_metadata(source, chunks):
    exif = source.getexif()
    texts = dict(source.text)
    if chunks:
        set_tag(exif, 0x010D, "PNGChunks:" + json.dumps(chunks, separators=(",", ":")))
    for key, tag in (("prompt", 0x0110), ("workflow", 0x010F)):
        if key in texts:
            try:
                value = json.loads(texts[key])
            except (TypeError, ValueError) as exc:
                raise Skip(f"invalid {key} JSON") from exc
            set_tag(exif, tag, key + ":" + json.dumps(value, ensure_ascii=True))
    if "parameters" in texts:
        # SwarmUI / Stable Diffusion WebP user comment convention.
        ifd = exif.get_ifd(0x8769)
        set_tag(ifd, 0x9286, b"UNICODE\x00" + texts["parameters"].encode("utf-16-le"))
        exif[0x8769] = ifd
    kwargs = {}
    if source.info.get("icc_profile"):
        kwargs["icc_profile"] = source.info["icc_profile"]
    elif (source.info.get("gamma") not in (None, 0.45455)
          or ("chromaticity" in source.info and "srgb" not in source.info)):
        raise Skip("nonstandard color space without ICC")
    xmp = source.info.get("xmp") or texts.get("XML:com.adobe.xmp")
    if xmp:
        kwargs["xmp"] = xmp.encode("utf-8") if isinstance(xmp, str) else xmp
    return exif, kwargs


def check_metadata(image, exif, kwargs):
    actual = image.getexif()
    for key in (0x010D, 0x010F, 0x0110):
        if key in exif and actual.get(key) != exif[key]:
            raise ValueError(f"metadata verification failed: {key:#x}")
    if 0x8769 in exif:
        expected = exif.get_ifd(0x8769)
        if 0x9286 in expected and actual.get_ifd(0x8769).get(0x9286) != expected[0x9286]:
            raise ValueError("user comment verification failed")
    for key, value in kwargs.items():
        if image.info.get(key) != value:
            raise ValueError(f"metadata verification failed: {key}")


def convert(path, dry_run=False):
    dest = path.with_suffix(".webp")
    if is_link(path):
        raise Skip("link/reparse point")
    if os.path.lexists(dest):
        raise Skip("WebP already exists")
    before = fingerprint(path)
    times = path.stat()
    chunks = ancillary(path)
    with Image.open(path) as source:
        source.verify()
    with Image.open(path) as source:
        if source.format != "PNG" or source.n_frames != 1:
            raise Skip("not a still PNG")
        source.load()
        mode = "RGBA" if "A" in source.getbands() or "transparency" in source.info else "RGB"
        rgba = source.convert(mode)
        exif, kwargs = encode_metadata(source, chunks)
    if dry_run:
        return
    tmp = path.with_name(".png-webp-" + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as stream:
            rgba.save(stream, "WEBP", lossless=True, quality=80, method=4, exact=True,
                      exif=exif, **kwargs)
            stream.flush()
            os.fsync(stream.fileno())
        with Image.open(tmp) as result:
            result.load()
            if (result.format != "WEBP" or result.n_frames != 1 or result.size != rgba.size
                    or result.convert(mode).tobytes() != rgba.tobytes()):
                raise ValueError("pixel verification failed")
            check_metadata(result, exif, kwargs)
        os.utime(tmp, ns=(times.st_atime_ns, times.st_mtime_ns))
        if fingerprint(path) != before:
            raise Skip("source changed during conversion")
        # Windows rename fails if the destination exists (including SMB).
        # POSIX rename could overwrite; use exclusive hard-link publication.
        if os.name == "nt":
            os.rename(tmp, dest)
        else:
            os.link(tmp, dest)
        if fingerprint(path) != before:
            raise Skip("source changed; both files retained")
        path.unlink()
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not features.check("webp"):
        parser.error("Pillow with WebP support required")
    if not args.root.is_dir():
        parser.error("root directory does not exist")
    done = skipped = failed = 0
    print("ROOT:", args.root, flush=True)
    def walk_error(exc):
        nonlocal failed
        failed += 1
        print("ERROR", exc, flush=True)

    for folder, dirs, files in os.walk(args.root, followlinks=False, onerror=walk_error):
        safe_dirs = []
        for name in dirs:
            try:
                if not is_link(Path(folder) / name):
                    safe_dirs.append(name)
            except OSError as exc:
                walk_error(exc)
        dirs[:] = safe_dirs
        for name in files:
            if not name.lower().endswith(".png"):
                continue
            path = Path(folder) / name
            try:
                convert(path, args.dry_run)
                done += 1
                print("PLAN" if args.dry_run else "OK", path, flush=True)
            except Skip as exc:
                skipped += 1
                print("SKIP", path, "-", exc, flush=True)
            except Exception as exc:
                failed += 1
                print("ERROR", path, "-", exc, flush=True)
    print(f"converted/planned={done} skipped={skipped} errors={failed}", flush=True)
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
