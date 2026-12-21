import importlib.util
import json
from pathlib import Path

from PIL import Image, PngImagePlugin
import pytest

spec = importlib.util.spec_from_file_location(
    "png_to_webp", Path(__file__).resolve().parents[1] / "tools" / "png_to_webp.py"
)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


def test_exact_pixels_and_comfy_swarm_metadata(tmp_path):
    path = tmp_path / "image.png"
    img = Image.new("RGBA", (2, 1))
    img.putdata([(12, 34, 56, 0), (255, 16, 7, 123)])
    info = PngImagePlugin.PngInfo()
    info.add_text("workflow", json.dumps({"nodes": [{"title": "霊夢"}]}))
    info.add_text("prompt", '{"1":{"class_type":"Test"}}')
    info.add_itxt("parameters", "テスト")
    img.save(path, pnginfo=info)
    converter.convert(path)
    assert not path.exists()
    with Image.open(path.with_suffix(".webp")) as result:
        assert result.convert("RGBA").tobytes() == img.tobytes()
        exif = result.getexif()
        assert json.loads(exif[0x010F].removeprefix("workflow:"))["nodes"][0]["title"] == "霊夢"
        assert json.loads(exif[0x0110].removeprefix("prompt:"))["1"]["class_type"] == "Test"
        assert exif.get_ifd(0x8769)[0x9286] == b"UNICODE\x00" + "テスト".encode("utf-16-le")
        assert exif[0x010D].startswith("PNGChunks:")
    assert not list(tmp_path.glob("*.tmp"))


def test_collision_and_high_depth_preserve_source(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (1, 1)).save(path)
    dest = path.with_suffix(".webp")
    dest.write_bytes(b"existing")
    with pytest.raises(converter.Skip):
        converter.convert(path)
    assert path.exists() and dest.read_bytes() == b"existing"
    high = tmp_path / "high.png"
    Image.new("I;16", (1, 1), 300).save(high)
    with pytest.raises(converter.Skip):
        converter.convert(high)
    assert high.exists() and not high.with_suffix(".webp").exists()


def test_broken_source_and_dry_run(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"broken")
    with pytest.raises(converter.Skip):
        converter.convert(bad)
    assert bad.exists()
    path = tmp_path / "good.png"
    Image.new("RGB", (1, 1)).save(path)
    converter.convert(path, dry_run=True)
    assert path.exists() and not path.with_suffix(".webp").exists()
