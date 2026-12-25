"""Output regressions: real Pillow codec, no ComfyUI/GPU/Modal."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from output_save import atomic_image, clean_filename, metadata, resolved_names  # noqa: E402


def node(cls, inp, title=None):
    return {"class_type": cls, "inputs": inp, "_meta": {"title": title or cls}}


def test_names_follow_actual_retained_style_order_and_two_chars():
    p = {
        "save": node("ModalSaveImage", {"images": ["g", 0]}),
        "g": node("ModalGenerate", {"character": ["router", 0],
                                    "style_preset_2": ["s1", 0], "style_preset_4": ["s3", 0]}),
        "router": node("AnimaCharaPairRouter", {"A": ["ca", 0], "B": ["cb", 0]}),
        "ca": node("AnimaCharaPresetSwitch", {"choice": "Chara 1", "Chara1": ["p1", 0]}),
        "cb": node("AnimaCharaPresetSwitch", {"choice": "Chara 2", "Chara2": ["p2", 0]}),
        "p1": node("AnimaCharaPreset", {}, "霊夢"),
        "p2": node("AnimaCharaPreset", {}, "魔理沙"),
        "s1": node("AnimaStylePreset", {}, "Painter A"),
        "s3": node("AnimaStylePreset", {}, "Painter C"),
    }
    # Style 2 was dropped by the actual reference budget. Do not label from
    # the original list, and do not name all four files with the first style.
    settings = {"request": {"snapref": {"enabled": True, "style_strength": 1, "two_characters": True},
                            "init": {"enabled": True}, "assets": {"init_image": {"id": "a1b2c3" + "d" * 58}},
                            "style_batch": {"styles": [{"slot": "style_preset_4"}, {"slot": "style_preset_2"}]}},
                "result_shape": [4, 4, 4, 3]}
    def read(jid):
        assert jid == hashlib.sha256(b"prompt:g").hexdigest()
        return json.dumps(settings)
    aid = settings["request"]["assets"]["init_image"]["id"]
    labels = resolved_names(p, "save", 4, read, "prompt")
    assert labels == [
        ("霊夢 + 魔理沙", "Painter C", aid), ("霊夢 + 魔理沙", "Painter A", aid),
        ("霊夢 + 魔理沙", "Painter C", aid), ("霊夢 + 魔理沙", "Painter A", aid)]
    assert clean_filename(r"{init_sha\6} - {chara} - {style}", *labels[0]) == "a1b2c3 - 霊夢 + 魔理沙 - Painter C"
    assert resolved_names(p, "save", 3, read, "prompt") == [("Chara", "Style", None)] * 3


def test_single_style_fixed_plan_and_no_style():
    p = {"save": node("ModalSaveImage", {"images": ["g", 0]}),
         "g": node("ModalGenerate", {"style_plan": ["s", 3]}),
         "s": node("AnimaStylePresetSwitch", {"choice": "絵師1", "Artist1": ["a", 0]}),
         "a": node("AnimaStylePreset", {}, "Artist A")}
    settings = {"request": {"snapref": {"enabled": True, "style_strength": 1}, "init": {"enabled": False}},
                "result_shape": [1, 8, 8, 3]}
    assert resolved_names(p, "save", 1, lambda _: json.dumps(settings), "p") == [("Chara", "Artist A", "")]
    settings["request"]["snapref"]["style_strength"] = 0
    assert resolved_names(p, "save", 1, lambda _: json.dumps(settings), "p") == [("Chara", "NoStyle", "")]


def test_lossless_stills_keep_pixels_and_native_metadata_without_overwrite(tmp_path):
    data = np.arange(12 * 9 * 4, dtype=np.uint8).reshape(12, 9, 4)
    data[0, 0] = [31, 72, 128, 0]
    im = Image.fromarray(data)
    prompt = {"1": {"class_type": "Test", "inputs": {"text": "日本語"}}}
    workflow = {"nodes": [{"id": 1, "pos": [12, 34]}]}
    png, exif = metadata(prompt, {"workflow": workflow})
    for fmt in ("webp", "png"):
        existing = tmp_path / ("same_00001_." + fmt)
        existing.write_bytes(b"untouched")
        names = [atomic_image(im, tmp_path, "same", 1, fmt, png, exif) for _ in range(2)]
        assert names == ["same_00002_." + fmt, "same_00003_." + fmt]
        assert existing.read_bytes() == b"untouched"
        for name in names:
            with Image.open(tmp_path / name) as saved:
                assert saved.n_frames == 1
                assert saved.convert("RGBA").tobytes() == im.tobytes()
                if fmt == "webp":
                    tags = saved.getexif()
                    assert json.loads(tags[0x0110].split(":", 1)[1]) == prompt
                    assert json.loads(tags[0x010F].split(":", 1)[1]) == workflow
                else:
                    assert json.loads(saved.info["prompt"]) == prompt
                    assert json.loads(saved.info["workflow"]) == workflow
    assert not list(tmp_path.glob(".modal-save-*"))


def test_smb_safe_leaf_and_metadata_opt_out():
    name = clean_filename("{chara} - {style} extra", "../name", "a:b*?\\" + "長" * 100)
    assert len(name.encode("utf-8")) <= 170
    assert not any(c in name for c in '/\\:*?')
    assert clean_filename("CON", "", "") == "_CON"
    _, exif = metadata({"a": "b"}, {"workflow": {"x": "y"}}, True)
    assert not exif


def test_init_filename_tokens_and_backwards_compatibility():
    aid = "abc12345" + "f" * 56
    assert clean_filename(r"{init_sha\6} - {chara} - {style}", "Alice", "Style", aid) == "abc123 - Alice - Style"
    assert clean_filename(r"{init_sha\8}", "", "", aid) == "abc12345"
    assert clean_filename(r"{init_sha\64}", "", "", aid) == aid
    assert clean_filename("{init_sha}", "", "", aid) == aid
    assert clean_filename(r"{init_sha\6} - {chara}", "Alice", "", "") == "NoInit - Alice"
    assert clean_filename(r"{init_sha\6} - {chara}", "Alice", "", None) == "InitUnknown - Alice"
    assert clean_filename(r"{init_sha\6}", "", "", "not-a-sha") == "InitUnknown"
    assert clean_filename("{chara} - {style}", "Alice", "Painter", aid) == "Alice - Painter"
    assert clean_filename("{chara} - {style}", "{style}", "Painter", aid) == "{style} - Painter"


def test_init_identity_uses_image_asset_not_mask_or_job_hash():
    p = {"save": node("ModalSaveImage", {"images": ["g", 0]}), "g": node("ModalGenerate", {})}
    settings = {"request": {"init": {"enabled": True},
                            "assets": {"init_image": {"id": "1" * 64}, "init_mask": {"id": "2" * 64}}},
                "result_shape": [1, 8, 8, 3]}
    assert resolved_names(p, "save", 1, lambda _: json.dumps(settings), "p")[0][2] == "1" * 64
    settings["request"]["assets"].pop("init_image")
    assert resolved_names(p, "save", 1, lambda _: json.dumps(settings), "p")[0][2] is None
    settings["request"]["init"]["enabled"] = False
    assert resolved_names(p, "save", 1, lambda _: json.dumps(settings), "p")[0][2] == ""
