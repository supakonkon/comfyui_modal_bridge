"""Lower the fixed Style Plan link to lazy input edges in the queued API prompt.

The canvas remains untouched. Only explicit ordered choices on the companion
Style Preset Switch are lowered; indirect/programmatically linked choices
retain the typed plan fallback. No arbitrary nodes or executable code are read.
"""
from __future__ import annotations

import json
import re


def slot_for_style(key):
    if key == "Danbooru":
        return "style_preset_1"
    match = re.fullmatch(r"Artist([1-9][0-9]{0,3})", key)
    if match and int(match[1]) < 9999:
        return f"style_preset_{int(match[1]) + 1}"
    raise ValueError("Invalid Style preset key: " + str(key))


def selected_keys(value):
    if not isinstance(value, str) or not value.startswith("["):
        return None
    try:
        choices = json.loads(value)
    except ValueError:
        return None
    if not isinstance(choices, list) or not 1 <= len(choices) <= 256:
        return None
    keys = []
    for choice in choices:
        if choice == "Danbooru Direct":
            keys.append("Danbooru")
        elif isinstance(choice, str) and re.fullmatch(r"絵師[1-9][0-9]{0,3}", choice):
            keys.append("Artist" + choice[2:])
        else:
            return None
    if len(set(keys)) != len(keys):
        return None
    try:
        for key in keys:
            slot_for_style(key)
    except ValueError:
        return None
    return keys


def is_link(value, prompt):
    return (isinstance(value, list) and len(value) == 2 and
            isinstance(value[0], str) and value[0] in prompt and type(value[1]) is int)


def lower_style_switches(payload):
    prompt = payload.get("prompt")
    if not isinstance(prompt, dict):
        return payload
    rewritten = dict(prompt)
    for node_id, node in prompt.items():
        if not isinstance(node, dict) or node.get("class_type") != "ModalGenerate":
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        link = inputs.get("style_plan")
        if not is_link(link, prompt) or link[1] != 3:
            continue
        switch = prompt[link[0]]
        if not isinstance(switch, dict) or switch.get("class_type") != "AnimaStylePresetSwitch":
            continue
        source = switch.get("inputs", {})
        if not isinstance(source, dict):
            continue
        keys = selected_keys(source.get("choice"))
        if not keys:
            continue
        # The original choice widget remains serialized in the workflow.
        # Internal lazy socket edges exist only in the submitted API prompt.
        updated = {k: v for k, v in inputs.items() if k not in
                   ("style_plan", "style", "style_2", "style_selection", "style_use_second")
                   and not re.fullmatch(r"style_preset_[1-9][0-9]{0,3}", k)}
        slots = [slot_for_style(key) for key in keys]
        updated["style_selection"] = json.dumps(slots)
        updated["style_strength"] = source.get("style_strength", 1.0)
        updated["style_use_second"] = source.get("use_style2", False)
        for key, slot in zip(keys, slots):
            ref = source.get(key)
            if not is_link(ref, prompt):
                continue
            if key == "Danbooru":
                # Adapt the existing IMAGE special input to the same reference
                # pair contract. This node is internal to this queued prompt.
                helper = str(node_id) + ":modal-style-direct"
                while helper in rewritten:
                    helper += "_"
                rewritten[helper] = {"class_type": "AnimaStylePreset",
                                     "inputs": {"reference1": ref}}
                updated[slot] = [helper, 0]
            else:
                # Known Style Reference Sets can skip the unused reference2
                # producer completely when the switch's Style2 is literally OFF.
                # Never alter a shared source node in place.
                ref_node = prompt[ref[0]]
                ref_inputs = ref_node.get("inputs", {}) if isinstance(ref_node, dict) else {}
                if (source.get("use_style2", False) is False and ref[1] == 0 and
                        isinstance(ref_node, dict) and ref_node.get("class_type") == "AnimaStylePreset" and
                        isinstance(ref_inputs, dict) and "reference2" in ref_inputs):
                    helper = str(node_id) + ":modal-style-" + slot
                    while helper in rewritten:
                        helper += "_"
                    rewritten[helper] = {**ref_node, "inputs": {
                        k: v for k, v in ref_inputs.items() if k != "reference2"}}
                    updated[slot] = [helper, 0]
                else:
                    updated[slot] = ref
        rewritten[node_id] = {**node, "inputs": updated}
    return {**payload, "prompt": rewritten}


def register_style_prompt_handler():
    try:
        from server import PromptServer
    except ImportError:
        return
    instance = getattr(PromptServer, "instance", None)
    if instance is not None and lower_style_switches not in getattr(instance, "on_prompt_handlers", ()):
        instance.add_on_prompt_handler(lower_style_switches)
