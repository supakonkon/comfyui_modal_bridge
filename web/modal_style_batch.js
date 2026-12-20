// Ordered style-preset multi-selection on the existing Modal Generate node.
// The legacy style/style_2 sockets remain the path when the selection is empty.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const SLOT = /^style_preset_([1-9][0-9]{0,3})$/;
const getWidget = (node, name) => node.widgets?.find(w => w.name === name);
const installed = new WeakMap();
const slotNumber = name => Number(SLOT.exec(name || "")?.[1] || 0);

function selection(node) {
    try {
        const raw = JSON.parse(getWidget(node, "style_selection")?.value || "[]");
        return Array.isArray(raw) ? raw.filter(x => typeof x === "string" && SLOT.test(x)) : [];
    } catch {
        return [];
    }
}
function entries(node) {
    return (node.inputs || []).map((input, index) => ({ input, index, n: slotNumber(input.name) }))
        .filter(e => e.n).sort((a, b) => a.n - b.n);
}
function label(node, entry) {
    const source = node.getInputNode?.(entry.index);
    const name = String(source?.title || "").trim();
    return name ? entry.n + ": " + name : "Style " + entry.n;
}
function ensureSpare(node) {
    const slots = entries(node);
    const last = slots.at(-1);
    if (!last || (last.input.link != null && last.n < 9999)) {
        node.addInput("style_preset_" + (last ? last.n + 1 : 1), "ANIMA_STYLE_REF");
    }
}
function updateLabel(node, state) {
    const chosen = selection(node);
    const linked = entries(node).filter(e => e.input.link != null);
    const labels = new Map(linked.map(e => [e.input.name, label(node, e)]));
    const missing = chosen.some(k => !labels.has(k));
    state.button.name = chosen.length ? "Styles (" + chosen.length + "): " +
        chosen.slice(0, 3).map(k => labels.get(k) || k).join(" → ").slice(0, 60) + (chosen.length > 3 ? " …" : "") : "Style 循環を選択（空＝従来）";
    if (missing) state.button.name += " ⚠ 未接続";
    if (state.warning) state.button.name += " ⚠ 8枚上限";
    node.setDirtyCanvas?.(true, true);
}
function choose(node, state) {
    const raw = getWidget(node, "style_selection");
    if (!raw) return;
    const connected = entries(node).filter(e => e.input.link != null);
    const chosen = selection(node).filter(k => connected.some(e => e.input.name === k));
    const dialog = document.createElement("dialog");
    Object.assign(dialog.style, { background: "var(--comfy-menu-bg, #20232b)", color: "var(--fg-color, #eee)",
        border: "1px solid #666", borderRadius: "10px", padding: "18px", minWidth: "min(420px, 85vw)",
        maxWidth: "85vw", maxHeight: "80vh", overflow: "auto" });
    const title = document.createElement("h3");
    title.textContent = "Style 循環選択";
    const note = document.createElement("p");
    note.textContent = "クリックした順に使用します。選択なしは既存の単一Style入力です。";
    const order = document.createElement("p");
    const list = document.createElement("div");
    Object.assign(list.style, { display: "flex", flexDirection: "column", gap: "5px" });
    const footer = document.createElement("div");
    Object.assign(footer.style, { display: "flex", gap: "8px", justifyContent: "flex-end", marginTop: "12px" });
    const btn = (name, fn) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = name;
        b.onclick = fn;
        return b;
    };
    const redraw = () => {
        list.replaceChildren();
        const names = chosen.map(k => label(node, connected.find(e => e.input.name === k)));
        order.textContent = names.length ? names.join(" → ") + " → " + names[0] : "単一Style";
        for (const entry of connected) {
            const k = entry.input.name, i = chosen.indexOf(k);
            const b = btn((i < 0 ? "＋ " : (i + 1) + ". ") + label(node, entry), () => {
                const pos = chosen.indexOf(k);
                if (pos >= 0) chosen.splice(pos, 1);
                else if (chosen.length < 256) chosen.push(k);
                redraw();
            });
            b.setAttribute("aria-pressed", String(i >= 0));
            b.style.textAlign = "left";
            b.style.background = i >= 0 ? "rgba(78, 142, 207, .35)" : "";
            list.append(b);
        }
        if (!connected.length) list.textContent = "Style Reference Set を style_preset 入力へ接続してください。";
    };
    footer.append(btn("選択解除", () => { chosen.length = 0; redraw(); }),
        btn("キャンセル", () => dialog.close()), btn("適用", () => {
            raw.value = JSON.stringify(chosen);
            raw.callback?.(raw.value);
            state.warning = "";
            updateLabel(node, state);
            dialog.close();
        }));
    dialog.append(title, note, order, list, footer);
    dialog.addEventListener("close", () => dialog.remove(), { once: true });
    document.body.append(dialog);
    redraw();
    dialog.showModal();
}
app.registerExtension({
    name: "ModalBridge.StyleBatch",
    nodeCreated(node) {
        if (![node.comfyClass, node.constructor?.comfyClass, node.type].includes("ModalGenerate") || installed.has(node)) return;
        const raw = getWidget(node, "style_selection");
        if (!raw) return;
        // Preserve the native string widget's serialized value. The button is
        // only presentation; old workflows and API prompts use the same input.
        raw.type = "hidden";
        raw.computeSize = () => [0, -4];
        const state = { warning: "", button: null };
        state.button = node.addWidget("button", "Style 循環を選択", null, () => choose(node, state), { serialize: false });
        state.button.serialize = false;
        installed.set(node, state);
        const changed = node.onConnectionsChange;
        node.onConnectionsChange = function(...args) {
            const result = changed?.apply(this, args);
            if (!app.configuringGraph) {
                ensureSpare(this);
                updateLabel(this, state);
            }
            return result;
        };
        const configured = node.onAfterGraphConfigured;
        node.onAfterGraphConfigured = function(...args) {
            const result = configured?.apply(this, args);
            ensureSpare(this);
            updateLabel(this, state);
            return result;
        };
        if (!app.configuringGraph) ensureSpare(node);
        updateLabel(node, state);
    },
    setup() {
        api.addEventListener("modal_bridge.integrated_progress", event => {
            const detail = event.detail;
            if (detail?.state !== "style_warning" || !detail.message) return;
            console.warn("[Modal Bridge]", detail.message);
            const node = app.graph?.getNodeById(detail.node);
            const state = node && installed.get(node);
            if (state) {
                state.warning = detail.message;
                updateLabel(node, state);
            }
            app.extensionManager?.toast?.add?.({
                severity: "warn", summary: "SnapRef reference limit", detail: detail.message,
                life: 10000,
            });
        });
    },
});
