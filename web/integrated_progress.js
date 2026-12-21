// Live remote status for the standard Queue. No extra cloud calls or workflow fields.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const widgets = new WeakMap();
const SETTING = "ModalBridge.showStepProgress";
let current = null;
let display = null;
let enabled = true;
let observer = null;
let hidden = [];
let staleTimer = null;
let stale = false;
const STALE_MS = 12000;
const stageNames = {
    preparing: "Preparing assets/models",
    submitting: "Submitting",
    queued: "Waiting for GPU",
    running: "GPU running · waiting for progress",
    bootstrap: "Starting worker",
    unet: "Loading UNET",
    clip: "Loading CLIP",
    vae: "Loading VAE",
    snapref: "Applying SnapRef",
    conditioning: "Encoding prompts",
    init_encode: "Encoding Init",
    sampling: "Sampling",
    decode: "Decoding",
    result_encode: "Encoding result",
    persisting: "Persisting result",
    completed: "Result ready",
    fetching: "Receiving result",
    received: "Received",
    failed: "Stopped / failed",
    cancelled: "Cancelled",
    unknown: "Waiting for status",
};

function label(detail) {
    const stage = detail.stage || detail.state;
    const prefix = stageNames[stage] || (stage?.startsWith("lora_") ? "Loading LoRA" : stage);
    const validSteps = Number.isInteger(detail.step) && Number.isInteger(detail.total)
        && detail.total > 0 && detail.step >= 0 && detail.step <= detail.total;
    if (stage !== "sampling") {
        // The worker carries the last real count into its post-sampling stages.
        const finalSteps = validSteps && detail.step === detail.total
            && ["decode", "result_encode", "persisting"].includes(stage);
        return finalSteps ? `${prefix} · Step ${detail.step}/${detail.total}` : (prefix || "Waiting");
    }
    if (!validSteps) {
        return "Sampling · awaiting Step";
    }
    const rate = Number.isFinite(detail.seconds_per_step) ? ` · ${detail.seconds_per_step.toFixed(1)}s/it` : "";
    const eta = Number.isFinite(detail.eta_s) && detail.step < detail.total ? ` · ETA ${Math.ceil(detail.eta_s)}s` : "";
    return `Step ${detail.step}/${detail.total}${rate}${eta}`;
}

// Replace only the native current-node label/percentage while this
// remote node is active. Preserve the Queue total and every control.
// A compact temporary top-right readout is a fallback when the summary
// is absent or ComfyUI changes its DOM, not a permanent progress panel.
function queueSummary() {
    for (const summary of document.querySelectorAll('[role="status"][aria-live="polite"][aria-atomic="true"]')) {
        const title = summary.querySelector(':scope > div > span[title]');
        const row = title?.parentElement;
        const percent = row?.querySelector(':scope > span.tabular-nums');
        if (row && percent && summary.querySelectorAll(':scope > div > span.tabular-nums').length >= 2) {
            return { row, title, percent };
        }
    }
    return null;
}
function restoreNative() {
    for (const [el, old] of hidden) el.style.display = old;
    hidden = [];
}
function hideNative(elements) {
    if (hidden.length && hidden.every(([el], i) => el === elements[i])) return;
    restoreNative();
    hidden = elements.map(el => [el, el.style.display]);
    for (const [el] of hidden) el.style.display = "none";
}
function showStatus() {
    if (!enabled || !current) {
        observer?.disconnect();
        observer = null;
        restoreNative();
        display?.remove();
        display = null;
        return;
    }
    if (!observer) {
        observer = new MutationObserver(() => showStatus());
        observer.observe(document.body, { childList: true, subtree: true });
    }
    const summary = queueSummary();
    if (!display) {
        display = document.createElement("span");
        display.id = "modal-bridge-step-progress";
        Object.assign(display.style, {
            color: "var(--fg-color, #eee)", fontVariantNumeric: "tabular-nums",
            whiteSpace: "nowrap", flexShrink: "0", pointerEvents: "none",
        });
    }
    const stage = current.stage || current.state;
    const validSteps = Number.isInteger(current.step) && Number.isInteger(current.total)
        && current.total > 0 && current.step >= 0 && current.step <= current.total;
    const status = stage === "sampling" && validSteps ? `Step ${current.step}/${current.total}`
        : label(current);
    const value = stale ? `${status} · status stale` : status;
    if (display.textContent !== value) display.textContent = value;
    display.title = label(current) + (stale ? " · no recent status observation" : "");
    if (summary) {
        hideNative([summary.title, summary.percent]);
        Object.assign(display.style, { position: "", top: "", right: "", padding: "",
            background: "", borderRadius: "", zIndex: "", marginInlineStart: "0" });
        if (display.parentNode !== summary.row) summary.row.appendChild(display);
    } else {
        restoreNative();
        Object.assign(display.style, {
            position: "fixed", top: "52px", right: "16px", padding: "6px 10px",
            background: "var(--comfy-menu-bg, #25272a)", borderRadius: "6px",
            zIndex: "1000", marginInlineStart: "0",
        });
        if (display.parentNode !== document.body) document.body.appendChild(display);
    }
}
function markStale() {
    stale = true;
    showStatus();
}
function heartbeat() {
    clearTimeout(staleTimer);
    stale = false;
    staleTimer = setTimeout(markStale, STALE_MS);
}

function clearStatus(event) {
    const prompt = event.detail?.prompt_id;
    if (current && prompt != null && String(prompt) === String(current.prompt_id)) {
        current = null;
        clearTimeout(staleTimer);
        stale = false;
        showStatus();
    }
}

app.registerExtension({
    name: "ModalBridge.IntegratedProgress",
    settings: [{
        id: SETTING,
        name: "Show GPU step progress",
        category: ["Modal Bridge", "General", "Show GPU step progress"],
        type: "boolean",
        defaultValue: true,
        tooltip: "Show actual remote sampler steps instead of an estimated phase percentage.",
        onChange(value) {
            enabled = value !== false;
            showStatus();
        },
    }],
    nodeCreated(node) {
        if (node.constructor?.comfyClass !== "ModalGenerate"
            && node.comfyClass !== "ModalGenerate" && node.type !== "ModalGenerate") return;
        if (widgets.has(node)) return;
        const widget = node.addWidget("text", "Remote progress", "Idle", () => {}, { serialize: false });
        widget.disabled = true;
        widget.serialize = false;
        widgets.set(node, widget);
    },
    setup() {
        enabled = app.extensionManager.setting.get(SETTING) !== false;
        api.addEventListener("modal_bridge.integrated_progress", (event) => {
            const detail = event.detail;
            if (!detail || detail.prompt_id == null || detail.node == null || detail.state === "style_warning") return;
            // Top-level status is independent of canvas visibility and node lookup.
            if (["received", "failed", "cancelled"].includes(detail.state)) {
                clearStatus(event);
            } else {
                current = detail;
                heartbeat();
                showStatus();
            }
            const node = app.graph?.getNodeById(detail.node);
            const widget = node && widgets.get(node);
            if (!widget) return;
            widget.value = label(detail);
            node.setDirtyCanvas(true, true);
        });
        for (const name of ["execution_success", "execution_error", "execution_interrupted"]) {
            api.addEventListener(name, clearStatus);
        }
        api.addEventListener("reconnecting", () => {
            if (current) markStale();
        });
    },
});

