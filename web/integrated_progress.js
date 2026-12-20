// Live remote status for the standard Queue. No extra cloud calls or workflow fields.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const widgets = new WeakMap();
const SETTING = "ModalBridge.showStepProgress";
let current = null;
let display = null;
let enabled = true;
let observer = null;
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
        return finalSteps ? `${prefix} · GPU ${detail.step}/${detail.total}` : (prefix || "Waiting");
    }
    if (!validSteps) {
        return "GPU sampling · waiting for steps";
    }
    const rate = Number.isFinite(detail.seconds_per_step) ? ` · ${detail.seconds_per_step.toFixed(1)}s/it` : "";
    const eta = Number.isFinite(detail.eta_s) && detail.step < detail.total ? ` · ETA ${Math.ceil(detail.eta_s)}s` : "";
    return `GPU ${detail.step}/${detail.total}${rate}${eta}`;
}

// ComfyUI frontend 1.61.x has no public extension slot in the inline
// Queue summary. Append our own element in its normal layout, not a fixed
// overlay, and never change the native percentages or controls.
function queueSummary() {
    for (const summary of document.querySelectorAll('[role="status"][aria-live="polite"][aria-atomic="true"]')) {
        // The native Queue summary has two groups: total progress and a
        // titled current-node label with its tabular percentage.
        if (summary.querySelector(':scope > div > span[title]') &&
            summary.querySelectorAll(':scope > div > span.tabular-nums').length === 2) {
            return summary;
        }
    }
    return null;
}
function showStatus() {
    if (!enabled || !current) {
        observer?.disconnect();
        observer = null;
        display?.remove();
        display = null;
        return;
    }
    if (!observer) {
        observer = new MutationObserver(() => {
            if (!display?.isConnected) showStatus();
        });
        observer.observe(document.body, { childList: true, subtree: true });
    }
    const summary = queueSummary();
    if (!summary) {
        // No native inline summary (focus mode, different layout, etc.).
        // Leave the node readout active rather than covering other UI.
        display?.remove();
        return;
    }
    if (!display) {
        display = document.createElement("span");
        display.id = "modal-bridge-step-progress";
        Object.assign(display.style, {
            marginInlineStart: "10px", color: "var(--fg-color, #eee)",
            fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap",
            flexShrink: "0",
        });
    }
    const stage = current.stage || current.state;
    const validSteps = Number.isInteger(current.step) && Number.isInteger(current.total)
        && current.total > 0 && current.step >= 0 && current.step <= current.total;
    const text = stage === "sampling" && validSteps ? `GPU ${current.step}/${current.total}`
        : stage === "sampling" ? "GPU step pending" : label(current);
    if (display.textContent !== text) display.textContent = text;
    display.title = label(current);
    if (display.parentNode !== summary) summary.appendChild(display);
}

function clearStatus(event) {
    const prompt = event.detail?.prompt_id;
    if (current && prompt != null && String(prompt) === String(current.prompt_id)) {
        current = null;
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
        tooltip: "Append remote GPU steps to the upper-right Queue progress summary.",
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
            current = null;
            showStatus();
        });
    },
});

