// Live remote status for the standard Queue. No extra cloud calls or workflow fields.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const widgets = new WeakMap();
const SETTING = "ModalBridge.showStepProgress";
let current = null;
let display = null;
let enabled = true;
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

function showStatus() {
    if (!enabled || !current) {
        if (display) display.hidden = true;
        return;
    }
    if (!display) {
        display = document.createElement("div");
        display.id = "modal-bridge-step-progress";
        display.setAttribute("role", "status");
        display.setAttribute("aria-live", "off");
        Object.assign(display.style, {
            position: "fixed", top: "60px", left: "50%",
            transform: "translateX(-50%)", zIndex: "100",
            padding: "6px 12px", borderRadius: "6px",
            background: "var(--comfy-menu-bg, #222)", color: "var(--fg-color, #eee)",
            border: "1px solid var(--border-color, #555)",
            fontSize: "13px", fontVariantNumeric: "tabular-nums",
            whiteSpace: "nowrap", pointerEvents: "none",
        });
        document.body.appendChild(display);
    }
    display.textContent = label(current);
    display.hidden = false;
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
        tooltip: "Show actual remote GPU steps above the canvas while Modal Generate is running.",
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
            if (!detail || detail.prompt_id == null || detail.node == null) return;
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
