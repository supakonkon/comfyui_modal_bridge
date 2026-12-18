// Optional, non-serialized readout for the standard Queue's Modal Generate node.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const widgets = new WeakMap();
const stageNames = {
    preparing: "Preparing assets/models",
    submitting: "Submitting",
    queued: "Waiting for GPU",
    running: "GPU running",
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
    if (stage !== "sampling" || !Number.isInteger(detail.step) || !Number.isInteger(detail.total)) {
        return prefix || "Waiting";
    }
    const rate = Number.isFinite(detail.seconds_per_step) ? ` · ${detail.seconds_per_step.toFixed(1)}s/it` : "";
    const eta = Number.isFinite(detail.eta_s) && detail.step < detail.total ? ` · ETA ${Math.ceil(detail.eta_s)}s` : "";
    return `${detail.step}/${detail.total}${rate}${eta}`;
}

app.registerExtension({
    name: "ModalBridge.IntegratedProgress",
    nodeCreated(node) {
        if (node.comfyClass !== "ModalGenerate" && node.type !== "ModalGenerate") return;
        const widget = node.addWidget("text", "Remote progress", "Idle", null, { serialize: false });
        widget.disabled = true;
        widgets.set(node, widget);
    },
    setup() {
        api.addEventListener("modal_bridge.integrated_progress", (event) => {
            const detail = event.detail;
            if (!detail || !app.graph) return;
            const node = app.graph.getNodeById(detail.node);
            const widget = node && widgets.get(node);
            if (!widget) return;
            widget.value = label(detail);
            node.setDirtyCanvas(true, true);
        });
    },
});
