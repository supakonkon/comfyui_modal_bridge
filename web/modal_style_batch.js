// Style selection belongs to the companion's Style Preset Switch.
// Keep the v1 prompt-only parameter for old saved workflows and queue lowering.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "ModalBridge.StyleBatch",
    nodeCreated(node) {
        if (![node.comfyClass, node.constructor?.comfyClass, node.type].includes("ModalGenerate")) return;
        const ensurePlan = () => {
            if (!(node.inputs || []).some(input => input.name === "style_plan")) {
                node.addInput("style_plan", "ANIMA_STYLE_PLAN");
                node.setDirtyCanvas?.(true, true);
            }
        };
        const configured = node.onAfterGraphConfigured;
        node.onAfterGraphConfigured = function(...args) {
            const result = configured?.apply(this, args);
            ensurePlan();
            return result;
        };
        if (!app.configuringGraph) ensurePlan();
        const raw = node.widgets?.find(w => w.name === "style_selection");
        if (raw) {
            raw.type = "hidden";
            raw.computeSize = () => [0, -4];
        }
    },
    setup() {
        api.addEventListener("modal_bridge.integrated_progress", event => {
            const detail = event.detail;
            if (detail?.state !== "style_warning" || !detail.message) return;
            console.warn("[Modal Bridge]", detail.message);
            app.extensionManager?.toast?.add?.({
                severity: "warn", summary: "SnapRef reference limit", detail: detail.message,
                life: 10000,
            });
        });
    },
});
