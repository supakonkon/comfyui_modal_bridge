// The front end's real functions with a simulated browser: network, DOM, storage and clock are replaced.
//
// Specification → behaviour
//   issue #8, Setup       only the registered modes, exactly the saved one selected, no explanation
//   issue #8, Setup       choosing saves only that field and never deploys; a failed save is shown and undone
//   issue #8, recovery    another mode is used only after the user agreed, for the same job, without a new submit
//   API.md, /submit       an unknown outcome is followed by the job's own ID, never submitted again
//   API.md, /fetch_result the recovery record goes only after the result was fetched
//   API.md, /cancel       after a failed cancel the job is still followed and its result fetched
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const { test } = require("node:test");

const source = fs.readFileSync(path.join(__dirname, "../web/modal_bridge.js"), "utf8");

function between(from, to) {
  const start = source.indexOf(from);
  const end = source.indexOf(to, start);
  assert(start >= 0 && end > start, `not found in modal_bridge.js: ${from} .. ${to}`);
  return source.slice(start, end);
}
const section = (from) => between(from, "\n// =====================================================================");

const reply = (status, body) => ({
  ok: status >= 200 && status < 300, status, json: async () => body,
  headers: new Headers({ "X-Modal-Bridge-Origin": "plugin-submit" }),
});
const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r)); };

function element() {
  const found = {};
  let html = "", inputs = null;
  return {
    style: {}, dataset: {}, options: [], textContent: "", value: "",
    get innerHTML() { return html; },
    set innerHTML(text) { html = text; inputs = null; },
    appendChild: (child) => child, addEventListener() {}, remove() {},
    getBoundingClientRect: () => ({ top: 0, right: 0 }),
    querySelector: (selector) => (found[selector] ||= element()),
    querySelectorAll(selector) {
      if (selector !== "input") return [];
      return (inputs ||= [...html.matchAll(/<input type="radio" name="([^"]*)" value="([^"]*)"( checked)?/g)]
        .map(([, name, value, checked]) => ({ name, value, checked: !!checked })));
    },
  };
}

const text = (key, values) => (values ? `${key} ${JSON.stringify(values)}` : key);
const common = {
  JSON, String, Number, Object, Array, Promise, Error, Math, Map, Set, parseInt, encodeURIComponent, Headers,
  t: text, log() {}, err() {},
};

// ── jobs ────────────────────────────────────────────────────────────────────
// answer(name, request, page) is the plugin's local API; page.records are the stored recovery records.
function openPage(answer, { records = [], agree = true } = {}) {
  const store = { jobs: records };
  const page = { requests: [], alerts: [], asked: [], now: 1_000_000_000, sleeps: 0,
                 records: () => store.jobs || [],
                 sent: (name) => page.requests.filter((r) => r.name === name) };
  const copy = (value) => JSON.parse(JSON.stringify(value));
  const sandbox = vm.createContext({
    ...common, Date: { now: () => page.now },
    setTimeout: () => 0, clearTimeout() {}, setInterval: () => 1, clearInterval() {},
    LS_KEYS: { activeJob: "jobs", progressPos: "pos" },
    loadLS: (key, fallback = null) => (key in store ? copy(store[key]) : fallback),
    saveLS: (key, value) => { store[key] = copy(value); },
    clearLS: (key) => { delete store[key]; },
    getSetting: (_key, fallback) => fallback, getVramTier: () => "80g",
    sleep: async (ms) => {
      page.now += ms;
      if (++page.sleeps > 2000) throw new Error("the page never stops waiting");
      await new Promise((r) => setImmediate(r));
    },
    notify() {}, alert: (message) => page.alerts.push(message),
    confirm: (message) => { if (message.startsWith("comm.")) page.asked.push(message); return agree; },
    reportJobEvent() {}, fmtRate: String, fmtDur: String, MODEL3D_EXT_RE: /\.glb$/i,
    displayInGraph: () => 1, activeWorkflowKey: () => null, storePendingResult() {},
    document: { createElement: element, body: element(), addEventListener() {} }, window: { innerWidth: 1000 },
    bridgeFetch: async (url, options = {}) => {
      const parsed = new URL(url, "http://localhost");
      const name = parsed.pathname.replace("/modal_bridge/", "");
      const request = { name, ...Object.fromEntries(parsed.searchParams), ...JSON.parse(options.body || "{}") };
      page.requests.push(request);
      return answer(name, request, page);
    },
  });
  for (const from of ["const NOT_FOUND_STREAK =", "function addActiveJob(", "async function recoverPendingJob("]) {
    vm.runInContext(section(from), sandbox);
  }
  page.card = sandbox.newProgress("submitting", "workflow");
  page.run = () => sandbox.runOnceOnModal({}, ["9"], page.card, null);
  page.reload = async () => { await sandbox.recoverPendingJob(); await settle(); };
  return page;
}
const completed = reply(200, { status: "completed", images: [{ filename: "a.png", data_base64: "AA==" }] });
const saved = reply(200, { ok: true, outputs: [{ filename: "a.png" }] });

for (const agree of [true, false]) {
  test(`a job whose VPN is unavailable ${agree ? "continues through the mode agreed to" : "stays where it is without consent"}`, async () => {
    const record = { jobId: "job-1", startedAt: 1_000_000_000, workerTimeoutSec: 1200 };
    const page = openPage((name, request, p) => {
      if (name === "fetch_result") return saved;
      if (request.recovery === "1") return completed;
      if (p.sent("poll").length > 5) return reply(200, { status: "failed", error: "end of the test" });
      return reply(502, { error: "proxy is unreachable", kind: "proxy", recovery_profile: "vpn-b" });
    }, { records: [record], agree });
    await page.reload();
    assert.equal(page.asked.length, 1, "asked once, not at every poll");
    assert(page.asked[0].includes("vpn-b"));
    const recoveries = page.sent("poll").filter((r) => r.recovery);
    assert.deepEqual(recoveries.map((r) => [r.job_id, r.recovery_profile]), agree ? [["job-1", "vpn-b"]] : []);
    assert.equal(page.sent("fetch_result").length, agree ? 1 : 0);
    assert.equal(page.sent("submit").length, 0);
  });
}

test("an unknown submit outcome is followed by its own job ID and not submitted again", async () => {
  const page = openPage((name) => {
    if (name === "submit") throw new Error("connection lost");
    return { poll: completed, fetch_result: saved }[name] || reply(200, { ok: true });
  });
  await page.run();
  const [submitted, ...again] = page.sent("submit");
  assert.deepEqual(again, []);
  assert(submitted.job_id);
  assert.deepEqual([...new Set(page.sent("poll").map((r) => r.job_id))], [submitted.job_id]);
  assert.equal(page.sent("fetch_result")[0].job_id, submitted.job_id);
});

test("the recovery record stays until the result was fetched, also over a page reload", async () => {
  let works = false;
  const answer = (name, request) => ({
    submit: reply(200, { ok: true, job_id: request.job_id }), poll: completed,
    fetch_result: works ? saved : reply(502, { error: "download interrupted" }),
  }[name] || reply(200, { ok: true }));
  const page = openPage(answer);
  await assert.rejects(page.run());
  const [record] = page.records();
  assert.equal(record.jobId, page.sent("submit")[0].job_id);

  works = true;
  const reloaded = openPage(answer, { records: [record] });
  await reloaded.reload();
  assert.equal(reloaded.sent("fetch_result")[0].job_id, record.jobId);
  assert.equal(reloaded.sent("submit").length, 0);
  assert.deepEqual(reloaded.records(), []);
});

test("after a failed cancel the job is still followed and its result fetched", async () => {
  const page = openPage(async (name, request, p) => {
    if (name === "submit") return reply(200, { ok: true, job_id: request.job_id });
    if (name === "cancel") return reply(502, { ok: false, still_billing: true, error: "not delivered" });
    if (name === "fetch_result") return saved;
    if (name !== "poll") return reply(200, { ok: true });
    if (p.sent("cancel").length) return completed;
    p.card.els.cancel.onclick({ stopPropagation() {} });        // the user presses ✕ while the job runs
    return reply(200, { status: "running" });
  });
  await page.run();
  assert.equal(page.sent("cancel").length, 1);
  assert.equal(page.alerts.length, 1, "the user is told that the job may still cost money");
  assert.equal(page.sent("fetch_result").length, 1);
});

// ── Modal Setup ─────────────────────────────────────────────────────────────
async function openSetup(cfg, save = () => reply(200, {})) {
  const created = [], saves = [], streams = [];
  const sandbox = vm.createContext({
    ...common, notify() {}, confirm: () => false, alert() {}, _locale: () => "en",
    document: { createElement: () => { const e = element(); created.push(e); return e; }, body: element() },
    window: { open() {} }, setRunReady() {}, doHealthCheck() {}, isModalOutage: async () => false,
    streamPost: async (url) => { streams.push(url); return 0; },
    bridgeFetch: async (url, options) => {
      if (options?.method === "POST") {
        saves.push([url, JSON.parse(options.body)]);
        return save();
      }
      return url.startsWith("/modal_bridge/config") ? reply(200, cfg) : reply(200, { reachable: false });
    },
  });
  vm.runInContext(between("function escHtml(", "const LOCAL_NODE_BAKED_SENTINEL"), sandbox);
  vm.runInContext(between("function failLine(", "async function checkNodesOnModal("), sandbox);
  vm.runInContext(section("async function fetchConfig("), sandbox);
  await sandbox.openDeployDialog();
  await settle();
  const panel = created[1];
  const group = panel.querySelector("#mb-dep-comm");
  const radios = () => group.querySelectorAll("input");
  return {
    panel, group, saves, streams, radios,
    selected: () => radios().filter((r) => r.checked).map((r) => r.value),
    async choose(name) {
      for (const radio of radios()) radio.checked = radio.value === name;
      group.onchange({ target: radios().find((r) => r.value === name) });
      await settle();
    },
    error: () => panel.querySelector("#mb-dep-status").textContent,
  };
}
const CONFIG = { modal_workspace: "ws", communication_profiles: ["vpn-a", "vpn-b"], communication_profile: "vpn-a" };

test("Setup shows the registered modes only, with the saved one selected and no explanation", async () => {
  const setup = await openSetup(CONFIG);
  assert.deepEqual(setup.radios().map((r) => r.value), ["vpn-a", "vpn-b"]);
  assert.deepEqual(setup.selected(), ["vpn-a"]);
  const html = setup.panel.innerHTML;
  const item = html.slice(html.indexOf("dlg.comm.title"), html.indexOf("dlg.grp.conn"));
  const shown = (item + setup.group.innerHTML).replace(/<[^>]*>/g, " ").split(/\s+/).filter(Boolean);
  assert.deepEqual(shown, ["dlg.comm.title", "vpn-a", "vpn-b"], "the item's name and the choices, nothing else");
  assert.deepEqual((await openSetup({ ...CONFIG, communication_profile: "" })).selected(), [], "none is invented");
});

test("choosing a mode saves only that setting; a failed save is shown and the saved mode selected again", async () => {
  let answer = reply(200, {});
  const setup = await openSetup(CONFIG, () => answer);
  await setup.choose("vpn-b");
  assert.deepEqual(setup.selected(), ["vpn-b"]);
  answer = reply(400, { error: "refused" });
  await setup.choose("vpn-a");
  assert.deepEqual(setup.saves, [["/modal_bridge/config", { communication_profile: "vpn-b" }],
                                 ["/modal_bridge/config", { communication_profile: "vpn-a" }]]);
  assert.deepEqual(setup.selected(), ["vpn-b"]);
  assert(setup.error().includes("set.save_failed"));
  assert.deepEqual(setup.streams, [], "nothing was deployed");
});
