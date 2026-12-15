/**
 * Unit tests for dashboard redesign helpers in server/static/pages/home.js
 *
 * Run with: node --test tests/unit/frontend/test_home_dashboard.mjs
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const STATIC = resolve(__dirname, "../../../server/static");
const HOME_PATH = resolve(STATIC, "pages/home.js");
const I18N_DIR = resolve(STATIC, "i18n");

function loadHomeHelpers() {
  const path = HOME_PATH;
  let source = readFileSync(path, "utf8");
  // Strip single-line and multi-line import declarations
  source = source.replace(/(?:^|\n)\s*import\b[\s\S]*?;/g, "\n");

  const preamble = `
    const t = (k, params = {}) => {
      // Simulate i18n: keep key, apply {param} replacements when present in template,
      // otherwise append values so callers can assert counts appear in labels.
      let text = String(k);
      const entries = Object.entries(params || {});
      if (entries.length === 0) return text;
      let replaced = false;
      for (const [pk, pv] of entries) {
        const token = "{" + pk + "}";
        if (text.includes(token)) {
          text = text.replaceAll(token, String(pv));
          replaced = true;
        }
      }
      if (!replaced) {
        text = text + " " + entries.map(([, pv]) => String(pv)).join(" ");
      }
      return text;
    };
    const basePath = "";
    const api = async () => ({});
    const escapeHtml = (s) =>
      String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    const escapeAttr = escapeHtml;
    const timeStr = (v) => (v ? "12:00" : "--:--");
    const animaHashColor = () => "#000";
    const companyColor = () => "#000";
    const getIcon = () => "";
    const getDisplaySummary = () => "";
    const bustupCandidates = () => [];
    const resolveCachedAvatar = async () => null;
    const fetchProcessMap = async () => ({});
    const buildAnimaListStatusHtml = (p) =>
      '<span class="anima-list-status anima-list-status--success">' +
      (p?.status || "offline") +
      "</span>";
    const buildOrgCardKebabHtml = (name, status) =>
      '<div class="anima-list-kebab-wrap"><button class="anima-list-kebab-btn" data-name="' +
      name +
      '">⋮</button><div class="anima-list-kebab-menu" hidden>' +
      status +
      "</div></div>";
    const bindKebabMenus = () => {};
    const onDocumentClickCloseKebab = () => {};
    const bindProcessActionButtons = () => {};
    const mergeNodeWithProcess = (node, processMap) => {
      const proc = processMap && processMap[node?.name];
      if (!proc) return { ...node, status: node?.status || "offline" };
      return { ...node, ...proc, name: node.name };
    };
    const collectOrgChartNames = (tree) => {
      const names = new Set();
      function walk(nodes) {
        for (const n of nodes || []) {
          if (n?.name) names.add(n.name);
          walk(n?.children);
        }
      }
      walk(tree);
      return names;
    };
    const findUnlistedAnimas = (processMap, chartNames) =>
      Object.keys(processMap || {}).filter((n) => n && !chartNames.has(n)).sort();
  `;

  const url =
    "data:text/javascript;base64," +
    Buffer.from(preamble + "\n" + source, "utf8").toString("base64");
  return import(url + "#" + Math.random());
}

function loadI18n(locale) {
  return JSON.parse(readFileSync(resolve(I18N_DIR, `${locale}.json`), "utf8"));
}

describe("attentionSummaryChips", () => {
  it("builds pending/in_progress/external chips with counts", async () => {
    const home = await loadHomeHelpers();
    const chips = home.attentionSummaryChips(
      {
        pending: 2,
        in_progress: 5,
        delegated: 0,
        total_active: 7,
      },
      7,
    );
    assert.equal(chips.length, 3);
    assert.equal(chips[0].key, "pending");
    assert.equal(chips[0].count, 2);
    assert.equal(chips[0].emphasis, false);
    assert.equal(chips[0].href, "#/task-board");
    assert.match(chips[0].label, /2/);

    assert.equal(chips[1].key, "in_progress");
    assert.equal(chips[1].count, 5);
    assert.equal(chips[1].emphasis, false);

    assert.equal(chips[2].key, "external");
    assert.equal(chips[2].count, 7);
    assert.equal(chips[2].href, "#homeExternalTasksCard");
  });

  it("treats missing summary as zeros without emphasis", async () => {
    const home = await loadHomeHelpers();
    const chips = home.attentionSummaryChips(null, 0);
    assert.equal(chips.every((c) => c.count === 0), true);
    // No connected-service items: the external chip is not shown at all.
    assert.equal(chips.some((c) => c.key === "external"), false);
    assert.equal(chips.every((chip) => !chip.emphasis), true);
  });

  it("attentionChipsHtml marks emphasized chips as danger and escapes labels", async () => {
    const home = await loadHomeHelpers();
    const html = home.attentionChipsHtml([
      {
        key: "pending",
        label: "Pending <x>",
        count: 1,
        href: "#/task-board",
        emphasis: true,
      },
      {
        key: "external",
        label: "External 0",
        count: 0,
        href: "#homeExternalTasksCard",
        emphasis: false,
      },
    ]);
    assert.match(html, /home-chip--danger/);
    assert.match(html, /Pending &lt;x&gt;/);
    assert.match(html, /data-attention="pending"/);
    assert.match(html, /href="#\/task-board"/);
  });
});

describe("systemStatusBarModel", () => {
  it("marks bar ok only when reachable and scheduler running", async () => {
    const home = await loadHomeHelpers();
    const ok = home.systemStatusBarModel({
      reachable: true,
      schedulerRunning: true,
      animaCount: 13,
      processCount: 13,
      jobCount: 97,
      wsCount: 3,
    });
    assert.equal(ok.ok, true);
    assert.match(ok.animaLabel, /13/);
    assert.match(ok.processLabel, /13/);
    assert.match(ok.jobLabel, /97/);
    assert.match(ok.wsLabel, /3/);

    const bad = home.systemStatusBarModel({
      reachable: false,
      schedulerRunning: false,
      animaCount: 0,
      processCount: 0,
      jobCount: 0,
      wsCount: 0,
    });
    assert.equal(bad.ok, false);
  });
});

describe("enclaveStatusHtml", () => {
  it("shows configured enclave health and aggregate counts without exposing markup", async () => {
    const home = await loadHomeHelpers();
    const translate = (key, params = {}) => `${key} ${Object.values(params).join(" ")}`;
    const html = home.enclaveStatusHtml(
      {
        enclave: {
          enabled: true,
          name: "isolated",
          socket_ok: true,
          today: { ok: 2, blocked: 1 },
        },
        enclaves: { "<host>": { reachable: false } },
      },
      translate,
    );

    assert.match(html, /home-enclave-chip--ok/);
    assert.match(html, /home-enclave-chip--warn/);
    assert.match(html, /home.enclave_today_ok 2/);
    assert.match(html, /home.enclave_today_blocked 1/);
    assert.match(html, /&lt;host&gt;/);
    assert.doesNotMatch(html, /<host>/);
    assert.equal(home.enclaveStatusHtml({}, translate), "");
  });
});

describe("home.js render template structure", () => {
  it("places org hero first, includes attention summary, drops quick links", () => {
    const source = readFileSync(HOME_PATH, "utf8");
    // Extract render template body
    const m = source.match(
      /export function render\(container\)\s*\{[\s\S]*?container\.innerHTML\s*=\s*`([\s\S]*?)`;/,
    );
    assert.ok(m, "render() template literal found");
    const html = m[1];

    // Org tree must appear before usage panel and activity
    const orgIdx = html.indexOf('id="homeOrgTree"');
    const usageIdx = html.indexOf('id="homeUsagePanel"');
    const activityIdx = html.indexOf('id="homeActivityTimeline"');
    const attentionIdx = html.indexOf('id="homeAttentionChips"');
    const extIdx = html.indexOf('id="homeExternalTasksCard"');

    assert.ok(orgIdx >= 0, "homeOrgTree present");
    assert.ok(attentionIdx >= 0, "homeAttentionChips present");
    assert.ok(usageIdx >= 0, "homeUsagePanel present");
    assert.ok(activityIdx >= 0, "homeActivityTimeline present");
    assert.ok(extIdx >= 0, "homeExternalTasksCard present");

    assert.ok(orgIdx < attentionIdx, "org chart before attention");
    assert.ok(attentionIdx < usageIdx, "attention before usage");
    assert.ok(usageIdx < activityIdx, "usage before activity");
    assert.ok(activityIdx < extIdx, "activity before external tasks");

    // First card-like block should be org hero
    const firstCard = html.search(/class="card[^"]*"/);
    assert.ok(firstCard >= 0);
    const firstCardSlice = html.slice(firstCard, firstCard + 80);
    assert.match(firstCardSlice, /home-org-hero/);

    // Quick links removed
    assert.doesNotMatch(html, /home\.quick_links/);
    assert.doesNotMatch(html, /home\.link_workspace/);
  });

  it("exports pure helpers used by the redesign", async () => {
    const home = await loadHomeHelpers();
    assert.equal(typeof home.attentionSummaryChips, "function");
    assert.equal(typeof home.attentionChipsHtml, "function");
    assert.equal(typeof home.systemStatusBarModel, "function");
    assert.equal(typeof home.summarizeServerStatus, "function");
    assert.equal(typeof home.serverStatusTableHtml, "function");
    assert.equal(typeof home.extractSchedulerJobs, "function");
    assert.equal(typeof home.buildOrgCardProcessParts, "function");
  });

  it("org chart cards use integrated status + kebab (source contract)", () => {
    const source = readFileSync(HOME_PATH, "utf8");
    assert.match(source, /buildAnimaListStatusHtml|buildOrgCardProcessParts/);
    assert.match(source, /buildOrgCardKebabHtml|anima-list-kebab/);
    assert.match(source, /fetchProcessMap/);
    assert.match(source, /setInterval\(_refreshOrgStatuses,\s*10000\)/);
    assert.match(source, /_orgStatusInterval/);
    assert.match(source, /data-org-status/);
    assert.match(source, /org-card-open-detail/);
    // Old status-only dot removed from card markup path
    assert.doesNotMatch(source, /org-tree-status \$\{dotClass\}/);
  });

  it("buildOrgCardProcessParts returns status and kebab html", async () => {
    const home = await loadHomeHelpers();
    const parts = home.buildOrgCardProcessParts({
      name: "sakura",
      status: "running",
      uptime_sec: 60,
      pid: 1,
    });
    assert.match(parts.statusHtml, /anima-list-status/);
    assert.match(parts.statusHtml, /running/);
    assert.match(parts.kebabHtml, /anima-list-kebab/);
    assert.match(parts.kebabHtml, /sakura/);
  });
});

describe("i18n keys for dashboard redesign", () => {
  const required = [
    "home.attention_external",
    "home.attention_in_progress",
    "home.attention_pending",
    "home.attention_title",
    "home.org_unlisted",
    "home.status_bar_animas",
    "home.status_bar_connections",
    "home.status_bar_jobs",
    "home.status_bar_processes",
    "home.enclave_client_down",
    "home.enclave_client_ok",
    "home.enclave_socket_down",
    "home.enclave_socket_ok",
    "home.enclave_title",
    "home.enclave_today_blocked",
    "home.enclave_today_ok",
    "animas.open_detail",
    "animas.actions_menu",
  ];

  it("ja/en/ko are valid JSON and include new attention/status keys", () => {
    const ja = loadI18n("ja");
    const en = loadI18n("en");
    const ko = loadI18n("ko");
    for (const k of required) {
      assert.ok(typeof ja[k] === "string" && ja[k].length > 0, `ja missing ${k}`);
      assert.ok(typeof en[k] === "string" && en[k].length > 0, `en missing ${k}`);
      assert.ok(typeof ko[k] === "string" && ko[k].length > 0, `ko missing ${k}`);
    }
    // New home.* keys must be present in all three locales with identical names
    const homeKeys = (obj) => Object.keys(obj).filter((k) => k.startsWith("home.attention_") || k.startsWith("home.status_bar_") || k.startsWith("home.enclave_") || k === "home.org_unlisted").sort();
    assert.deepEqual(homeKeys(en), homeKeys(ja));
    assert.deepEqual(homeKeys(ko), homeKeys(ja));
  });
});

describe("Home work overview", () => {
  it("never presents waiting or unsubmitted work as ready", async () => {
    const home = await loadHomeHelpers();
    const chips = home.attentionSummaryChips({ pending: 441, ready: 0, automatic: 47, message: 102, external: 292 });
    assert.equal(chips.find(c => c.key === "pending").count, 0);
    assert.equal(chips.find(c => c.key === "state_automatic").count, 47);
    assert.equal(chips.find(c => c.key === "state_external").count, 292);
    assert.equal(chips.find(c => c.key === "state_message").count, 102);
  });

  it("keeps reply timestamps, escapes work text and links only recognized artifacts", async () => {
    const home = await loadHomeHelpers();
    const ts = "2026-12-15T08:00:00+09:00";
    const question = home.workItemsHtml([{owner: "rin", subject: "<img>", preview: "OK?", ts}], true);
    assert.match(question, /data-work-owner="rin"/);
    assert.ok(question.includes('data-notification-ts="' + ts + '"'));
    assert.ok(!question.includes("<img>"));
    const items = [
      {owner: "alice", title: "A", result: "<script>", artifact: "javascript:danger", ts},
      {owner: "bob", title: "B", artifact: "https://github.com/org/repo/pull/123", ts},
    ];
    const html = home.workItemsHtml(items);
    assert.ok(!html.includes("<script>"));
    assert.ok(!html.includes('href="javascript'));
    assert.match(html, /href="https:\/\/github.com\/org\/repo\/pull\/123"/);
    assert.notEqual(home.workItemsHtml(null), home.workItemsHtml([]));
  });
});
