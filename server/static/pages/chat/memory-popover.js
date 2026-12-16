import { basePath } from "../../shared/base-path.js";

const MEMORY_TABS = ["state", "files", "days", "activity", "routine"];
const INSTANCES = new Set();

export function pickSayLine(markdown) {
  for (const raw of String(markdown ?? "").split(/\r?\n/)) {
    let line = raw.trim().replace(/^>\s?/, "").replace(/^[-*+]\s+/, "").trim();
    if (!line || /^#{1,6}\s/.test(line)) continue;
    if (!line || /^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\s*$/.test(line) || /^[-=*_#\s]+$/.test(line)) continue;
    const chars = [...line];
    return chars.length > 60 ? chars.slice(0, 59).join("") + "…" : line;
  }
  return "";
}

export function splitStateSections(markdown) {
  const sections = [];
  let current = null;
  for (const line of String(markdown ?? "").split(/\r?\n/)) {
    const heading = line.match(/^##\s+(.+?)\s*#*\s*$/);
    if (heading) {
      if (current) sections.push({ heading: current.heading, body: current.body.join("\n").trim() });
      current = { heading: heading[1].trim(), body: [] };
    } else if (current) {
      current.body.push(line);
    } else if (line.trim()) {
      current = { heading: "", body: [line] };
    }
  }
  if (current) sections.push({ heading: current.heading, body: current.body.join("\n").trim() });
  return sections;
}

export function tailLeft(anchorRect, popRect) {
  const anchorCenter = Number(anchorRect?.left || 0) + Number(anchorRect?.width || 0) / 2;
  const left = Number(popRect?.left || 0);
  const width = Number(popRect?.width || (Number(popRect?.right || 0) - left) || 0);
  return Math.max(24, Math.min(Math.max(24, width - 24), anchorCenter - left));
}

function _count(value) {
  if (typeof value === "number") return value;
  return Number(value?.count) || 0;
}

function _faceUrl(name) {
  return (basePath || "") + "/api/animas/" + encodeURIComponent(name) + "/assets/face/neutral?size=S";
}

function _date(value) {
  if (!value) return "";
  return String(value).match(/\d{4}-\d{2}-\d{2}/)?.[0] || String(value);
}

function _firstMarkdownLine(markdown) {
  const text = String(markdown ?? "").replace(/^---\s*\r?\n[\s\S]*?\r?\n---\s*\r?\n?/, "");
  for (const raw of text.split(/\r?\n/)) {
    let line = raw.trim();
    if (!line || /^#{1,6}\s/.test(line)) continue;
    line = line.replace(/^[-*+]\s+/, "").replace(/^>\s?/, "").replace(/[\x60*_~]/g, "").trim();
    if (line) return line;
  }
  return "";
}

function _fileMetadata(content, fallbackTitle) {
  const text = String(content ?? "");
  const frontmatter = text.match(/^---\s*\r?\n([\s\S]*?)\r?\n---\s*(?:\r?\n|$)/);
  const updated = frontmatter?.[1]?.match(/^\s*(?:updated_at|updated|modified_at)\s*:\s*["']?([^"'\r\n]+)["']?\s*$/m)?.[1]?.trim() || "";
  const heading = text.match(/^#\s+(.+?)\s*#*\s*$/m)?.[1]?.trim();
  return { title: heading || String(fallbackTitle || ""), updated: _date(updated), excerpt: _firstMarkdownLine(text) };
}

function _formatCount(value) {
  return Number(value || 0).toLocaleString();
}

export function createMemoryPopover(ctx) {
  const doc = ctx.document || globalThis.document;
  const win = ctx.window || globalThis.window || globalThis;
  const { state, deps } = ctx;
  const { api, t, escapeHtml } = deps;
  const cache = new Map();
  let root = null;
  let dialog = null;
  let scrim = null;
  let open = false;
  let activeName = null;
  let activeAnchor = null;
  let activeTab = "state";
  let activityTimer = null;
  let fileObserver = null;
  let listenersBound = false;
  let documentKeyHandler = null;

  function entry(name) {
    if (!cache.has(name)) cache.set(name, { values: new Map(), pending: new Map(), fileContents: new Map() });
    return cache.get(name);
  }

  function q(selector) {
    return root?.querySelector(selector) || null;
  }

  function qa(selector) {
    return root ? [...root.querySelectorAll(selector)] : [];
  }

  function html(value) {
    return escapeHtml(String(value ?? ""));
  }

  function translated(key, fallback) {
    const value = t(key);
    return value === key ? fallback : value;
  }

  function ensureShell() {
    if (root) return;
    root = doc.createElement("div");
    root.className = "aw-memory-overlay";
    root.hidden = true;
    const tabButtons = MEMORY_TABS.map((tab) =>
      '<button type="button" class="aw-memory-tab" data-memory-tab="' + tab + '" role="tab" aria-selected="' + (tab === "state" ? "true" : "false") + '">' +
      html(t("chat.memory.tab." + tab)) + "</button>",
    ).join("");
    root.innerHTML = [
      '<div class="aw-memory-scrim" data-memory-action="scrim" aria-hidden="true"></div>',
      '<section class="aw-memory-dialog" role="dialog" aria-modal="true" aria-label="' + html(t("chat.memory.dialog_label")) + '">',
      '<header class="aw-memory-head">',
      '<div class="aw-memory-identity"><span class="aw-memory-face-wrap"><img class="aw-memory-face" alt=""><span class="aw-memory-face-fallback" aria-hidden="true"></span></span>',
      '<div class="aw-memory-title"><div class="aw-memory-title-line"><strong class="aw-memory-name"></strong><span class="aw-memory-role"></span></div><div class="aw-memory-say"></div></div></div>',
      '<div class="aw-memory-stats">',
      '<div><strong data-memory-stat="knowledge">—</strong><span>' + html(t("chat.memory.stat.knowledge")) + '</span></div>',
      '<div><strong data-memory-stat="procedures">—</strong><span>' + html(t("chat.memory.stat.procedures")) + '</span></div>',
      '<div><strong data-memory-stat="episodes">—</strong><span>' + html(t("chat.memory.stat.episodes")) + '</span></div>',
      '</div><button type="button" class="aw-memory-close" data-memory-action="close" aria-label="' + html(t("chat.memory.close")) + '">×</button></header>',
      '<nav class="aw-memory-tabs" role="tablist">' + tabButtons + '</nav>',
      '<div class="aw-memory-content">',
      '<section class="aw-memory-pane aw-memory-pane-state" data-memory-pane="state" role="tabpanel" hidden><div class="aw-memory-state"></div></section>',
      '<section class="aw-memory-pane aw-memory-pane-files" data-memory-pane="files" role="tabpanel" hidden>',
      '<div class="aw-memory-file-tools"><button type="button" class="aw-memory-chip is-active" data-memory-file-kind="all">' + html(t("chat.memory.files.all")) + '</button><button type="button" class="aw-memory-chip" data-memory-file-kind="knowledge">' + html(t("chat.memory.files.knowledge")) + '</button><button type="button" class="aw-memory-chip" data-memory-file-kind="procedures">' + html(t("chat.memory.files.procedures")) + '</button>',
      '<input class="aw-memory-file-search" type="search" placeholder="' + html(t("chat.memory.files.search")) + '" aria-label="' + html(t("chat.memory.files.search")) + '"></div>',
      '<div class="aw-memory-file-list"></div><div class="aw-memory-file-detail" hidden></div></section>',
      '<section class="aw-memory-pane aw-memory-pane-days" data-memory-pane="days" role="tabpanel" hidden><div class="aw-memory-days"></div><div class="aw-memory-episode-detail" hidden></div></section>',
      '<section class="aw-memory-pane aw-memory-pane-activity" data-memory-pane="activity" role="tabpanel" hidden><div class="aw-memory-activity activity-feed"></div></section>',
      '<section class="aw-memory-pane aw-memory-pane-routine" data-memory-pane="routine" role="tabpanel" hidden><div class="aw-memory-routine"></div></section>',
      "</div></section>",
    ].join("");
    scrim = root.querySelector(".aw-memory-scrim");
    dialog = root.querySelector(".aw-memory-dialog");
    doc.body.appendChild(root);
    bindListeners();
  }

  function bindListeners() {
    if (listenersBound) return;
    listenersBound = true;
    root.addEventListener("click", (event) => {
      const target = event.target;
      if (target.closest?.('[data-memory-action="close"]') || target.closest?.('[data-memory-action="scrim"]')) {
        close();
        return;
      }
      const tabButton = target.closest?.("[data-memory-tab]");
      if (tabButton) {
        switchTab(tabButton.dataset.memoryTab);
        return;
      }
      const fileButton = target.closest?.("[data-memory-file]");
      if (fileButton) {
        openFile(fileButton.dataset.memoryType, fileButton.dataset.memoryFile, fileButton.dataset.memoryTitle);
        return;
      }
      const episodeButton = target.closest?.("[data-memory-episode]");
      if (episodeButton) {
        openEpisode(episodeButton.dataset.memoryEpisode);
        return;
      }
      if (target.closest?.("[data-memory-back]")) {
        showFileList(target.closest("[data-memory-back]").dataset.memoryBack);
        return;
      }
      const fileKind = target.closest?.("[data-memory-file-kind]");
      if (fileKind) {
        qa("[data-memory-file-kind]").forEach((button) =>
          button.classList.toggle("is-active", button === fileKind),
        );
        applyFileFilters();
      }
    });
    root.addEventListener("input", (event) => {
      if (event.target.matches?.(".aw-memory-file-search")) applyFileFilters();
    });
    scrim.addEventListener("click", close);
    documentKeyHandler = (event) => {
      if (open && event.key === "Escape") close();
    };
    doc.addEventListener("keydown", documentKeyHandler);
    win.addEventListener?.("resize", onViewportResize);
  }

  function loadValue(name, key, fetcher, refresh = false) {
    const current = entry(name);
    if (current.pending.has(key)) return current.pending.get(key);
    if (!refresh && current.values.has(key)) return Promise.resolve(current.values.get(key));
    const request = Promise.resolve().then(fetcher).then((value) => {
      current.values.set(key, value);
      return value;
    }).finally(() => current.pending.delete(key));
    current.pending.set(key, request);
    return request;
  }

  function apiPath(name, path) {
    return "/api/animas/" + encodeURIComponent(name) + "/" + path;
  }

  function currentFor(name, tab = activeTab) {
    return open && activeName === name && activeTab === tab;
  }

  function setLoading(tab) {
    const target = {
      state: q(".aw-memory-state"),
      files: q(".aw-memory-file-list"),
      days: q(".aw-memory-days"),
      activity: q(".aw-memory-activity"),
      routine: q(".aw-memory-routine"),
    }[tab];
    if (target) {
      target.hidden = false;
      target.innerHTML = '<div class="aw-memory-placeholder">' + html(t("chat.memory.loading")) + "</div>";
    }
  }

  function setPaneError(tab, message) {
    const target = {
      state: q(".aw-memory-state"),
      files: q(".aw-memory-file-list"),
      days: q(".aw-memory-days"),
      activity: q(".aw-memory-activity"),
      routine: q(".aw-memory-routine"),
    }[tab];
    if (target) {
      target.hidden = false;
      target.innerHTML = '<div class="aw-memory-placeholder">' + html(message || t("chat.memory.load_failed")) + "</div>";
    }
  }

  function readStateValue(data) {
    if (typeof data?.state === "string") return data.state;
    if (data?.state && typeof data.state === "object") return JSON.stringify(data.state, null, 2);
    return "";
  }

  function renderHeader(name) {
    if (!root || activeName !== name) return;
    const current = entry(name);
    const anima = state.animas?.find((item) => item.name === name) || {};
    const stateData = current.values.get("state");
    const stats = current.values.get("stats");
    const role = state.animaSummary?.role || anima.role || "";
    const face = q(".aw-memory-face");
    q(".aw-memory-name").textContent = name;
    q(".aw-memory-role").textContent = role;
    q(".aw-memory-say").textContent = pickSayLine(readStateValue(stateData)) || translated("chat.memory.say_empty", "");
    if (face) {
      face.src = _faceUrl(name);
      face.alt = name;
      face.onerror = () => {
        face.hidden = true;
        q(".aw-memory-face-fallback")?.classList.add("is-visible");
      };
      face.onload = () => {
        face.hidden = false;
        q(".aw-memory-face-fallback")?.classList.remove("is-visible");
      };
    }
    const values = {
      knowledge: stats ? _count(stats.knowledge) : null,
      procedures: stats ? _count(stats.procedures) : null,
      episodes: stats ? _count(stats.episodes) : null,
    };
    for (const [key, value] of Object.entries(values)) {
      const item = q('[data-memory-stat="' + key + '"]');
      if (item) item.textContent = value == null ? "—" : _formatCount(value);
    }
  }

  function switchTab(tab) {
    if (!MEMORY_TABS.includes(tab)) return;
    switchTabWithoutLoad(tab);
    if (tab === "files") showFileList("files");
    if (tab === "days") showFileList("days");
    void loadTab(tab);
  }

  function loadTab(tab, refresh = false) {
    const name = activeName;
    if (!name) return Promise.resolve(null);
    const current = entry(name);
    const cached = current.values.get(tab);
    if (cached !== undefined) renderTab(tab, name, cached);
    else setLoading(tab);
    let fetcher;
    if (tab === "state") {
      fetcher = () => api(apiPath(name, "state"));
    } else if (tab === "files") {
      fetcher = async () => {
        const [knowledge, procedures] = await Promise.all([
          api(apiPath(name, "knowledge")),
          api(apiPath(name, "procedures")),
        ]);
        return { knowledge: knowledge.files || [], procedures: procedures.files || [] };
      };
    } else if (tab === "days") {
      fetcher = async () => {
        const data = await api(apiPath(name, "episodes"));
        return [...(data.files || [])].sort((a, b) => String(b).localeCompare(String(a)));
      };
    } else if (tab === "activity") {
      fetcher = async () => {
        if (!ctx.controllers.activity?.loadActivity) return [];
        return await ctx.controllers.activity.loadActivity({ target: q(".aw-memory-activity"), animaName: name }) || [];
      };
    } else if (tab === "routine") {
      fetcher = async () => {
        const [heartbeat, cron] = await Promise.all([
          api(apiPath(name, "heartbeat")).catch(() => ({ content: "" })),
          api(apiPath(name, "cron")).catch(() => ({ content: "" })),
        ]);
        return { heartbeat: heartbeat.content || "", cron: cron.content || "" };
      };
    } else {
      return Promise.resolve(null);
    }
    return loadValue(name, tab, fetcher, refresh).then((value) => {
      if (currentFor(name, tab)) renderTab(tab, name, value);
      return value;
    }).catch((error) => {
      if (currentFor(name, tab)) setPaneError(tab, error?.message || t("chat.memory.load_failed"));
      return null;
    });
  }

  function renderTab(tab, name, value) {
    if (tab === "state") renderState(value);
    else if (tab === "files") renderFiles(value);
    else if (tab === "days") renderDays(value);
    else if (tab === "activity") {
      const target = q(".aw-memory-activity");
      if (ctx.controllers.activity?.renderActivity) ctx.controllers.activity.renderActivity(value, target);
      else if (target) target.innerHTML = value.length
        ? value.map((item) => '<div class="activity-entry">' + html(item.summary || item.text || "") + "</div>").join("")
        : '<div class="activity-empty">' + html(t("activity.empty")) + "</div>";
    } else if (tab === "routine") renderRoutine(value);
  }

  function renderState(data) {
    const target = q(".aw-memory-state");
    if (!target) return;
    const sections = splitStateSections(readStateValue(data));
    if (!sections.length) {
      target.innerHTML = '<div class="aw-memory-placeholder">' + html(t("animas.no_state")) + "</div>";
      return;
    }
    target.innerHTML = '<div class="aw-memory-state-grid">' + sections.map((section) =>
      '<section class="aw-memory-card">' +
      (section.heading ? "<h3>" + html(section.heading) + "</h3>" : "") +
      '<div class="aw-memory-markdown">' + (deps.renderMarkdown ? deps.renderMarkdown(section.body, activeName) : html(section.body)) + "</div></section>",
    ).join("") + "</div>";
  }

  function normalizeFile(type, raw) {
    if (typeof raw === "string") return { type, file: raw, title: raw };
    const file = raw?.file || raw?.name || raw?.stem || raw?.topic || "";
    return {
      type,
      file,
      title: raw?.title || raw?.label || file,
      updated: _date(raw?.updated_at || raw?.updated || ""),
      excerpt: raw?.excerpt || raw?.preview || "",
    };
  }

  function renderFiles(data) {
    const list = q(".aw-memory-file-list");
    if (!list) return;
    const files = [
      ...(data.knowledge || []).map((file) => normalizeFile("knowledge", file)),
      ...(data.procedures || []).map((file) => normalizeFile("procedures", file)),
    ];
    if (!files.length) {
      list.innerHTML = '<div class="aw-memory-placeholder">' + html(t("memory.no_files")) + "</div>";
      return;
    }
    list.innerHTML = '<div class="aw-memory-cards">' + files.map((file, index) =>
      '<button type="button" class="aw-memory-file-card" data-memory-file="' + html(file.file) + '" data-memory-type="' + file.type + '" data-memory-title="' + html(file.title) + '" data-memory-index="' + index + '" data-memory-kind-filter="' + file.type + '">' +
      '<small class="aw-memory-file-meta"><span class="aw-memory-file-type">' + html(t("chat.memory.files." + file.type)) + '</span><span class="aw-memory-file-updated">' + html(file.updated || t("chat.memory.unknown_date")) + '</span></small>' +
      '<strong class="aw-memory-file-title">' + html(file.title) + '</strong><span class="aw-memory-file-preview">' + html(file.excerpt || t("chat.memory.preview_loading")) + '</span></button>',
    ).join("") + "</div>";
    qa(".aw-memory-file-card").forEach((card, index) => {
      if (files[index].excerpt || files[index].updated) return;
      watchFileCard(card, files[index]);
    });
    applyFileFilters();
  }

  function watchFileCard(card, file) {
    const observerCtor = win?.IntersectionObserver;
    if (observerCtor) {
      if (!fileObserver) {
        fileObserver = new observerCtor((records) => {
          for (const record of records) {
            if (!record.isIntersecting) continue;
            fileObserver.unobserve(record.target);
            const index = Number(record.target.dataset.memoryIndex);
            const data = entry(activeName).values.get("files");
            const currentFiles = [
              ...(data?.knowledge || []).map((item) => normalizeFile("knowledge", item)),
              ...(data?.procedures || []).map((item) => normalizeFile("procedures", item)),
            ];
            if (currentFiles[index]) void loadFilePreview(activeName, record.target, currentFiles[index]);
          }
        }, { root: q(".aw-memory-file-list"), rootMargin: "100px" });
      }
      fileObserver.observe(card);
      return;
    }
    if (Number(card.dataset.memoryIndex) < 12) void loadFilePreview(activeName, card, file);
  }

  async function loadFilePreview(name, card, file) {
    const content = await loadFileContent(name, file.type, file.file).catch(() => null);
    if (!content || !card.isConnected) return;
    const metadata = _fileMetadata(content, file.title);
    const title = card.querySelector(".aw-memory-file-title");
    const updated = card.querySelector(".aw-memory-file-updated");
    const preview = card.querySelector(".aw-memory-file-preview");
    if (title) title.textContent = metadata.title || file.title;
    if (updated) updated.textContent = metadata.updated || t("chat.memory.unknown_date");
    if (preview) preview.textContent = metadata.excerpt || t("chat.no_content");
    card.dataset.memoryTitle = metadata.title || file.title;
  }

  function applyFileFilters() {
    const selected = q("[data-memory-file-kind].is-active")?.dataset.memoryFileKind || "all";
    const query = q(".aw-memory-file-search")?.value?.trim().toLocaleLowerCase() || "";
    qa(".aw-memory-file-card").forEach((card) => {
      const text = (card.dataset.memoryTitle + " " + card.dataset.memoryFile).toLocaleLowerCase();
      card.hidden = (selected !== "all" && card.dataset.memoryKindFilter !== selected) || Boolean(query && !text.includes(query));
    });
  }

  function showFileList(backTo = "files") {
    if (backTo === "days") {
      const list = q(".aw-memory-days");
      const detail = q(".aw-memory-episode-detail");
      if (detail) detail.hidden = true;
      if (list) list.hidden = false;
      return;
    }
    const list = q(".aw-memory-file-list");
    const detail = q(".aw-memory-file-detail");
    if (detail) detail.hidden = true;
    if (list) list.hidden = false;
  }

  async function openFile(type, file, title = file) {
    if (!activeName || !file) return;
    const name = activeName;
    switchTabWithoutLoad("files");
    void loadTab("files", entry(name).values.has("files"));
    const list = q(".aw-memory-file-list");
    const detail = q(".aw-memory-file-detail");
    if (list) list.hidden = true;
    if (detail) {
      detail.hidden = false;
      detail.innerHTML = '<button type="button" class="aw-memory-back" data-memory-back="files">&larr; ' + html(t("chat.memory.back")) + '</button><h3>' + html(title) + '</h3><div class="aw-memory-markdown">' + html(t("chat.memory.loading")) + "</div>";
    }
    const content = await loadFileContent(name, type, file).catch((error) => "[Error] " + error.message);
    if (!open || activeName !== name || activeTab !== "files" || !detail) return;
    const body = detail.querySelector(".aw-memory-markdown");
    if (body) body.innerHTML = deps.renderMarkdown ? deps.renderMarkdown(content || t("chat.no_content"), name) : html(content);
  }

  function switchTabWithoutLoad(tab) {
    stopActivityRefresh();
    activeTab = tab;
    qa("[data-memory-tab]").forEach((button) => {
      const selected = button.dataset.memoryTab === tab;
      button.classList.toggle("is-active", selected);
      button.setAttribute("aria-selected", selected ? "true" : "false");
    });
    qa("[data-memory-pane]").forEach((pane) => { pane.hidden = pane.dataset.memoryPane !== tab; });
    if (tab === "activity") startActivityRefresh();
  }

  function loadFileContent(name, type, file) {
    const current = entry(name);
    const key = type + ":" + file;
    if (current.fileContents.has(key)) return Promise.resolve(current.fileContents.get(key));
    if (current.pending.has("content:" + key)) return current.pending.get("content:" + key);
    const endpoint = apiPath(name, type + "/" + encodeURIComponent(file));
    const request = api(endpoint).then((data) => {
      const content = data?.content || "";
      current.fileContents.set(key, content);
      return content;
    }).finally(() => current.pending.delete("content:" + key));
    current.pending.set("content:" + key, request);
    return request;
  }

  function renderDays(dates) {
    const target = q(".aw-memory-days");
    if (!target) return;
    target.hidden = false;
    if (!dates?.length) {
      target.innerHTML = '<div class="aw-memory-placeholder">' + html(t("chat.memory.days.empty")) + "</div>";
      return;
    }
    target.innerHTML = '<div class="aw-memory-timeline">' + dates.map((date) =>
      '<button type="button" class="aw-memory-day" data-memory-episode="' + html(date) + '"><time>' + html(date) + '</time><span>' + html(t("chat.memory.days.open")) + "</span></button>",
    ).join("") + "</div>";
  }

  async function openEpisode(date) {
    if (!activeName) return;
    const name = activeName;
    const list = q(".aw-memory-days");
    const detail = q(".aw-memory-episode-detail");
    if (list) list.hidden = true;
    if (detail) {
      detail.hidden = false;
      detail.innerHTML = '<button type="button" class="aw-memory-back" data-memory-back="days">&larr; ' + html(t("chat.memory.back")) + '</button><h3>' + html(date) + '</h3><div class="aw-memory-markdown">' + html(t("chat.memory.loading")) + "</div>";
    }
    const content = await loadFileContent(name, "episodes", date).catch((error) => "[Error] " + error.message);
    if (!open || activeName !== name || activeTab !== "days" || !detail) return;
    const body = detail.querySelector(".aw-memory-markdown");
    if (body) body.innerHTML = deps.renderMarkdown ? deps.renderMarkdown(content || t("chat.no_content"), name) : html(content);
  }

  function renderRoutine(data) {
    const target = q(".aw-memory-routine");
    if (!target) return;
    const card = (title, content, empty) => '<section class="aw-memory-card"><h3>' + html(title) + '</h3><div class="aw-memory-markdown">' +
      (content ? (deps.renderMarkdown ? deps.renderMarkdown(content, activeName) : html(content)) : "<p>" + html(empty) + "</p>") + "</div></section>";
    target.innerHTML = '<div class="aw-memory-state-grid">' +
      card(t("chat.memory.routine.heartbeat"), data.heartbeat, t("chat.heartbeat_not_configured")) +
      card(t("chat.memory.routine.cron"), data.cron, t("chat.cron_not_configured")) + "</div>";
  }

  function startActivityRefresh() {
    stopActivityRefresh();
    activityTimer = win.setInterval?.(() => {
      if (open && activeTab === "activity") void loadTab("activity", true);
    }, 30000) || null;
  }

  function stopActivityRefresh() {
    if (activityTimer != null) win.clearInterval?.(activityTimer);
    activityTimer = null;
  }

  function onViewportResize() {
    if (open) position(activeAnchor);
  }

  function position(anchorEl) {
    const rect = anchorEl?.getBoundingClientRect?.();
    if (!dialog || !rect) return;
    const width = Number(win.innerWidth) || 1024;
    const height = Number(win.innerHeight) || 768;
    const fullScreen = width <= 768;
    dialog.classList.toggle("is-fullscreen", fullScreen);
    if (fullScreen) {
      dialog.style.left = "0px";
      dialog.style.top = "0px";
      dialog.style.width = "100vw";
      dialog.style.height = "100dvh";
      dialog.style.setProperty("--aw-memory-tail-left", "50%");
      return;
    }
    const popWidth = Math.min(960, width - 24);
    const popHeight = Math.min(670, height - 32);
    // An anima in the left rail: open to its right, with the tail on the left edge.
    let beside = rect.right < width * 0.3 && rect.right + 14 + Math.min(popWidth, 480) <= width;
    let anchorRight = rect.right;
    if (ctx.state.embedded) {
      // In the Workspace dock, use the dock's right edge so the memory dialog
      // opens onto the stage without covering the conversation.
      const dock = ctx.state.container?.closest?.(".ws-chat-dock");
      const dockRect = dock?.getBoundingClientRect?.();
      if (dockRect && dockRect.right + 14 + 480 <= width) {
        anchorRight = dockRect.right;
        beside = true;
      }
    }
    dialog.classList.toggle("is-beside-anchor", beside);
    if (beside) {
      const sideWidth = Math.min(popWidth, width - anchorRight - 26);
      const sideTop = Math.max(12, Math.min(height - popHeight - 12, rect.top + rect.height / 2 - 48));
      dialog.style.left = (anchorRight + 14) + "px";
      dialog.style.top = sideTop + "px";
      dialog.style.width = sideWidth + "px";
      dialog.style.height = popHeight + "px";
      const tailY = Math.max(24, Math.min(popHeight - 24, rect.top + rect.height / 2 - sideTop));
      dialog.style.setProperty("--aw-memory-tail-y", tailY + "px");
      dialog.classList.remove("is-above-anchor");
      return;
    }
    const left = Math.max(12, Math.min(width - popWidth - 12, rect.left + rect.width / 2 - popWidth / 2));
    let top = rect.bottom + 14;
    if (top + popHeight > height - 12) top = Math.max(12, rect.top - popHeight - 14);
    dialog.style.left = left + "px";
    dialog.style.top = top + "px";
    dialog.style.width = popWidth + "px";
    dialog.style.height = popHeight + "px";
    dialog.style.setProperty("--aw-memory-tail-left", tailLeft(rect, { left, width: popWidth }) + "px");
    dialog.style.setProperty("--aw-memory-tail-top", top > rect.top ? "-9px" : "auto");
    dialog.classList.toggle("is-above-anchor", top < rect.top);
  }

  function openPopover(anchorEl) {
    const name = state.selectedAnima;
    if (!name) return;
    for (const instance of INSTANCES) {
      if (instance !== controls && instance.isOpen()) instance.close();
    }
    ensureShell();
    activeName = name;
    activeAnchor = anchorEl || activeAnchor;
    open = true;
    if (fileObserver) {
      fileObserver.disconnect();
      fileObserver = null;
    }
    root.hidden = false;
    scrim.hidden = false;
    q(".aw-memory-file-detail").hidden = true;
    q(".aw-memory-file-list").hidden = false;
    q(".aw-memory-episode-detail").hidden = true;
    q(".aw-memory-days").hidden = false;
    position(activeAnchor);
    switchTabWithoutLoad("state");
    renderHeader(name);
    void loadTab("state", true).then(() => renderHeader(name));
    void loadValue(name, "stats", () => api(apiPath(name, "memory/stats")), true)
      .then(() => renderHeader(name)).catch(() => {});
    q(".aw-memory-close")?.focus?.();
  }

  function close() {
    if (!open) return;
    open = false;
    stopActivityRefresh();
    if (fileObserver) {
      fileObserver.disconnect();
      fileObserver = null;
    }
    if (root) root.hidden = true;
  }

  function destroy() {
    close();
    if (documentKeyHandler) doc.removeEventListener("keydown", documentKeyHandler);
    win.removeEventListener?.("resize", onViewportResize);
    root?.remove();
    root = null;
    dialog = null;
    scrim = null;
    INSTANCES.delete(controls);
  }

  const controls = { open: openPopover, close, isOpen: () => open, destroy };
  INSTANCES.add(controls);
  return controls;
}
