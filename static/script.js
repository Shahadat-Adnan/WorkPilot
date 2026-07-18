// WorkPilot — chat frontend logic.
// No framework/build step by design — this is a single static bundle
// served directly by FastAPI, matching how simple the deployment target
// (e.g. a free Hugging Face Space) needs to stay.
//
// All /api/* calls and SSE parsing below are unchanged from before —
// only presentation logic (theme, sidebar, composer position, the
// thinking/generating status line) was touched, per Ash's request to
// keep the backend/latency/token profile untouched.

const appRoot     = document.querySelector(".app");
const chatMain    = document.getElementById("chatMain");
const chatScroll  = document.getElementById("chatScroll");
const composer    = document.getElementById("composer");
const queryInput  = document.getElementById("queryInput");
const sendBtn     = document.getElementById("sendBtn");
const welcome     = document.getElementById("welcome");
const statusDot   = document.getElementById("statusDot");
const statusText  = document.getElementById("statusText");
const sidebarToggle = document.getElementById("sidebarToggle");
const reindexBtn  = document.getElementById("reindexBtn");
const clearBtn    = document.getElementById("clearBtn");
const exampleList = document.getElementById("exampleList");

let chatHistory = [];   // [{role, content}, ...] — sent with every request
let isStreaming = false;

marked.setOptions({ breaks: false, gfm: true });

// ── Status bar + sidebar stats ───────────────────────────────────────────

function setStatus(state, text) {
  statusDot.className = "status-dot " + state;
  statusText.textContent = text;
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();

    document.getElementById("statIndexed").textContent = data.index_count ?? "—";
    document.getElementById("statTotal").textContent    = data.total_jobs ?? "—";
    document.getElementById("statScraped").textContent  = data.last_scraped
      ? data.last_scraped.replace("T", " ") : "—";
    document.getElementById("statRoles").textContent    = data.roles_tracked ?? "—";
    document.getElementById("statAnalyzer").textContent  = data.analyzer_model ?? "—";
    document.getElementById("statGenerator").textContent = data.generator_model ?? "—";

    exampleList.innerHTML = "";
    (data.example_prompts || []).forEach((prompt) => {
      const li = document.createElement("li");
      li.textContent = prompt;
      li.addEventListener("click", () => {
        queryInput.value = prompt;
        queryInput.focus();
        autoResize();
        if (window.innerWidth <= 860) appRoot.classList.add("sidebar-collapsed");
      });
      exampleList.appendChild(li);
    });

    setStatus("online", data.index_count > 0 ? "Ready" : "No jobs indexed yet");
  } catch (err) {
    setStatus("error", "Can't reach the API");
  }
}

reindexBtn.addEventListener("click", async () => {
  reindexBtn.disabled = true;
  reindexBtn.textContent = "Re-indexing…";
  try {
    const res = await fetch("/api/reindex", { method: "POST" });
    const data = await res.json();
    document.getElementById("statIndexed").textContent = data.index_count;
    setStatus("online", "Re-indexed");
  } catch (err) {
    setStatus("error", "Re-index failed");
  } finally {
    reindexBtn.disabled = false;
    reindexBtn.textContent = "Re-index jobs";
  }
});

clearBtn.addEventListener("click", async () => {
  chatHistory = [];
  chatScroll.innerHTML = "";
  chatScroll.appendChild(welcome);
  welcome.style.display = "";
  chatMain.classList.remove("chat--active"); // composer returns to centered state
  try { await fetch("/api/clear-cache", { method: "POST" }); } catch (err) { /* non-fatal */ }
});

// Single toggle controls the sidebar on both desktop and mobile — only
// the brand row (toggle + "WorkPilot" title) stays visible when closed,
// everything else lives in .sidebar-body and collapses with it.
sidebarToggle.addEventListener("click", () => {
  const collapsed = appRoot.classList.toggle("sidebar-collapsed");
  sidebarToggle.setAttribute("aria-expanded", String(!collapsed));
});

// ── Rendering ─────────────────────────────────────────────────────────────

function scrollToBottom() {
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

function addUserMessage(text) {
  welcome.style.display = "none";
  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `<div class="bubble"></div>`;
  row.querySelector(".bubble").textContent = text;
  chatScroll.appendChild(row);
  scrollToBottom();
}

// Thinking → Generating status row. Purely a text swap on a timer; it
// gets removed the moment the first real chunk arrives (see below), so
// on fast answers "Generating…" may never even appear.
function addThinkingRow() {
  const row = document.createElement("div");
  row.className = "msg-row assistant thinking";
  row.innerHTML = `<div class="bubble"><span>Thinking…</span></div>`;
  chatScroll.appendChild(row);
  scrollToBottom();
  return row;
}

// ── Job result formatting ─────────────────────────────────────────────────
// The agent's answer is plain markdown text (one <br>-joined paragraph per
// job, e.g. "1.<br>Title: ...<br>Company: ...<br>URL: https://...<br>Skills:
// ..."). We can't change what the backend sends (per Ash: no backend/latency
// changes), so all of the "boards", chips, and the short "View job" link are
// built here by parsing that already-rendered markdown into structured DOM.

// Pulls "Key: value" pairs (and a leading "1." index, in either "1." or
// "1. Title: ..." form) out of one job paragraph's rendered HTML.
function extractJobFields(innerHTML) {
  const lines = innerHTML.split(/<br\s*\/?>/i).map((l) => l.trim()).filter(Boolean);
  const fields = {};   // lowercase key -> { label, value }
  const order = [];    // preserves field order for anything we don't special-case
  let skills = [];
  let url = "";
  let index = null;
  let pendingKey = null; // set when a "Key:" line has no value — the actual
                          // value (e.g. the URL itself) is on the next line

  function assignField(key, label, value, tmp) {
    if (key === "skills") {
      skills = value.split(",").map((s) => s.trim()).filter(Boolean);
    } else if (key === "url" || key === "link") {
      const anchor = tmp.querySelector("a[href]");
      url = anchor ? anchor.getAttribute("href") : value;
    } else {
      fields[key] = { label, value };
      order.push(key);
    }
  }

  lines.forEach((rawLine) => {
    const tmp = document.createElement("div");
    tmp.innerHTML = rawLine;
    let text = tmp.textContent.trim();

    const numMatch = text.match(/^(\d+)\.\s*(.*)$/);
    if (numMatch) {
      index = numMatch[1];
      text = numMatch[2].trim();
      if (!text) return; // the index was alone on this line
    }

    // A bare URL is never itself a "key: value" line — without this guard
    // "https://..." gets misread as key="https", value="//...", which is
    // exactly what silently broke the URL extraction.
    if (/^https?:\/\//i.test(text)) {
      if (pendingKey) {
        assignField(pendingKey, pendingKey, text, tmp);
        pendingKey = null;
      }
      return;
    }

    const m = text.match(/^([A-Za-z][A-Za-z ]*):\s*([\s\S]*)$/);
    if (m) {
      const key = m[1].trim().toLowerCase();
      const label = m[1].trim();
      const value = m[2].trim();
      if (!value) {
        pendingKey = key; // e.g. "URL:" with nothing after it — wait for the next line
        return;
      }
      pendingKey = null;
      assignField(key, label, value, tmp);
      return;
    }

    if (pendingKey) {
      // This line is the value for the previous label-only line.
      assignField(pendingKey, pendingKey, text, tmp);
      pendingKey = null;
    }
  });

  return { fields, order, skills, url, index };
}

// Deterministic per-skill icon + pastel color, so the same skill always
// looks the same across cards without needing a hand-maintained list for
// every possible skill the agent might return.
const SKILL_ICONS = {
  aws: "☁️", azure: "☁️", gcp: "☁️", docker: "🐳", kubernetes: "☸️", kubeflow: "🚀",
  git: "🔧", github: "🔧", python: "🐍", java: "☕", javascript: "🟨", typescript: "🟦",
  sql: "🗄️", r: "📊", scala: "🔴", "machine learning": "🤖", "deep learning": "🧠",
  nlp: "💬", statistics: "📈", algorithms: "🧮", hadoop: "🐘", spark: "⚡",
  linux: "🐧", excel: "📗", tensorflow: "🔶", pytorch: "🔥", "rest api": "🔌",
  "vector database": "🗃️", "computer vision": "👁️", transformers: "🔁",
  mlflow: "📦", "hugging face": "🤗", langchain: "⛓️",
};

// Real brand logos (via the Simple Icons CDN) for skills that are an
// actual product/company — generic concepts (Machine Learning, Algorithms,
// Statistics, REST API, NLP, etc.) don't have an "authentic" logo of their
// own, so those deliberately have no entry here and keep the emoji above.
// Keys are the skill name lowercased with spaces/dots/hyphens stripped.
const SKILL_LOGO_SLUGS = {
  python: "python", java: "java", javascript: "javascript", typescript: "typescript",
  r: "r", golang: "go", go: "go", rust: "rust", php: "php", ruby: "ruby",
  swift: "swift", kotlin: "kotlin", cplusplus: "cplusplus", "c++": "cplusplus",
  csharp: "csharp", "c#": "csharp", html: "html5", html5: "html5", css: "css3", css3: "css3",
  docker: "docker", kubernetes: "kubernetes", k8s: "kubernetes",
  git: "git", github: "github", gitlab: "gitlab",
  linux: "linux", nodejs: "nodedotjs", node: "nodedotjs",
  react: "react", reactjs: "react", vue: "vuedotjs", vuejs: "vuedotjs", angular: "angular",
  django: "django", flask: "flask", fastapi: "fastapi", express: "express", expressjs: "express",
  graphql: "graphql",
  aws: "amazonaws", amazonwebservices: "amazonaws",
  azure: "microsoftazure", microsoftazure: "microsoftazure",
  gcp: "googlecloud", googlecloud: "googlecloud",
  excel: "microsoftexcel", microsoftexcel: "microsoftexcel",
  tensorflow: "tensorflow", pytorch: "pytorch", numpy: "numpy", pandas: "pandas",
  scikitlearn: "scikitlearn", jupyter: "jupyter", huggingface: "huggingface",
  openai: "openai",
  mysql: "mysql", postgresql: "postgresql", mongodb: "mongodb", redis: "redis",
  elasticsearch: "elasticsearch", sqlite: "sqlite",
  spark: "apachespark", apachespark: "apachespark",
  hadoop: "apachehadoop", apachehadoop: "apachehadoop",
  airflow: "apacheairflow", apacheairflow: "apacheairflow",
  kafka: "apachekafka", apachekafka: "apachekafka",
  tableau: "tableau", powerbi: "powerbi", looker: "looker",
  snowflake: "snowflake", databricks: "databricks",
  jenkins: "jenkins", terraform: "terraform", ansible: "ansible",
  grafana: "grafana", prometheus: "prometheus", scala: "scala",
};

const SKILL_PALETTE = [
  { bg: "#E9F7EF", fg: "#1B7A4B" },
  { bg: "#E9F1FB", fg: "#2B5FAD" },
  { bg: "#FEF3E4", fg: "#B4620A" },
  { bg: "#F4EBFB", fg: "#7A3FB5" },
  { bg: "#FDECEC", fg: "#C23B3B" },
  { bg: "#E8F6F6", fg: "#0E8A8A" },
  { bg: "#FFF7E0", fg: "#A88400" },
];
function skillStyle(name) {
  const key = name.toLowerCase();
  const logoKey = key.replace(/[.\-\s]/g, "");
  let hash = 0;
  for (let i = 0; i < key.length; i++) hash = (hash * 31 + key.charCodeAt(i)) >>> 0;
  const color = SKILL_PALETTE[hash % SKILL_PALETTE.length];
  return { icon: SKILL_ICONS[key] || "🏷️", logoSlug: SKILL_LOGO_SLUGS[logoKey] || null, ...color };
}

// Picks a friendly label for the primary action button based on where the
// link points — "Apply on LinkedIn" reads a lot better than a generic
// "View job" when we actually know the source.
function applyLabel(url) {
  try {
    const host = new URL(url).hostname;
    if (host.includes("linkedin")) return "Apply on LinkedIn";
    if (host.includes("indeed")) return "Apply on Indeed";
  } catch (err) { /* malformed/relative URL — fall through to the generic label */ }
  return "Apply now";
}

function buildJobCard({ fields, order, skills, url, index }) {
  const card = document.createElement("div");
  card.className = "job-card";

  const topRow = document.createElement("div");
  topRow.className = "job-card-top";

  const left = document.createElement("div");
  left.className = "job-card-left";
  if (index) {
    const badge = document.createElement("span");
    badge.className = "job-badge";
    badge.textContent = `Job ${index}`;
    left.appendChild(badge);
  }
  const titleEl = document.createElement("div");
  titleEl.className = "job-title";
  titleEl.textContent = (fields.title && fields.title.value) || "Untitled role";
  left.appendChild(titleEl);
  if (fields.company) {
    const companyEl = document.createElement("div");
    companyEl.className = "job-company";
    companyEl.textContent = fields.company.value;
    left.appendChild(companyEl);
  }
  if (fields.location) {
    const locEl = document.createElement("div");
    locEl.className = "job-location";
    locEl.textContent = fields.location.value;
    left.appendChild(locEl);
  }
  topRow.appendChild(left);
  card.appendChild(topRow);

  if (url) {
    const primary = document.createElement("a");
    primary.className = "job-btn-primary";
    primary.href = url;
    primary.target = "_blank";
    primary.rel = "noopener noreferrer";
    primary.textContent = applyLabel(url);
    card.appendChild(primary);
  }

  if (skills.length) {
    const label = document.createElement("div");
    label.className = "job-skills-label";
    label.textContent = "Skills required:";
    card.appendChild(label);

    const skillsWrap = document.createElement("div");
    skillsWrap.className = "job-skills";
    skills.forEach((s) => {
      const { icon, bg, fg, logoSlug } = skillStyle(s);
      const chip = document.createElement("span");
      chip.className = "skill-chip";
      chip.style.background = bg;
      chip.style.color = fg;

      if (logoSlug) {
        const img = document.createElement("img");
        img.className = "skill-chip-logo";
        img.src = `https://cdn.simpleicons.org/${logoSlug}`;
        img.alt = "";
        img.width = 13;
        img.height = 13;
        // If the CDN is unreachable or a slug turns out wrong, fall back
        // to the generic emoji rather than leaving a broken image icon.
        img.onerror = () => { img.replaceWith(document.createTextNode(icon + " ")); };
        chip.appendChild(img);
        chip.appendChild(document.createTextNode(" " + s));
      } else {
        chip.textContent = `${icon} ${s}`;
      }

      skillsWrap.appendChild(chip);
    });
    card.appendChild(skillsWrap);
  }

  // Anything left over (salary, posted date, or any other field the agent
  // includes that we don't have a dedicated slot for) becomes a quiet
  // "Label: value | Label: value" footer line.
  const footerKeys = order.filter((k) => k !== "title" && k !== "company" && k !== "location");
  if (footerKeys.length) {
    const footer = document.createElement("div");
    footer.className = "job-footer";
    footer.textContent = footerKeys.map((k) => `${fields[k].label}: ${fields[k].value}`).join("  |  ");
    card.appendChild(footer);
  }

  return card;
}

// The agent's answer format isn't guaranteed to land in separate
// paragraphs — sometimes the summary, a location header, and the first
// job all end up <br>-joined inside one single paragraph. So instead of
// grouping by paragraph boundaries, this flattens every line from every
// paragraph into one ordered stream and classifies line-by-line, which
// works no matter how the backend happened to chunk things.
function classifyLine(text) {
  if (/^Found\s+\d+\s+job/i.test(text)) return "summary";
  if (/^\d+\.\s*(Title:.*)?$/i.test(text)) return "job-start";
  if (/^[A-Za-z][A-Za-z ]*:\s*/.test(text)) return "field";
  // A section header ("📍 Jobs in X", "📋 Other Locations", "🏠 Remote/WFH
  // Jobs", or whatever wording the agent uses) — but this must require an
  // actual signal (an emoji, or one of the known phrases), not just "line
  // is short". Word-count alone was too loose: an ordinary analytical
  // intro like "Here's a breakdown of key skills from the listed jobs:"
  // is also short and has no ending period, and was being misread as a
  // header, which incorrectly dragged a completely unrelated answer into
  // the job-results formatting.
  const hasEmoji = /\p{Extended_Pictographic}/u.test(text);
  const isKnownPhrase = /Jobs in|Other Locations/i.test(text);
  const wordCount = text.split(/\s+/).filter(Boolean).length;
  if ((hasEmoji || isKnownPhrase) && wordCount > 0 && wordCount <= 8 && !/[.?!:,]\s*$/.test(text)) {
    return "header";
  }
  return "prose";
}

function enhanceJobCards(container) {
  const allChildren = Array.from(container.children);
  // A location header can arrive as a plain paragraph OR as a real
  // markdown heading (e.g. "### 📍 Jobs in Kolkata" -> <h3>) — headings
  // were previously invisible to this function entirely, and worse, an
  // earlier version of the <hr> cleanup below was deleting them outright
  // since they aren't <p> tags. Both are now handled explicitly.
  const blocks = allChildren.filter((el) => el.tagName === "P" || /^H[1-6]$/.test(el.tagName));
  if (!blocks.length) return;

  const items = [];
  blocks.forEach((el) => {
    if (el.tagName !== "P") {
      // A real markdown heading is only treated as a job-location header
      // when it actually looks like one (see classifyLine's hasEmoji/
      // isKnownPhrase check) — NOT unconditionally just because it's an
      // <h1-6> tag. Detailed analytical/knowledge answers are explicitly
      // instructed (see generator.py) to use their own ## section
      // headers ("## Key Differences", etc.), and treating every one of
      // those as a location header wrongly pulled the whole answer into
      // the job-results layout. This is the same classifyLine() used for
      // plain-paragraph lines below, just applied to a heading element's
      // text instead of guessing "any heading = header".
      const text = el.textContent.trim();
      const kind = classifyLine(text);
      if (kind === "header") {
        items.push({ html: el.innerHTML, text, forcedKind: "header" });
      } else {
        // Not a job-location header — treat its text like ordinary
        // prose so it isn't silently dropped, just no longer forces
        // job-card restructuring on its own.
        items.push({ html: el.innerHTML, text });
      }
      return;
    }
    el.innerHTML.split(/<br\s*\/?>/i).forEach((html) => {
      const trimmed = html.trim();
      if (!trimmed) return;
      const tmp = document.createElement("div");
      tmp.innerHTML = trimmed;
      items.push({ html: trimmed, text: tmp.textContent.trim() });
    });
  });

  // Only these three line types are trustworthy signals that this message
  // actually contains job-search results — a bare "field" line (e.g. a
  // "Note: ..." in an unrelated answer) must never on its own trigger the
  // restructuring below.
  const kindOf = (it) => it.forcedKind || classifyLine(it.text);
  const firstResultIdx = items.findIndex((it) => {
    const kind = kindOf(it);
    return kind === "summary" || kind === "header" || kind === "job-start";
  });
  if (firstResultIdx === -1) return;

  const board = document.createElement("div");
  board.className = "results-board";

  let jobLines = null;
  let lastResultIdx = firstResultIdx - 1;
  const flushJob = () => {
    if (jobLines && jobLines.length) {
      board.appendChild(buildJobCard(extractJobFields(jobLines.join("<br>"))));
    }
    jobLines = null;
  };

  for (let i = firstResultIdx; i < items.length; i++) {
    const kind = kindOf(items[i]);
    if (kind === "summary") {
      flushJob();
      const el = document.createElement("div");
      el.className = "results-summary";
      el.innerHTML = items[i].html;
      board.appendChild(el);
    } else if (kind === "header") {
      flushJob();
      const el = document.createElement("div");
      el.className = "location-heading";
      el.innerHTML = items[i].html;
      board.appendChild(el);
    } else if (kind === "job-start") {
      flushJob();
      jobLines = [items[i].html];
    } else if (kind === "field") {
      // A field line with nothing preceding it (no "N." index) still
      // starts an implicit job — just without a numbered badge.
      (jobLines || (jobLines = [])).push(items[i].html);
    } else {
      break; // genuine prose — the results run ends here
    }
    lastResultIdx = i;
  }
  flushJob();

  // Rebuild the bubble: pull the whole results run out into `board`, and
  // preserve anything before/after it (e.g. a trailing "want me to narrow
  // this down?") as plain paragraphs so nothing the agent wrote is lost.
  const leadingProse = items.slice(0, firstResultIdx);
  const trailingProse = items.slice(lastResultIdx + 1);
  const makeParagraph = (its) => {
    const p = document.createElement("p");
    p.innerHTML = its.map((it) => it.html).join("<br>");
    return p;
  };

  // The agent sometimes separates entries with "---" (rendered as <hr>).
  // Those are never part of a block we've already captured above, so they
  // just get stranded once the surrounding blocks are removed — strip
  // only genuine <hr> separators (never anything else) that fall within
  // the range we're restructuring.
  const firstIdx = allChildren.indexOf(blocks[0]);
  const lastIdx = allChildren.indexOf(blocks[blocks.length - 1]);
  allChildren.slice(firstIdx, lastIdx + 1).forEach((el) => {
    if (el.tagName === "HR") el.remove();
  });

  const placeholder = document.createComment("results");
  blocks[0].before(placeholder);
  blocks.forEach((el) => el.remove());

  const replacement = [];
  if (leadingProse.length) replacement.push(makeParagraph(leadingProse));
  replacement.push(board);
  if (trailingProse.length) replacement.push(makeParagraph(trailingProse));
  placeholder.replaceWith(...replacement);
}

function renderAssistantContent(bubbleEl, markdownText, intent) {
  bubbleEl.innerHTML = marked.parse(markdownText);
  // Job-card restructuring must only run for actual job-listing answers.
  // Previously this was guessed from the rendered markdown's shape (any
  // heading was treated as a location header — see enhanceJobCards),
  // which misfired on "detailed" analytical/knowledge answers: those are
  // explicitly instructed (see generator.py) to use Markdown ## headers
  // for their own section structure, and that alone was enough to
  // wrongly trigger the job-results layout, stripping the answer's
  // white bubble background.
  //
  // Fix: use the actual intent the backend already determined (now sent
  // on every chunk event — see api.py) instead of re-guessing it from
  // text patterns. off_topic/analytical/knowledge can never legitimately
  // contain job cards, so they always skip this step. "search" and
  // "cached" (a cache hit could be a cached search-intent answer, and
  // this endpoint doesn't currently track the original intent through
  // the cache) still run the existing content-based heuristic below,
  // which only restructures on real job-listing signals.
  if (intent === "analytical" || intent === "knowledge" || intent === "off_topic") {
    return;
  }
  enhanceJobCards(bubbleEl);
}

function addBadgeRow(intent, fromCache) {
  const labels = {
    search: "search", analytical: "analysis",
    knowledge: "knowledge", off_topic: "off-topic", cached: "cached",
  };
  const row = document.createElement("div");
  row.className = "badge-row";
  const label = fromCache ? labels.cached : (labels[intent] || "search");
  row.innerHTML = `<span class="badge">${label}</span>`;
  chatScroll.appendChild(row);
  scrollToBottom();
}

// ── Sending messages / SSE consumption ───────────────────────────────────

function autoResize() {
  queryInput.style.height = "auto";
  queryInput.style.height = Math.min(queryInput.scrollHeight, 160) + "px";
}
queryInput.addEventListener("input", autoResize);

queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    composer.requestSubmit();
  }
});

composer.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = queryInput.value.trim();
  if (!query || isStreaming) return;

  chatMain.classList.add("chat--active"); // composer moves to (and stays at) the bottom from here on

  queryInput.value = "";
  autoResize();
  addUserMessage(query);

  const historyForRequest = chatHistory.slice(-8); // last 4 turns, matching the analyzer's own window
  chatHistory.push({ role: "user", content: query });

  isStreaming = true;
  sendBtn.disabled = true;
  setStatus("busy", "Thinking…");

  const thinkingRow = addThinkingRow();
  const thinkingLabel = thinkingRow.querySelector("span");
  // Thinking → Generating at 10s, but only if no output has arrived yet.
  // The moment a chunk shows up (below), this timer is cleared, so a
  // fast answer never even shows "Generating…".
  const generatingTimer = setTimeout(() => {
    thinkingLabel.textContent = "Generating…";
  }, 10000);

  let assistantRow = null;
  let bubbleEl = null;
  let fullAnswer = "";
  let currentIntent = null; // set as soon as the backend knows it (see api.py) — before intent is known, restructuring is safely skipped since no chunk has content yet anyway

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, chat_history: historyForRequest }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const events = buffer.split("\n\n");
      buffer = events.pop(); // last (possibly incomplete) chunk stays buffered

      for (const raw of events) {
        const line = raw.trim();
        if (!line.startsWith("data:")) continue;
        const payload = JSON.parse(line.slice(5).trim());

        if (payload.chunk) {
          if (!assistantRow) {
            clearTimeout(generatingTimer); // real output has started — drop the status line for good
            thinkingRow.remove();
            assistantRow = document.createElement("div");
            assistantRow.className = "msg-row assistant";
            assistantRow.innerHTML = `<div class="bubble"></div>`;
            chatScroll.appendChild(assistantRow);
            bubbleEl = assistantRow.querySelector(".bubble");
          }
          if (payload.intent) currentIntent = payload.intent;
          fullAnswer += payload.chunk;
          renderAssistantContent(bubbleEl, fullAnswer, currentIntent);
          scrollToBottom();
        }

        if (payload.done) {
          clearTimeout(generatingTimer);
          if (!assistantRow) thinkingRow.remove(); // shouldn't happen, but stay safe
          chatHistory.push({ role: "assistant", content: fullAnswer });
          addBadgeRow(payload.intent, payload.from_cache);
          setStatus("online", "Ready");
        }
      }
    }
  } catch (err) {
    clearTimeout(generatingTimer);
    thinkingRow.remove();
    const errorRow = document.createElement("div");
    errorRow.className = "msg-row assistant";
    errorRow.innerHTML = `<div class="bubble">Connection error — is the API running?</div>`;
    chatScroll.appendChild(errorRow);
    setStatus("error", "Connection lost");
  } finally {
    isStreaming = false;
    sendBtn.disabled = false;
    scrollToBottom();
  }
});

// ── Init ──────────────────────────────────────────────────────────────────

loadStatus();
