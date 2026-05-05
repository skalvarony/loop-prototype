// LOOP web UI — SSE client + DOM updater.
// Two views: Timeline (chronological) and Grouped (by agent/phase).

(function () {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const $id = (id) => document.getElementById(id);

  // ============================================================
  // Streams metadata (matches the backend agent names)
  // ============================================================

  // Per-million-token pricing for the models we use. Anthropic publishes these
  // separately for every model; new ones can be added here without touching
  // any other code.
  const MODEL_PRICING = {
    "claude-sonnet-4-6":         { in: 3.0,  out: 15.0 },
    "claude-opus-4-7":           { in: 15.0, out: 75.0 },
    "claude-haiku-4-5":          { in: 1.0,  out: 5.0 },
    "claude-haiku-4-5-20251001": { in: 1.0,  out: 5.0 },
  };

  function priceFor(model) {
    // Default to Sonnet if we get an unknown model back, so we never
    // under-report cost.
    return MODEL_PRICING[model] || MODEL_PRICING["claude-sonnet-4-6"];
  }

  function eventCost(e) {
    if (e.type !== "llm_response") return 0;
    const p = priceFor(e.model);
    return ((e.input_tokens || 0) / 1_000_000) * p.in
         + ((e.output_tokens || 0) / 1_000_000) * p.out;
  }

  const AGENT_META = {
    cluster_detector:        { label: "ClusterDetector",       stream: "6",    isSub: false },
    impact_assessor:         { label: "ImpactAssessor",        stream: "6",    isSub: false },
    cross_stream_router:     { label: "CrossStreamRouter",     stream: "l9",   isSub: false },
    deal_auditor:            { label: "DealAuditor",           stream: "1",    isSub: true },
    merchant_health_monitor: { label: "MerchantHealthMonitor", stream: "2",    isSub: true },
    chatbot_intelligence:    { label: "ChatbotIntelligence",   stream: "6",    isSub: true },
    action_drafter:          { label: "ActionDrafter",         stream: "meta", isSub: false },
    executive_reporter:      { label: "ExecutiveReporter",     stream: "meta", isSub: false },
    pipeline:                { label: "Pipeline",              stream: "meta", isSub: false },
  };

  // ============================================================
  // State
  // ============================================================

  const state = {
    eventSource: null,
    runStartedAt: null,
    eventCount: 0,
    events: [],            // all received events, in arrival order
    view: "timeline",      // "timeline" | "grouped"
    totals: {
      calls: 0,
      tokensIn: 0,
      tokensOut: 0,
      costUsd: 0,
    },
  };

  // ============================================================
  // Helpers
  // ============================================================

  function fmtTime(ts) {
    if (!ts) return "";
    const d = new Date(ts);
    return d.toLocaleTimeString("en-US", {
      hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit",
    });
  }

  function fmtAgent(agent) {
    if (!agent) return "—";
    return AGENT_META[agent]?.label || agent.replace(/_/g, " ");
  }

  function fmtCost(usd) { return "$" + (usd || 0).toFixed(4); }

  function fmtTokens(n) {
    n = n || 0;
    if (n < 1000) return String(n);
    if (n < 10000) return (n / 1000).toFixed(1) + "k";
    return Math.round(n / 1000) + "k";
  }

  function escapeHtml(s) {
    if (s == null) return "";
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function setStatusPill(text, cls) {
    const pill = $id("status-pill");
    pill.textContent = text;
    pill.className = "pill pill-" + cls;
  }

  function setAgentState(agentName, stateName) {
    const card = $id("agent-" + agentName);
    if (!card) return;
    card.classList.remove("idle", "active", "complete", "error");
    card.classList.add(stateName);
    const stateEl = card.querySelector(".agent-state");
    if (stateEl) stateEl.textContent = stateName;
  }

  function resetAgentStates() {
    document.querySelectorAll(".agent-card").forEach((c) => {
      c.classList.remove("active", "complete", "error");
      c.classList.add("idle");
      const s = c.querySelector(".agent-state");
      if (s) s.textContent = "idle";
    });
  }

  // ============================================================
  // Markdown renderer (minimal but correct: headings, bold, code, lists)
  // ============================================================

  function processInline(text) {
    let s = escapeHtml(text);
    // **bold** — non-greedy
    s = s.replace(/\*\*([^*]+?)\*\*/g, "<strong>$1</strong>");
    // *italic* — non-greedy, must not be **
    s = s.replace(/(?<!\*)\*([^*]+?)\*(?!\*)/g, "<em>$1</em>");
    // `code`
    s = s.replace(/`([^`]+?)`/g, "<code>$1</code>");
    return s;
  }

  function renderMarkdown(md) {
    if (!md) return "";
    const lines = md.split("\n");
    const out = [];
    let inList = false;

    for (const raw of lines) {
      const line = raw;
      if (line.startsWith("# ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<h2>" + processInline(line.slice(2)) + "</h2>");
      } else if (line.startsWith("## ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<h2>" + processInline(line.slice(3)) + "</h2>");
      } else if (line.startsWith("### ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<h3>" + processInline(line.slice(4)) + "</h3>");
      } else if (line.startsWith("- ")) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push("<li>" + processInline(line.slice(2)) + "</li>");
      } else if (line.trim() === "") {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("");
      } else {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<p>" + processInline(line) + "</p>");
      }
    }
    if (inList) out.push("</ul>");
    return out.join("\n");
  }

  // ============================================================
  // Event card rendering (used by both views)
  // ============================================================

  function eventCardHtml(event) {
    const time = fmtTime(event.ts);
    const agent = event.agent ? fmtAgent(event.agent) : "";
    let body = "";

    switch (event.type) {
      case "pipeline_start":
        body = `<div class="evt-detail">
          run_id <code>${escapeHtml(event.run_id)}</code> · max_clusters=${event.max_clusters}
        </div>`;
        break;

      case "agent_start":
        body = `<div class="evt-agent">${agent}</div>
          <div class="evt-detail">${escapeHtml(event.input_summary || "")}</div>`;
        break;

      case "agent_complete":
        body = `<div class="evt-agent">${agent}</div>
          <div class="evt-detail">${escapeHtml(event.output_summary || "")}</div>
          <div class="evt-stat">${event.duration_ms}ms</div>`;
        break;

      case "sub_agent_invoked":
        body = `<div class="evt-agent">${escapeHtml(event.parent ? fmtAgent(event.parent) : "")} → ${agent}</div>
          <div class="evt-detail">L9 router invoking sub-agent</div>`;
        break;

      case "sql_query":
        body = `<div class="evt-agent">${agent}</div>
          <div class="evt-detail">${event.rows_returned} row${event.rows_returned === 1 ? "" : "s"} returned · ${event.duration_ms}ms${event.params_count ? " · " + event.params_count + " param(s)" : ""}</div>
          <details><summary>view SQL</summary>
            <div class="code">${escapeHtml(event.query)}</div>
          </details>`;
        break;

      case "llm_prompt": {
        const sys = event.system || "";
        const msgsCount = (event.messages || []).length;
        const tools = (event.tools || []).filter(Boolean);
        body = `<div class="evt-agent">${agent}</div>
          <div class="evt-detail">${escapeHtml(event.model || "")} · ${msgsCount} message(s)${tools.length ? " · tools: " + tools.map(escapeHtml).join(", ") : ""}</div>
          ${sys ? `<details><summary>system prompt</summary><div class="code">${escapeHtml(sys)}</div></details>` : ""}
          ${msgsCount ? `<details><summary>user messages</summary><div class="code">${escapeHtml((event.messages || []).map((m) => `[${m.role}] ${m.text}`).join("\n\n"))}</div></details>` : ""}`;
        break;
      }

      case "llm_response": {
        const tokens = `${fmtTokens(event.input_tokens)} → ${fmtTokens(event.output_tokens)}`;
        const tu = (event.tool_uses || []);
        let tuPart = "";
        if (tu.length) {
          const lines = tu.map((t) => `→ ${escapeHtml(t.name)}(${escapeHtml(JSON.stringify(t.input))})`).join("\n");
          tuPart = `<div class="code">${lines}</div>`;
        }
        body = `<div class="evt-agent">${agent}</div>
          <div class="evt-detail">stop_reason=<code>${escapeHtml(event.stop_reason || "")}</code> · ${event.duration_ms}ms</div>
          <div class="evt-stat">${tokens} tokens</div>
          ${tuPart}
          ${event.text ? `<details><summary>response text</summary><div class="code">${escapeHtml(event.text)}</div></details>` : ""}`;
        break;
      }

      case "cluster_selected":
        body = `<div class="evt-agent">${escapeHtml(event.cluster_id)}</div>
          <div class="evt-detail">${escapeHtml(event.root_cause)} · severity=${escapeHtml(event.severity)} · ${event.n_escalations} escalations · ${event.n_merchants} merchants · ${event.n_deals} deals</div>`;
        break;


      case "memo_written":
        body = `<div class="evt-agent">${escapeHtml(event.memo_id || "")}</div>
          <div class="evt-detail">${escapeHtml(event.title || "")}</div>
          <div class="evt-stat">auto: ${event.n_triggered || 0} · pending: ${event.n_pending || 0} · ${escapeHtml(event.memo_path || "")}</div>`;
        break;

      case "pipeline_complete":
        body = `<div class="evt-agent">${event.failed ? "Pipeline FAILED" : "Pipeline complete"}</div>
          <div class="evt-detail">${event.failed ? escapeHtml(event.error || "") : `${event.total_calls || 0} calls · ${fmtTokens(event.total_input_tokens || 0)} in / ${fmtTokens(event.total_output_tokens || 0)} out · ${fmtCost(event.total_cost_usd || 0)}`}</div>`;
        break;

      case "error":
      case "agent_error":
        body = `<div class="evt-agent">${event.where ? escapeHtml(event.where) : (agent || "error")}</div>
          <div class="evt-detail" style="color:var(--terracotta)">${escapeHtml(event.message || "")}</div>`;
        break;

      default:
        body = `<div class="evt-agent">${escapeHtml(event.type)}</div>`;
    }

    return `<div class="evt">
        <span class="evt-time">${time}</span>
        <span class="evt-tag tag-${event.type}">${event.type.replace(/_/g, " ")}</span>
        <div class="evt-body">${body}</div>
      </div>`;
  }

  // ============================================================
  // Timeline view (chronological list)
  // ============================================================

  function renderTimelineView() {
    const log = $id("log");
    log.innerHTML = "";
    const renderable = state.events.filter((e) => e.type !== "heartbeat");
    if (renderable.length === 0) {
      log.innerHTML = '<div class="log-empty">Click "Run pipeline" to start. Events stream in real time.</div>';
      return;
    }
    for (const event of renderable) {
      const div = document.createElement("div");
      div.innerHTML = eventCardHtml(event).trim();
      log.appendChild(div.firstChild);
    }
    log.scrollTop = log.scrollHeight;
  }

  function appendTimelineEvent(event) {
    if (state.view !== "timeline") return;
    if (event.type === "heartbeat") return;
    const log = $id("log");
    const empty = log.querySelector(".log-empty");
    if (empty) empty.remove();

    // If this is an llm_response, remove any active thinking indicator.
    if (event.type === "llm_response") {
      removeThinkingIndicator();
    }

    const div = document.createElement("div");
    div.innerHTML = eventCardHtml(event).trim();
    log.appendChild(div.firstChild);

    // If this is an llm_prompt, append a thinking indicator that will be
    // replaced when the response arrives.
    if (event.type === "llm_prompt") {
      addThinkingIndicator(event.agent, event.ts);
    }

    log.scrollTop = log.scrollHeight;
  }

  // ============================================================
  // Live thinking indicator (during LLM idle)
  // ============================================================

  let _thinkingTimer = null;

  function addThinkingIndicator(agent, sinceTs) {
    removeThinkingIndicator();
    const log = $id("log");
    const div = document.createElement("div");
    div.id = "thinking-indicator";
    div.className = "thinking-pill";
    const label = AGENT_META[agent]?.label || agent;
    div.innerHTML = `
      <span class="dots"><span></span><span></span><span></span></span>
      <span><strong>${escapeHtml(label)}</strong> is reasoning…</span>
      <span class="elapsed" data-since="${sinceTs}">0.0s</span>`;
    log.appendChild(div);

    if (_thinkingTimer) clearInterval(_thinkingTimer);
    _thinkingTimer = setInterval(() => {
      const el = div.querySelector(".elapsed");
      if (!el) return;
      const since = parseInt(el.dataset.since, 10);
      const sec = ((Date.now() - since) / 1000).toFixed(1);
      el.textContent = sec + "s";
    }, 100);
    log.scrollTop = log.scrollHeight;
  }

  function removeThinkingIndicator() {
    const ti = $id("thinking-indicator");
    if (ti) ti.remove();
    if (_thinkingTimer) {
      clearInterval(_thinkingTimer);
      _thinkingTimer = null;
    }
  }

  // ============================================================
  // Grouped view (by agent / phase)
  // ============================================================

  function buildGroups() {
    /**
     * Returns an ordered list of phases. Each phase corresponds to
     * a top-level agent_start. Sub-agents (deal_auditor, etc.) become
     * nested phases inside their parent (cross_stream_router).
     */
    const phases = [];
    const phaseStack = []; // stack of currently-open phases by agent name

    for (const e of state.events) {
      if (e.type === "heartbeat") continue;

      if (e.type === "agent_start") {
        const meta = AGENT_META[e.agent] || { label: e.agent, stream: "meta", isSub: false };
        const phase = {
          agent: e.agent,
          label: meta.label,
          stream: meta.stream,
          isSub: meta.isSub,
          inputSummary: e.input_summary || "",
          outputSummary: "",
          startedAt: e.ts,
          endedAt: null,
          durationMs: 0,
          events: [],
          children: [],
          state: "active",
        };
        if (phaseStack.length && meta.isSub) {
          // Nest under current parent (the router)
          phaseStack[phaseStack.length - 1].children.push(phase);
        } else {
          phases.push(phase);
        }
        phaseStack.push(phase);
      } else if (e.type === "agent_complete") {
        const idx = phaseStack.findIndex((p) => p.agent === e.agent);
        if (idx >= 0) {
          const p = phaseStack[idx];
          p.endedAt = e.ts;
          p.durationMs = e.duration_ms || (e.ts - p.startedAt);
          p.outputSummary = e.output_summary || "";
          p.state = "complete";
          phaseStack.splice(idx, 1);
        }
      } else if (e.type === "agent_error") {
        const idx = phaseStack.findIndex((p) => p.agent === e.agent);
        if (idx >= 0) {
          phaseStack[idx].state = "error";
          phaseStack[idx].outputSummary = "ERROR: " + (e.message || "");
        }
      } else {
        // Attach to a matching open phase. Events that don't belong to a
        // specific agent (pipeline_start, cluster_selected, impact_computed,
        // plan_finalized, memo_written, pipeline_complete) are skipped from
        // the Grouped view: they're already represented as artifact cards
        // in the left pane and they live in the Timeline view if needed.
        const target = [...phaseStack].reverse().find((p) => p.agent === e.agent);
        if (target) {
          target.events.push(e);
        }
      }
    }
    return phases;
  }

  function phaseHtml(phase, isChild = false) {
    const eventsHtml = phase.events.map(eventCardHtml).join("");
    const childrenHtml = (phase.children || []).map((c) => phaseHtml(c, true)).join("");
    const stateClass = phase.state === "complete" ? "" :
                       phase.state === "error" ? "error" : "active";
    const subClass = isChild || phase.isSub ? " sub-agent" : "";
    const stream = phase.stream || "meta";

    // Aggregate token counts and cost from llm_response events in this phase.
    let tokensIn = 0, tokensOut = 0, llmCalls = 0, sqlCalls = 0, cost = 0;
    for (const e of phase.events) {
      if (e.type === "llm_response") {
        llmCalls += 1;
        tokensIn += e.input_tokens || 0;
        tokensOut += e.output_tokens || 0;
        cost += eventCost(e);
      }
      if (e.type === "sql_query") sqlCalls += 1;
    }

    const stats = [];
    if (phase.durationMs) stats.push(`<span>${(phase.durationMs / 1000).toFixed(1)}s</span>`);
    if (llmCalls) stats.push(`<span>${llmCalls} LLM</span>`);
    if (sqlCalls) stats.push(`<span>${sqlCalls} SQL</span>`);
    if (tokensIn || tokensOut) stats.push(`<span>${fmtTokens(tokensIn)}/${fmtTokens(tokensOut)} tok</span>`);
    if (cost > 0) stats.push(`<span>${fmtCost(cost)}</span>`);

    return `<div class="phase${subClass}" data-stream="${stream}">
      <div class="phase-header">
        <div class="phase-name">${escapeHtml(phase.label)}${phase.isSub ? ` <span style="font-size:10px;color:var(--ink-faint);">(sub-agent)</span>` : ""}</div>
        <div class="phase-stats">${stats.join("")}</div>
      </div>
      <div class="phase-body">
        ${phase.inputSummary || phase.outputSummary ? `
        <div class="phase-io">
          ${phase.inputSummary ? `<div><span class="io-label">Input</span><span class="io-value">${escapeHtml(phase.inputSummary)}</span></div>` : ""}
          ${phase.outputSummary ? `<div><span class="io-label">Output</span><span class="io-value">${escapeHtml(phase.outputSummary)}</span></div>` : ""}
        </div>` : ""}
        <div class="phase-events">${eventsHtml}${childrenHtml}</div>
      </div>
    </div>`;
  }

  function renderGroupedView() {
    const log = $id("log");
    const phases = buildGroups();
    if (phases.length === 0) {
      log.innerHTML = '<div class="log-empty">Click "Run pipeline" to start. Events stream in real time.</div>';
      return;
    }
    log.innerHTML = phases.map((p) => phaseHtml(p)).join("");
    // Wire collapse toggles
    log.querySelectorAll(".phase-header").forEach((h) => {
      h.addEventListener("click", () => h.parentElement.classList.toggle("collapsed"));
    });
  }

  // ============================================================
  // Master rerender (called when view changes or events arrive)
  // ============================================================

  function rerender() {
    if (state.view === "grouped") {
      renderGroupedView();
    } else {
      renderTimelineView();
    }
  }

  function setView(view) {
    if (view !== "timeline" && view !== "grouped") return;
    state.view = view;
    removeThinkingIndicator(); // reset transient indicator on view switch
    document.querySelectorAll(".view-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === view);
    });
    rerender();
  }

  // ============================================================
  // Artifact cards — the structured outputs flowing between agents
  // ============================================================

  function fmtMoney(n) {
    if (n == null || isNaN(n)) return "—";
    if (Math.abs(n) >= 1_000_000) return "$" + (n / 1_000_000).toFixed(2) + "M";
    if (Math.abs(n) >= 1_000)     return "$" + (n / 1000).toFixed(0) + "K";
    return "$" + Math.round(n).toLocaleString();
  }

  function fmtNum(n) {
    if (n == null) return "—";
    return n.toLocaleString();
  }

  // --- RootCauseCluster artifact ---
  function showCluster(event) {
    $id("artifact-cluster").classList.remove("hidden");
    $id("cluster-id").textContent = event.cluster_id;
    $id("cluster-root_cause").textContent = event.root_cause;
    $id("cluster-severity").textContent = event.severity;
    $id("cluster-desc").textContent = event.description || "";
    $id("cluster-n_escalations").textContent = fmtNum(event.n_escalations || 0);
    $id("cluster-n_merchants").textContent = fmtNum(event.n_merchants || 0);
    $id("cluster-n_deals").textContent = fmtNum(event.n_deals || 0);
  }

  // --- Impact artifact ---
  function showImpactArtifact(event) {
    $id("artifact-impact").classList.remove("hidden");
    $id("impact-confidence").textContent = "confidence " + (event.confidence || "—");
    $id("impact-direct").textContent = fmtMoney(event.direct_cost_usd);
    $id("impact-blast").textContent = fmtNum(event.blast_radius_orders || 0) + " orders";
    $id("impact-projected").textContent = fmtMoney(event.projected_30d_cost_usd);

    const assumptions = event.assumptions || [];
    const ul = $id("impact-assumptions");
    ul.innerHTML = "";
    for (const a of assumptions) {
      const li = document.createElement("li");
      li.textContent = a;
      ul.appendChild(li);
    }
    $id("impact-assumptions-count").textContent = `(${assumptions.length})`;
  }

  // --- ActionPlan artifact (with priority scoring) ---
  const RISK_W   = { critical: 4.0, high: 3.0, medium: 2.0, low: 1.0 };
  const CONF_W   = { very_high: 2.0, high: 1.5, medium: 1.0, low: 0.5 };

  function priorityScore(action) {
    const r = RISK_W[action.risk_level] || 1.0;
    const c = CONF_W[action.confidence] || 1.0;
    let bump = 0;
    if (action.estimated_impact_usd && action.estimated_impact_usd > 0) {
      bump = Math.log10(action.estimated_impact_usd + 10) / 5.0;
    }
    return (r * c) + bump;
  }

  function priorityLabel(action) {
    const s = priorityScore(action);
    if (s >= 6.0) return "P0";
    if (s >= 4.0) return "P1";
    if (s >= 2.0) return "P2";
    return "P3";
  }

  function showPlanArtifact(event) {
    $id("artifact-plan").classList.remove("hidden");
    $id("plan-id").textContent = event.plan_id;
    $id("plan-rationale").textContent = event.rationale || "—";

    const actions = event.actions || [];
    const auto = actions.filter(a => !a.requires_human_approval);
    const pending = actions.filter(a => a.requires_human_approval);

    const buckets = $id("plan-buckets");
    buckets.innerHTML = `
      <div class="action-bucket auto">
        <span class="num">${auto.length}</span>
        <span class="lbl">autonomous</span>
      </div>
      <div class="action-bucket pending">
        <span class="num">${pending.length}</span>
        <span class="lbl">awaiting approval</span>
      </div>
      <div class="action-bucket">
        <span class="num">${actions.length}</span>
        <span class="lbl">total</span>
      </div>`;

    // Render each action with priority label, sorted by score desc
    const sorted = [...actions].sort((a, b) => priorityScore(b) - priorityScore(a));
    const list = $id("plan-actions");
    list.innerHTML = "";
    for (const a of sorted) {
      const wrap = document.createElement("div");
      wrap.className = "action-wrap";

      const item = document.createElement("div");
      item.className = "action-item clickable";
      const pri = priorityLabel(a);
      const approvalCls = a.requires_human_approval ? "pending" : "auto";
      const approvalLabel = a.requires_human_approval ? "approval" : "auto";
      const hasDraft = !!a.drafted_content;
      item.innerHTML = `
        <span class="priority ${pri}">${pri}</span>
        <span class="action-type">${escapeHtml(a.action_type)}</span>
        <span class="action-target">${escapeHtml(a.target_id)}</span>
        <span class="action-approval ${approvalCls}">${approvalLabel}</span>
        <span class="action-draft-icon" title="${hasDraft ? 'view drafted content' : 'no draft available'}">${hasDraft ? "view ›" : "—"}</span>`;
      item.title = a.rationale || "";

      const draftPanel = document.createElement("div");
      draftPanel.className = "action-draft-panel hidden";
      if (hasDraft) {
        draftPanel.innerHTML = renderDraftPanel(a);
      } else {
        draftPanel.innerHTML = `<div class="draft-empty">No drafted content available for this action.</div>`;
      }

      item.addEventListener("click", () => {
        draftPanel.classList.toggle("hidden");
        item.classList.toggle("expanded");
      });

      wrap.appendChild(item);
      wrap.appendChild(draftPanel);
      list.appendChild(wrap);
    }
  }

  // Render the draft preview for one action (email / ticket / slack /...)
  function renderDraftPanel(action) {
    const d = action.drafted_content;
    const channelLabel = {
      email: "EMAIL",
      slack: "SLACK",
      jira_ticket: "JIRA TICKET",
      internal_note: "INTERNAL NOTE",
      system_command: "SYSTEM COMMAND",
    }[d.channel] || d.channel.toUpperCase();

    // Provenance — which agent produced this action
    const producer = action.produced_by_agent
      ? AGENT_META[action.produced_by_agent]?.label || action.produced_by_agent
      : null;
    const provenance = producer ? `
      <div class="draft-provenance">
        <span class="draft-meta-label">produced by:</span>
        <span class="draft-meta-value">${escapeHtml(producer)}</span>
        <span class="muted">→ drafted by ActionDrafter → finalized by ExecutiveReporter</span>
      </div>` : "";

    // Rationale (the "why") goes inside the draft panel for context
    const rationale = action.rationale ? `
      <div class="draft-rationale">
        <span class="draft-meta-label">why:</span> ${escapeHtml(action.rationale)}
      </div>` : "";

    return `
      <div class="draft-toolbar">
        <span class="draft-channel">${channelLabel}</span>
        <span class="draft-mocked">MOCKED · NOT SENT</span>
      </div>
      ${provenance}
      ${rationale}
      <div class="draft-row"><span class="draft-meta-label">to:</span> <span class="draft-meta-value">${escapeHtml(d.recipient)}</span></div>
      <div class="draft-row"><span class="draft-meta-label">subject:</span> <span class="draft-meta-value strong">${escapeHtml(d.subject)}</span></div>
      <div class="draft-body">${escapeHtml(d.body).replace(/\n/g, "<br>")}</div>`;
  }

  // --- ExecutiveMemo artifact (mini on left + full on right) ---
  function showMemo(event) {
    // Mini card in the data-flow pane
    $id("artifact-memo").classList.remove("hidden");
    $id("memo-id-mini").textContent = event.memo_id || "";
    $id("memo-title-mini").textContent = event.title || "";
    $id("memo-n-auto").textContent = event.n_triggered || 0;
    $id("memo-n-pending").textContent = event.n_pending || 0;

    // Full memo on the right
    $id("memo-card").classList.remove("hidden");
    $id("memo-title").textContent = event.title || "";
    $id("memo-id").textContent = event.memo_id || "";
    $id("memo-body").innerHTML = renderMarkdown(event.summary_markdown || "");
  }

  function resetArtifactCards() {
    [
      "artifact-cluster",
      "artifact-impact",
      "artifact-plan",
      "artifact-memo",
    ].forEach((id) => {
      const el = $id(id);
      if (el) el.classList.add("hidden");
    });
  }

  // ============================================================
  // Footer totals (running tally)
  // ============================================================

  function updateTotals(event) {
    if (event.type === "llm_response") {
      state.totals.calls += 1;
      state.totals.tokensIn += event.input_tokens || 0;
      state.totals.tokensOut += event.output_tokens || 0;
      // Cost is per-call, mixed-model: each event prices itself.
      state.totals.costUsd += eventCost(event);
      $id("footer-calls").textContent = state.totals.calls;
      $id("footer-tokens-in").textContent = fmtTokens(state.totals.tokensIn);
      $id("footer-tokens-out").textContent = fmtTokens(state.totals.tokensOut);
      $id("footer-cost").textContent = fmtCost(state.totals.costUsd);
    }
  }

  function startElapsedTimer() {
    state.runStartedAt = Date.now();
    if (state._tick) clearInterval(state._tick);
    state._tick = setInterval(() => {
      const elapsed = Math.floor((Date.now() - state.runStartedAt) / 1000);
      $id("footer-elapsed").textContent = elapsed + "s";
    }, 1000);
  }

  function stopElapsedTimer() {
    if (state._tick) clearInterval(state._tick);
    state._tick = null;
  }

  // ============================================================
  // Event dispatcher
  // ============================================================

  function closeStream() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
  }

  function handleEvent(event) {
    // Always store event (so view switching works) — except heartbeats.
    if (event.type !== "heartbeat") {
      state.events.push(event);
      state.eventCount += 1;
      $id("event-counter").textContent =
        state.eventCount + " event" + (state.eventCount === 1 ? "" : "s");
    }

    updateTotals(event);

    // In timeline mode, append the new event card. In grouped mode, rerender.
    if (state.view === "timeline") {
      appendTimelineEvent(event);
    } else if (event.type !== "heartbeat") {
      renderGroupedView();
    }

    switch (event.type) {
      case "pipeline_start":
        setStatusPill("running", "running");
        if (event.escalations_from || event.escalations_until) {
          const from = event.escalations_from ? new Date(event.escalations_from).toISOString().slice(0, 10) : "open";
          const until = event.escalations_until ? new Date(event.escalations_until).toISOString().slice(0, 10) : "open";
          console.log(`Pipeline window: ${from} → ${until}`);
        }
        break;

      case "agent_start":
        if (event.agent) setAgentState(event.agent, "active");
        break;

      case "agent_complete":
        if (event.agent) setAgentState(event.agent, "complete");
        break;

      case "agent_error":
        if (event.agent) setAgentState(event.agent, "error");
        break;


      case "cluster_selected":
        showCluster(event);
        break;

      case "impact_computed":
        showImpactArtifact(event);
        break;

      case "plan_finalized":
        showPlanArtifact(event);
        break;

      case "memo_written":
        showMemo(event);
        break;

      case "pipeline_complete":
        // CRITICAL: close the EventSource explicitly so the browser doesn't
        // auto-reconnect (which would trigger a new pipeline run).
        closeStream();
        removeThinkingIndicator();
        setStatusPill(event.failed ? "error" : "done", event.failed ? "error" : "done");
        stopElapsedTimer();
        $id("run-btn").disabled = false;
        $id("run-btn").textContent = "▶ Run again";
        if (event.total_calls != null) state.totals.calls = event.total_calls;
        if (event.total_input_tokens != null) state.totals.tokensIn = event.total_input_tokens;
        if (event.total_output_tokens != null) state.totals.tokensOut = event.total_output_tokens;
        if (event.total_cost_usd != null) state.totals.costUsd = event.total_cost_usd;
        $id("footer-calls").textContent = state.totals.calls;
        $id("footer-tokens-in").textContent = fmtTokens(state.totals.tokensIn);
        $id("footer-tokens-out").textContent = fmtTokens(state.totals.tokensOut);
        $id("footer-cost").textContent = fmtCost(state.totals.costUsd);
        // Update breakdown and timeline now that the run is done.
        refreshAgentBreakdown();
        refreshLatencyTimeline();
        break;

      case "error":
        setStatusPill("error", "error");
        break;
    }
  }

  // ============================================================
  // Run lifecycle
  // ============================================================

  function startRun() {
    // Reset UI — including any past-run viewing state so we never
    // stream live events on top of a "VIEWING PAST RUN" banner.
    $id("past-run-banner").classList.add("hidden");
    $id("log").innerHTML = "";
    state.eventCount = 0;
    state.events = [];
    $id("event-counter").textContent = "0 events";
    state.totals = { calls: 0, tokensIn: 0, tokensOut: 0, costUsd: 0 };
    $id("footer-calls").textContent = "0";
    $id("footer-tokens-in").textContent = "0";
    $id("footer-tokens-out").textContent = "0";
    $id("footer-cost").textContent = "$0.00";
    $id("footer-elapsed").textContent = "0s";
    resetArtifactCards();
    $id("memo-card").classList.add("hidden");
    resetAgentStates();
    $id("run-btn").disabled = true;
    $id("run-btn").textContent = "Running...";

    setStatusPill("running", "running");
    startElapsedTimer();

    closeStream();

    const evt = new EventSource("/api/run?max_clusters=1");
    state.eventSource = evt;

    evt.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data);
        handleEvent(data);
      } catch (err) {
        console.error("Bad event", e.data, err);
      }
    };

    evt.onerror = (e) => {
      // Note: we close explicitly on pipeline_complete. If we get an error
      // BEFORE pipeline_complete, the browser tried to reconnect and failed.
      // Don't auto-restart — let the user click Run again.
      console.warn("SSE error event", e);
    };
  }

  // ============================================================
  // Init
  // ============================================================

  // ============================================================
  // Per-agent cost + latency breakdown (computed from accumulated events)
  // ============================================================

  function aggregateByAgent() {
    const agg = {};
    for (const e of state.events) {
      if (e.type === "heartbeat") continue;
      const a = e.agent;
      if (!a) continue;
      const slot = agg[a] || (agg[a] = {
        agent: a,
        label: AGENT_META[a]?.label || a,
        stream: AGENT_META[a]?.stream || "meta",
        calls: 0,
        in_tokens: 0,
        out_tokens: 0,
        sql: 0,
        duration_ms: 0,
        cost: 0,
      });
      if (e.type === "llm_response") {
        slot.calls += 1;
        slot.in_tokens += e.input_tokens || 0;
        slot.out_tokens += e.output_tokens || 0;
        slot.cost += eventCost(e);
      }
      if (e.type === "sql_query") slot.sql += 1;
      if (e.type === "agent_complete") slot.duration_ms += e.duration_ms || 0;
    }
    return Object.values(agg);
  }

  function refreshAgentBreakdown() {
    const body = $id("agent-breakdown-body");
    const data = aggregateByAgent().filter(r => r.calls > 0 || r.sql > 0 || r.duration_ms > 0);
    if (data.length === 0) {
      body.innerHTML = `<div class="agent-breakdown-empty">No data yet — run the pipeline to populate.</div>`;
      return;
    }
    // Sort by cost desc, then by calls
    data.sort((a, b) => (b.cost - a.cost) || (b.calls - a.calls));
    const total = data.reduce((acc, r) => ({
      calls: acc.calls + r.calls,
      sql: acc.sql + r.sql,
      in_tokens: acc.in_tokens + r.in_tokens,
      out_tokens: acc.out_tokens + r.out_tokens,
      cost: acc.cost + r.cost,
    }), { calls: 0, sql: 0, in_tokens: 0, out_tokens: 0, cost: 0 });

    let html = `<div class="agent-row-header"><span>Agent</span><span>LLM</span><span>SQL</span><span>Tokens</span><span>Cost</span></div>`;
    for (const r of data) {
      html += `<div class="agent-row">
        <span class="agent-row-name">${escapeHtml(r.label)}</span>
        <span class="agent-row-num">${r.calls}</span>
        <span class="agent-row-num">${r.sql}</span>
        <span class="agent-row-num">${fmtTokens(r.in_tokens)} / ${fmtTokens(r.out_tokens)}</span>
        <span class="agent-row-cost">${fmtCost(r.cost)}</span>
      </div>`;
    }
    html += `<div class="agent-row totals">
      <span class="agent-row-name">Total</span>
      <span class="agent-row-num">${total.calls}</span>
      <span class="agent-row-num">${total.sql}</span>
      <span class="agent-row-num">${fmtTokens(total.in_tokens)} / ${fmtTokens(total.out_tokens)}</span>
      <span class="agent-row-cost">${fmtCost(total.cost)}</span>
    </div>`;
    body.innerHTML = html;
  }

  function refreshLatencyTimeline() {
    const body = $id("latency-timeline-body");
    const data = aggregateByAgent().filter(r => r.duration_ms > 0);
    if (data.length === 0) {
      body.innerHTML = `<div class="agent-breakdown-empty">No data yet — run the pipeline to populate.</div>`;
      return;
    }
    data.sort((a, b) => b.duration_ms - a.duration_ms);
    const max = data[0].duration_ms;
    const total = data.reduce((s, r) => s + r.duration_ms, 0);
    let html = "";
    for (const r of data) {
      const pct = (r.duration_ms / max) * 100;
      const sharePct = (r.duration_ms / total) * 100;
      html += `<div class="timeline-row">
        <span class="timeline-name">${escapeHtml(r.label)}</span>
        <div class="timeline-bar-track">
          <div class="timeline-bar-fill stream-${r.stream}" style="width: ${pct.toFixed(1)}%"></div>
        </div>
        <span class="timeline-time">${(r.duration_ms / 1000).toFixed(1)}s · ${sharePct.toFixed(0)}%</span>
      </div>`;
    }
    html += `<div class="timeline-summary">Total wall-clock for agent execution: ${(total / 1000).toFixed(1)}s</div>`;
    body.innerHTML = html;
  }

  // ============================================================
  // Past runs drawer — list memos persisted under runs/<run_id>/
  // ============================================================

  function fmtRunId(runId) {
    // 20260505-150359-2026-03 → "May 5 15:03:59 · window 2026-03"
    const m = runId.match(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})(?:-(.+))?$/);
    if (!m) return runId;
    const [, , mo, d, h, mi, s, label] = m;
    const months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
    const monthName = months[parseInt(mo, 10) - 1] || mo;
    const head = `${monthName} ${parseInt(d, 10)} ${h}:${mi}:${s}`;
    return label ? `${head} · window ${label}` : head;
  }

  async function openPastRuns() {
    const panel = $id("past-runs-panel");
    const list = $id("past-runs-list");
    panel.classList.remove("hidden");
    list.innerHTML = `<div class="past-runs-empty">Loading…</div>`;
    try {
      const r = await fetch("/api/runs");
      if (!r.ok) {
        list.innerHTML = `<div class="past-runs-empty">Could not load past runs.</div>`;
        return;
      }
      const data = await r.json();
      const runs = data.runs || [];
      if (runs.length === 0) {
        list.innerHTML = `<div class="past-runs-empty">No past runs yet. The first run will land at <code>runs/&lt;timestamp&gt;/</code>.</div>`;
        return;
      }
      list.innerHTML = "";
      for (const r of runs) {
        const item = document.createElement("div");
        item.className = "past-run-item";
        const cost = r.direct_cost_usd ? "$" + Math.round(r.direct_cost_usd).toLocaleString() : "—";
        const proj = r.projected_30d_cost_usd ? "$" + Math.round(r.projected_30d_cost_usd).toLocaleString() : "—";
        item.innerHTML = `
          <div class="past-run-line1">
            <span class="past-run-id">${escapeHtml(fmtRunId(r.run_id))}</span>
            ${r.root_cause ? `<span class="past-run-rc">${escapeHtml(r.root_cause)}</span>` : ""}
          </div>
          <div class="past-run-title">${escapeHtml(r.title || "(no title)")}</div>
          <div class="past-run-stats">
            <span>auto <strong>${r.n_triggered || 0}</strong></span>
            <span>approval <strong>${r.n_pending || 0}</strong></span>
            <span>direct <strong>${cost}</strong></span>
            <span>30d <strong>${proj}</strong></span>
            <span>decisions <strong>${r.n_decisions || 0}</strong></span>
          </div>`;
        item.addEventListener("click", () => loadPastRunMemo(r.run_id));
        list.appendChild(item);
      }
    } catch (err) {
      list.innerHTML = `<div class="past-runs-empty">Error: ${escapeHtml(err.message)}</div>`;
    }
  }

  function closePastRuns() {
    $id("past-runs-panel").classList.add("hidden");
  }

  // ============================================================
  // Past run "viewing mode" — reconstruct full UI state from a memo on disk
  //
  // We DON'T poison state.events with synthetic data (replay mode does
  // that, and we want past-runs viewing to be cheap and reversible). We
  // populate the UI directly from the memo payload, render the artifact
  // cards, mark agents as complete, and show a sticky banner so the
  // viewer always knows they're not looking at a live run.
  // ============================================================

  // Remember the agents that show up in a memo so we know which boxes to
  // mark complete (and which to reset on clear).
  const PAST_RUN_AGENTS = [
    "cluster_detector", "impact_assessor", "cross_stream_router",
    "deal_auditor", "merchant_health_monitor", "chatbot_intelligence",
    "action_drafter", "executive_reporter",
  ];

  function _enumValue(v) {
    // Pydantic enums sometimes serialize as strings, sometimes as {value: "x"}.
    if (v == null) return "";
    if (typeof v === "string") return v;
    if (typeof v === "object" && "value" in v) return v.value;
    return String(v);
  }

  async function loadPastRunMemo(runId) {
    if (state.eventSource) {
      alert("A live run is in progress. Wait for it to finish before loading a past memo.");
      return;
    }
    try {
      const r = await fetch("/api/runs/" + encodeURIComponent(runId) + "/memo");
      if (!r.ok) {
        alert("Could not load memo for " + runId);
        return;
      }
      const data = await r.json();
      const payload = data.payload || {};
      const cluster = payload.cluster || {};
      const impact = payload.impact || {};
      const triggered = payload.triggered_actions || [];
      const pending = payload.pending_human_approval || [];
      const allActions = [...triggered, ...pending];
      const decisions = payload.decision_trail || [];

      // Reset transient state without touching live-run guards.
      removeThinkingIndicator();
      closePastRuns();

      // 1. Banner — single source of truth that says "you're viewing the past".
      $id("past-run-banner").classList.remove("hidden");
      $id("past-run-banner-id").textContent = runId;
      $id("past-run-banner-title").textContent = payload.title || data.memo_id || "";

      // 2. Agent flow — mark every box complete (this run actually finished).
      resetAgentStates();
      for (const a of PAST_RUN_AGENTS) setAgentState(a, "complete");

      // 3. Artifact cards — populate from the persisted payload.
      showCluster({
        cluster_id: cluster.cluster_id || "",
        root_cause: _enumValue(cluster.root_cause),
        severity: _enumValue(cluster.severity),
        description: cluster.description || "",
        n_escalations: (cluster.escalation_ids || []).length,
        n_merchants: (cluster.affected_merchant_ids || []).length,
        n_deals: (cluster.affected_deal_ids || []).length,
      });
      showImpactArtifact({
        direct_cost_usd: impact.direct_cost_usd,
        blast_radius_orders: impact.blast_radius_orders,
        projected_30d_cost_usd: impact.projected_30d_cost_usd,
        confidence: _enumValue(impact.confidence),
        assumptions: impact.assumptions || [],
      });
      showPlanArtifact({
        plan_id: "(loaded from " + data.memo_id + ")",
        rationale: "ActionPlan reconstructed from persisted memo. "
                 + "All actions retain their drafted content — click any one to inspect.",
        n_actions: allActions.length,
        actions: allActions.map(a => ({
          action_id: a.action_id,
          action_type: _enumValue(a.action_type),
          target_id: a.target_id,
          target_type: a.target_type,
          rationale: a.rationale,
          confidence: _enumValue(a.confidence),
          risk_level: _enumValue(a.risk_level),
          requires_human_approval: a.requires_human_approval,
          estimated_impact_usd: a.estimated_impact_usd || 0,
          produced_by_agent: a.produced_by_agent,
          drafted_content: a.drafted_content,
        })),
      });

      // 4. Memo cards — both the mini one in the data flow and the full
      //    markdown on the right.
      showMemo({
        memo_id: data.memo_id,
        title: payload.title || "",
        summary_markdown: payload.summary_markdown || "",
        n_triggered: triggered.length,
        n_pending: pending.length,
      });

      // 5. Footer totals + per-agent breakdown + latency timeline.
      //    We synthesise minimal state.events from the decision_trail so
      //    aggregateByAgent() works without special casing.
      state.events = [];
      state.totals = { calls: 0, tokensIn: 0, tokensOut: 0, costUsd: 0 };
      for (const d of decisions) {
        const evt = {
          type: "llm_response",
          ts: Date.parse(d.timestamp) || Date.now(),
          agent: d.agent_name,
          model: d.model || "",
          input_tokens: d.input_tokens || 0,
          output_tokens: d.output_tokens || 0,
          duration_ms: d.duration_ms || 0,
          stop_reason: "end_turn",
        };
        state.events.push(evt);
        // Synthesize a matching agent_complete so the latency timeline picks it up
        state.events.push({
          type: "agent_complete",
          ts: evt.ts,
          agent: d.agent_name,
          duration_ms: d.duration_ms || 0,
        });
        state.totals.calls += 1;
        state.totals.tokensIn += evt.input_tokens;
        state.totals.tokensOut += evt.output_tokens;
        state.totals.costUsd += eventCost(evt);
      }
      $id("footer-calls").textContent = state.totals.calls;
      $id("footer-tokens-in").textContent = fmtTokens(state.totals.tokensIn);
      $id("footer-tokens-out").textContent = fmtTokens(state.totals.tokensOut);
      $id("footer-cost").textContent = fmtCost(state.totals.costUsd);
      // Use the longest agent duration as a proxy for elapsed (we don't have
      // the wall-clock; this is what the breakdown uses too).
      const totalMs = decisions.reduce((s, d) => s + (d.duration_ms || 0), 0);
      $id("footer-elapsed").textContent = Math.round(totalMs / 1000) + "s (sum)";

      refreshAgentBreakdown();
      refreshLatencyTimeline();

      // 6. Status pill + log placeholder.
      setStatusPill("done", "done");
      $id("event-counter").textContent = state.totals.calls + " decision" + (state.totals.calls === 1 ? "" : "s");
      $id("log").innerHTML =
        '<div class="log-empty">Past run loaded from disk. ' +
        'Click ✕ in the top banner to clear, or open Past runs again to switch.</div>';

      // Bring the right pane into view so the memo is visible.
      $id("memo-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      alert("Error: " + err.message);
    }
  }

  function clearPastRun() {
    // Wipe the past-run viewing state and reset the UI to a fresh "idle" pose.
    $id("past-run-banner").classList.add("hidden");
    resetArtifactCards();
    $id("memo-card").classList.add("hidden");
    resetAgentStates();
    state.events = [];
    state.eventCount = 0;
    state.totals = { calls: 0, tokensIn: 0, tokensOut: 0, costUsd: 0 };
    $id("event-counter").textContent = "0 events";
    $id("footer-calls").textContent = "0";
    $id("footer-tokens-in").textContent = "0";
    $id("footer-tokens-out").textContent = "0";
    $id("footer-cost").textContent = "$0.00";
    $id("footer-elapsed").textContent = "0s";
    refreshAgentBreakdown();
    refreshLatencyTimeline();
    setStatusPill("idle", "idle");
    $id("log").innerHTML =
      '<div class="log-empty">Click "Run pipeline" to start. Events stream in real time.</div>';
  }

  document.addEventListener("DOMContentLoaded", () => {
    $id("run-btn").addEventListener("click", () => {
      closeStream();
      startRun();
    });
    $id("past-runs-btn").addEventListener("click", openPastRuns);
    $id("past-runs-close").addEventListener("click", closePastRuns);
    $id("past-run-banner-clear").addEventListener("click", clearPastRun);
    document.querySelectorAll(".view-btn").forEach((b) => {
      b.addEventListener("click", () => setView(b.dataset.view));
    });
  });
})();
