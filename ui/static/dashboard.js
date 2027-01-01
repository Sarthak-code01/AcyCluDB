/* AcyCluDB v2 — Minimalist Modular Observatory Controller */
(() => {
  "use strict";

  const el = (id) => document.getElementById(id);

  const wsBadge = el("wsStatusBadge");
  const metaPid = el("metaPid");
  const metaStep = el("metaStep");
  const metaBucket = el("metaBucket");
  const metaPg = el("metaPg");
  const fallbackPill = el("fallbackPill");

  const selDataset = el("selDataset");
  const selBuffer = el("selBuffer");
  const selCompaction = el("selCompaction");

  const btnStart = el("btnStart");
  const btnPause = el("btnPause");
  const btnReset = el("btnReset");
  const btnBurst = el("btnBurst");
  const btnAdversarial = el("btnAdversarial");
  const btnSigkill = el("btnSigkill");

  const acidBanner = el("acidBanner");
  const acidBannerDot = el("acidBannerDot");
  const acidBannerText = el("acidBannerText");
  const acidBannerMeta = el("acidBannerMeta");

  const sliderStart = el("sliderStart");
  const sliderEnd = el("sliderEnd");
  const ttWindowLabel = el("ttWindowLabel");
  const ttExactSse = el("ttExactSse");
  const ttPyrSse = el("ttPyrSse");
  const ttGain = el("ttGain");

  const workspaceGrid = el("workspaceGrid");
  const btnLayoutGrid = el("btnLayoutGrid");
  const btnLayoutStack = el("btnLayoutStack");

  // -------------------------------------------------------------------------
  // ECharts Setup — Swiss Minimalist Styling (Zero Legend/Axis Overlap)
  // -------------------------------------------------------------------------
  const MONO = "JetBrains Mono, ui-monospace, monospace";
  const TOOLTIP = {
    backgroundColor: "#14161c",
    borderColor: "rgba(255,255,255,0.14)",
    borderWidth: 1,
    textStyle: { color: "#f4f4f5", fontSize: 11, fontFamily: MONO },
    padding: [6, 9],
  };
  const SPLIT_LINE = { lineStyle: { color: "rgba(255,255,255,0.05)" } };
  const AXIS_LINE = { lineStyle: { color: "rgba(255,255,255,0.10)" } };
  const TICK_STYLE = { color: "#71717a", fontSize: 9.5, fontFamily: MONO };

  const chartSeismo = echarts.init(el("chartSeismograph"));
  const chartRam = echarts.init(el("chartRamClusters"));
  const chartDisk = echarts.init(el("chartDiskClusters"));
  const chartMvcc = echarts.init(el("chartMvcc"));
  const chartEvo = echarts.init(el("chartEvoguard"));
  const allCharts = [chartSeismo, chartRam, chartDisk, chartMvcc, chartEvo];

  const resizeAll = () => requestAnimationFrame(() => allCharts.forEach((c) => c.resize()));
  window.addEventListener("resize", resizeAll);

  chartSeismo.setOption({
    backgroundColor: "transparent",
    animation: false,
    tooltip: { ...TOOLTIP, trigger: "axis" },
    legend: {
      top: 0,
      left: 0,
      textStyle: { color: "#a1a1aa", fontSize: 10, fontFamily: MONO },
      itemWidth: 12,
      itemHeight: 6,
      itemGap: 12,
    },
    grid: { left: 42, right: 44, top: 34, bottom: 22 },
    xAxis: { type: "category", data: [], axisLabel: TICK_STYLE, axisLine: AXIS_LINE, axisTick: { show: false } },
    yAxis: [
      { type: "value", name: "Thrash", nameGap: 8, nameTextStyle: { ...TICK_STYLE, color: "#a1a1aa" }, axisLabel: TICK_STYLE, splitLine: SPLIT_LINE },
      { type: "value", name: "CR", min: 1.0, nameGap: 8, nameTextStyle: { ...TICK_STYLE, color: "#38bdf8" }, axisLabel: { ...TICK_STYLE, color: "#38bdf8", formatter: "{value}×" }, splitLine: { show: false } },
    ],
    series: [
      { name: "LRU", type: "line", smooth: 0.25, showSymbol: false, lineStyle: { color: "#f43f5e", width: 1.8 }, areaStyle: { color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: "rgba(244,63,94,0.16)" }, { offset: 1, color: "rgba(244,63,94,0)" }]) }, itemStyle: { color: "#f43f5e" }, data: [] },
      { name: "HALF", type: "line", smooth: 0.25, showSymbol: false, lineStyle: { color: "#f59e0b", width: 1.4, type: "dashed" }, itemStyle: { color: "#f59e0b" }, data: [] },
      { name: "Selected", type: "line", smooth: 0.25, showSymbol: false, lineStyle: { color: "#10b981", width: 2.2 }, areaStyle: { color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: "rgba(16,185,129,0.14)" }, { offset: 1, color: "rgba(16,185,129,0)" }]) }, itemStyle: { color: "#10b981" }, data: [] },
      { name: "Sel CR", type: "line", yAxisIndex: 1, smooth: 0.25, showSymbol: false, lineStyle: { color: "#38bdf8", width: 1.6 }, itemStyle: { color: "#38bdf8" }, data: [] },
      { name: "LRU CR", type: "line", yAxisIndex: 1, smooth: 0.25, showSymbol: false, lineStyle: { color: "#fb7185", width: 1.1, type: "dotted" }, itemStyle: { color: "#fb7185" }, data: [] },
    ],
  });

  const scatterBase = () => ({
    backgroundColor: "transparent",
    animation: false,
    tooltip: {
      ...TOOLTIP,
      trigger: "item",
      formatter: (p) => {
        const d = p.data;
        if (!d) return "";
        if (d.kind === "macro") return `${p.seriesName}<br/>(${d.value[0]}, ${d.value[1]}) · N=${d.n} · r=${d.radius}`;
        return `MC #${d.id} [${d.tier || "DISK"}]<br/>(${d.value[0]}, ${d.value[1]}) · N=${d.n} · r=${d.radius}`;
      },
    },
    grid: { left: 30, right: 10, top: 10, bottom: 20 },
    xAxis: { type: "value", scale: true, axisLabel: TICK_STYLE, axisLine: AXIS_LINE, splitLine: SPLIT_LINE, axisTick: { show: false } },
    yAxis: { type: "value", scale: true, axisLabel: TICK_STYLE, axisLine: AXIS_LINE, splitLine: SPLIT_LINE, axisTick: { show: false } },
    series: [],
  });

  chartRam.setOption({
    ...scatterBase(),
    series: [
      { name: "HEAD", type: "scatter", symbol: "circle", itemStyle: { color: "rgba(16,185,129,0.45)", borderColor: "#10b981", borderWidth: 1.4 }, data: [] },
      { name: "TAIL", type: "scatter", symbol: "diamond", itemStyle: { color: "rgba(56,189,248,0.45)", borderColor: "#38bdf8", borderWidth: 1.2 }, data: [] },
    ],
  });

  chartDisk.setOption({
    ...scatterBase(),
    series: [
      { name: "PG17 Disk", type: "scatter", symbol: "circle", itemStyle: { color: "rgba(167,139,250,0.45)", borderColor: "#a78bfa", borderWidth: 1.2 }, data: [] },
      { name: "Exact SQL Macro", type: "scatter", symbol: "pin", itemStyle: { color: "#10b981", borderColor: "#09090b", borderWidth: 1 }, data: [] },
      { name: "Pyramidal Approx", type: "scatter", symbol: "triangle", itemStyle: { color: "#f59e0b", borderColor: "#09090b", borderWidth: 1 }, data: [] },
    ],
  });

  chartMvcc.setOption({
    backgroundColor: "transparent",
    animation: false,
    tooltip: { ...TOOLTIP, trigger: "axis", axisPointer: { type: "shadow" } },
    legend: {
      top: 0,
      left: 0,
      textStyle: { color: "#a1a1aa", fontSize: 9.5, fontFamily: MONO },
      itemWidth: 10,
      itemHeight: 6,
      itemGap: 10,
    },
    grid: { left: 34, right: 36, top: 38, bottom: 24 },
    xAxis: { type: "category", data: ["In-Pl", "HOT", "Swap", "Bandit"], axisLabel: { ...TICK_STYLE, color: "#a1a1aa" }, axisLine: AXIS_LINE, axisTick: { show: false } },
    yAxis: [
      { type: "value", name: "MB", nameGap: 8, nameTextStyle: { ...TICK_STYLE, color: "#38bdf8" }, axisLabel: TICK_STYLE, splitLine: SPLIT_LINE },
      { type: "value", name: "Dead", nameGap: 8, nameTextStyle: { ...TICK_STYLE, color: "#f43f5e" }, axisLabel: { ...TICK_STYLE, color: "#f43f5e" }, splitLine: { show: false } },
    ],
    series: [
      { name: "WAL MB", type: "bar", barMaxWidth: 13, itemStyle: { color: "#38bdf8", borderRadius: [3, 3, 0, 0] }, data: [0, 0, 0, 0] },
      { name: "Dead Tup", type: "bar", yAxisIndex: 1, barMaxWidth: 13, itemStyle: { color: "#f43f5e", borderRadius: [3, 3, 0, 0] }, data: [0, 0, 0, 0] },
    ],
  });

  chartEvo.setOption({
    backgroundColor: "transparent",
    animation: false,
    tooltip: { ...TOOLTIP, trigger: "axis" },
    legend: {
      top: 0,
      left: 0,
      textStyle: { color: "#a1a1aa", fontSize: 9.5, fontFamily: MONO },
      itemWidth: 10,
      itemHeight: 6,
      itemGap: 10,
    },
    grid: { left: 38, right: 36, top: 34, bottom: 20 },
    xAxis: { type: "category", data: [], axisLabel: TICK_STYLE, axisLine: AXIS_LINE, axisTick: { show: false } },
    yAxis: [
      { type: "value", name: "W₂", nameGap: 8, nameTextStyle: { ...TICK_STYLE, color: "#f43f5e" }, axisLabel: TICK_STYLE, splitLine: SPLIT_LINE },
      { type: "value", name: "Diff", nameGap: 8, nameTextStyle: TICK_STYLE, axisLabel: TICK_STYLE, splitLine: { show: false } },
    ],
    series: [
      { name: "M_ret", type: "bar", stack: "diff", yAxisIndex: 1, barMaxWidth: 12, itemStyle: { color: "rgba(56,189,248,0.42)" }, data: [] },
      { name: "M_del", type: "bar", stack: "diff", yAxisIndex: 1, barMaxWidth: 12, itemStyle: { color: "rgba(245,158,11,0.68)" }, data: [] },
      { name: "M_add", type: "bar", stack: "diff", yAxisIndex: 1, barMaxWidth: 12, itemStyle: { color: "rgba(244,63,94,0.85)" }, data: [] },
      { name: "W₂ Drift", type: "line", smooth: 0.25, showSymbol: false, lineStyle: { color: "#f43f5e", width: 2 }, itemStyle: { color: "#f43f5e" }, data: [] },
      { name: "Thresh", type: "line", smooth: false, showSymbol: false, lineStyle: { color: "#a1a1aa", width: 1.2, type: "dashed" }, itemStyle: { color: "#a1a1aa" }, data: [] },
    ],
  });

  // -------------------------------------------------------------------------
  // Modular Layout Controls (Expand / Focus / Toggle Visibility / Shortcuts)
  // -------------------------------------------------------------------------
  let focusedMod = null;
  const visibleMods = new Set(["p1", "p2", "p3", "p4"]);

  function applyLayout() {
    ["p1", "p2", "p3", "p4"].forEach((id) => {
      const card = el(`mod-${id}`);
      const focusBtn = card.querySelector(`[data-focus="${id}"]`);
      const toggleBtn = document.querySelector(`[data-toggle="${id}"]`);
      const show = focusedMod ? focusedMod === id : visibleMods.has(id);
      card.classList.toggle("is-hidden", !show);
      card.classList.toggle("is-focused", focusedMod === id);
      if (focusBtn) focusBtn.classList.toggle("active", focusedMod === id);
      if (toggleBtn) toggleBtn.classList.toggle("active", visibleMods.has(id));
    });
    resizeAll();
  }

  document.querySelectorAll("[data-focus]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-focus");
      focusedMod = focusedMod === id ? null : id;
      applyLayout();
    });
  });

  document.querySelectorAll("[data-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-toggle");
      focusedMod = null;
      if (visibleMods.has(id) && visibleMods.size > 1) visibleMods.delete(id);
      else visibleMods.add(id);
      applyLayout();
    });
  });

  btnLayoutGrid.addEventListener("click", () => {
    focusedMod = null;
    workspaceGrid.classList.remove("single-col");
    btnLayoutGrid.classList.add("active");
    btnLayoutStack.classList.remove("active");
    applyLayout();
  });

  btnLayoutStack.addEventListener("click", () => {
    focusedMod = null;
    workspaceGrid.classList.add("single-col");
    btnLayoutStack.classList.add("active");
    btnLayoutGrid.classList.remove("active");
    applyLayout();
  });

  // -------------------------------------------------------------------------
  // WebSocket Transport & Live Telemetry Rendering
  // -------------------------------------------------------------------------
  let ws = null;
  let reconnectTimer = null;
  let timeTravelOverlay = null;
  let lastSliderBucket = 0;
  let isPaused = false;

  function setWsBadge(connected) {
    if (connected) {
      wsBadge.innerHTML = '<span class="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse"></span><span class="text-emerald-400">LIVE</span>';
    } else {
      wsBadge.innerHTML = '<span class="h-1.5 w-1.5 rounded-full bg-rose-500"></span><span class="text-rose-400">OFFLINE</span>';
    }
  }

  function sendWs(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload));
  }

  function connectWs() {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${window.location.host}/ws`);
    ws.onopen = () => {
      setWsBadge(true);
      if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    };
    ws.onclose = () => {
      setWsBadge(false);
      reconnectTimer = setTimeout(connectWs, 1200);
    };
    ws.onmessage = (evt) => {
      try { handleMessage(JSON.parse(evt.data)); } catch (e) { console.error(e); }
    };
  }

  function showAcidBanner(mode, text, meta) {
    acidBanner.classList.remove("hidden", "acid-crashed", "acid-recovered");
    if (mode === "crashed") {
      acidBanner.classList.add("acid-crashed");
      acidBannerDot.className = "h-2 w-2 rounded-full bg-rose-500 animate-ping";
    } else {
      acidBanner.classList.add("acid-recovered");
      acidBannerDot.className = "h-2 w-2 rounded-full bg-emerald-400";
    }
    acidBannerText.textContent = text;
    acidBannerMeta.textContent = meta || "";
  }

  function inferKddSignature(alert, dataset) {
    const raw = (alert.signature || "concept_drift").toLowerCase();
    if (raw !== "concept_drift" && raw !== "normal") return raw.toUpperCase();
    if (dataset === "KDD-99 Cyber Stream") {
      const names = new Set((alert.top3 || []).map((f) => f.feature));
      if (names.has("serror_rate") || names.has("srv_serror_rate")) return "NEPTUNE";
      if (names.has("src_bytes") && (names.has("srv_count") || names.has("count"))) return "SMURF";
      if (names.has("duration") || names.has("same_srv_rate")) return "PORTSWEEP";
    }
    return "DRIFT";
  }

  function handleMessage(msg) {
    if (msg.type === "engine_crashed") {
      showAcidBanner("crashed", msg.message || "ENGINE CRASHED", `${msg.signal || "SIGKILL"} · recovering from stream_checkpoints`);
      return;
    }
    if (msg.type === "engine_recovered" && msg.badge) {
      const b = msg.badge;
      showAcidBanner(
        "recovered",
        b.message || "ACID RECOVERY VERIFIED: 0 TUPLES LOST | ΔN = 0, ΔLS = 0.000000",
        `PID ${b.pid} · Bucket ${b.recovered_bucket ?? "--"} · ${b.recovery_ms ?? "--"} ms`
      );
      return;
    }
    if (msg.type === "time_travel_result" && msg.data) {
      timeTravelOverlay = msg.data;
      ttWindowLabel.textContent = `[${msg.data.b_start} .. ${msg.data.b_end}]`;
      ttExactSse.textContent = msg.data.exact_sse;
      ttPyrSse.textContent = msg.data.pyramidal_sse;
      ttGain.textContent = `+${msg.data.sse_improvement_pct}%`;
      return;
    }
    if (msg.type === "telemetry") renderTelemetry(msg);
  }

  function renderTelemetry(frame) {
    isPaused = Boolean(frame.paused);
    btnStart.classList.toggle("active", !isPaused);
    btnPause.classList.toggle("active", isPaused);

    metaPid.textContent = frame.pid ?? "--";
    metaStep.textContent = (frame.stream?.step ?? 0).toLocaleString();
    metaBucket.textContent = frame.stream?.bucket ?? 0;
    metaPg.textContent = frame.pg_live ? "CONNECTED" : "WAL MIRROR";
    metaPg.className = frame.pg_live ? "text-emerald-400 font-medium" : "text-amber-400 font-medium";

    fallbackPill.classList.toggle("hidden", !frame.stream?.learned_fallback_active);
    btnBurst.classList.toggle("armed", Boolean(frame.stream?.burst_active));
    btnAdversarial.classList.toggle("armed", Boolean(frame.stream?.adversarial_active));

    // Module 01: Seismograph
    const p1 = frame.panel1_seismograph;
    if (p1) {
      const mem = p1.memory;
      const total = Math.max(1, mem.head + mem.tail + mem.spilled);
      el("memBarHead").style.width = `${(mem.head / total) * 100}%`;
      el("memBarTail").style.width = `${(mem.tail / total) * 100}%`;
      el("memBarSpilled").style.width = `${(mem.spilled / total) * 100}%`;
      el("memLegendCounts").textContent = `${mem.head} HEAD · ${mem.tail} TAIL · ${mem.spilled} DISK`;

      const crText = `${p1.metrics.selected_cr.toFixed(2)}×`;
      el("p1SelCr").textContent = crText;
      el("topCr").textContent = crText;
      el("p1LruThrash").textContent = p1.metrics.lru_thrash;
      el("p1SelThrash").textContent = p1.metrics.selected_thrash;
      el("topThrashDelta").textContent = `${p1.metrics.selected_thrash} vs ${p1.metrics.lru_thrash} LRU`;

      const s = p1.series || [];
      chartSeismo.setOption({
        xAxis: { data: s.map((pt) => pt.step) },
        series: [
          { data: s.map((pt) => pt.lru_thrash) },
          { data: s.map((pt) => pt.half_thrash) },
          { data: s.map((pt) => pt.selected_thrash) },
          { data: s.map((pt) => pt.selected_cr) },
          { data: s.map((pt) => pt.lru_cr) },
        ],
      });
    }

    // Module 02: Clusters & Time-Travel
    const p2 = frame.panel2_clusters;
    if (p2) {
      const ram = p2.ram_mcs || [];
      const disk = p2.disk_mcs || [];
      el("p2RamCount").textContent = `${ram.length}/32`;
      el("topRam").textContent = `${ram.length}/32`;
      const fusedStr = `${p2.raw_disk_rows} → ${p2.compacted_disk_rows}`;
      el("p2DiskRatio").textContent = fusedStr;
      el("topDiskFused").textContent = fusedStr;

      chartRam.setOption({
        series: [
          {
            data: ram.filter((m) => m.tier === "HEAD").map((m) => ({
              value: [m.x, m.y],
              symbolSize: Math.max(9, Math.min(36, m.radius * 24)),
              id: m.id, n: m.n, radius: m.radius, tier: "HEAD",
            })),
          },
          {
            data: ram.filter((m) => m.tier !== "HEAD").map((m) => ({
              value: [m.x, m.y],
              symbolSize: Math.max(8, Math.min(34, m.radius * 22)),
              id: m.id, n: m.n, radius: m.radius, tier: "TAIL",
            })),
          },
        ],
      });

      const exactData = (timeTravelOverlay?.exact_macros || []).map((m) => ({
        value: [m.x, m.y], symbolSize: 22, n: m.n, radius: m.radius, kind: "macro",
      }));
      const pyrData = (timeTravelOverlay?.pyramidal_macros || []).map((m) => ({
        value: [m.x, m.y], symbolSize: 15, n: m.n, radius: m.radius, kind: "macro",
      }));

      chartDisk.setOption({
        series: [
          {
            data: disk.map((m) => ({
              value: [m.x, m.y],
              symbolSize: Math.max(8, Math.min(32, 6 + Math.sqrt(m.n) * 2.5)),
              id: m.id, n: m.n, radius: m.radius, tier: `B${m.bucket}`,
            })),
          },
          { data: exactData },
          { data: pyrData },
        ],
      });

      const maxB = Math.max(2, p2.max_bucket || 2);
      if (maxB !== lastSliderBucket) {
        lastSliderBucket = maxB;
        sliderStart.max = String(maxB - 1);
        sliderEnd.max = String(maxB);
        if (Number(sliderEnd.value) >= maxB - 1) {
          sliderEnd.value = String(maxB);
          requestTimeTravel();
        }
      }
    }

    // Module 03: MVCC & Bandit
    const p3 = frame.panel3_mvcc_bandit;
    if (p3) {
      el("kpiWal").textContent = `${p3.wal_mb.toFixed(2)} MB`;
      el("kpiDead").textContent = p3.n_dead_tup.toLocaleString();
      el("kpiDead").className = p3.n_dead_tup === 0
        ? "font-mono-num text-base font-semibold text-emerald-400"
        : "font-mono-num text-base font-semibold text-rose-400";
      el("kpiRowRed").textContent = `${p3.row_reduction_pct.toFixed(1)}%`;
      el("kpiAri").textContent = p3.macro_ari.toFixed(3);
      el("kpiAriInline").textContent = `ARI ${p3.macro_ari.toFixed(3)}`;

      const cmp = p3.comparison || {};
      const keys = ["In-Place", "In-Place HOT", "Partition-Swap", "AutoCompact-Bandit"];
      chartMvcc.setOption({
        series: [
          { data: keys.map((k) => cmp[k]?.wal_mb ?? 0) },
          { data: keys.map((k) => cmp[k]?.dead_tup ?? 0) },
        ],
      });

      const logs = p3.bandit_log || [];
      if (logs.length > 0) {
        el("banditLogFeed").innerHTML = logs.map((item) => {
          const isSwap = item.strategy === "partition_swap";
          const borderCol = isSwap ? "border-l-emerald-500" : "border-l-sky-500";
          const tagCol = isSwap ? "text-emerald-400" : "text-sky-400";
          return `
            <div class="log-row ${borderCol}">
              <div class="flex items-center justify-between gap-2 font-mono-num text-[10.5px]">
                <div class="flex items-center gap-2 min-w-0">
                  <span class="text-zinc-500">B${item.bucket}</span>
                  <span class="font-semibold ${tagCol} truncate">${item.arm_label}</span>
                </div>
                <span class="text-zinc-500 shrink-0">UCB ${item.ucb_score} · R=${item.reward}</span>
              </div>
              <div class="mt-0.5 text-[10.5px] text-zinc-400 leading-snug">${item.rationale}</div>
            </div>
          `;
        }).join("");
      }
    }

    // Module 04: EvoGuard Radar
    const p4 = frame.panel4_evoguard;
    if (p4) {
      const tl = p4.timeline || [];
      if (tl.length > 0) {
        const last = tl[tl.length - 1];
        el("topW2").textContent = last.wasserstein.toFixed(2);
        el("topW2").className = last.alert
          ? "font-mono-num text-base font-semibold text-rose-400"
          : "font-mono-num text-base font-semibold text-zinc-100";
        el("topAlertStatus").textContent = last.alert ? "ANOMALY" : "NOMINAL";
        el("topAlertStatus").className = last.alert
          ? "font-mono-num text-[10px] text-rose-400 font-semibold"
          : "font-mono-num text-[10px] text-zinc-500";
      }

      chartEvo.setOption({
        xAxis: { data: tl.map((d) => `B${d.bucket}`) },
        series: [
          { data: tl.map((d) => d.m_retained) },
          { data: tl.map((d) => d.m_deleted) },
          { data: tl.map((d) => d.m_added) },
          { data: tl.map((d) => d.wasserstein) },
          { data: tl.map((d) => d.threshold) },
        ],
      });

      const alerts = p4.alerts || [];
      const activeDataset = frame.config?.dataset || selDataset.value;
      if (alerts.length > 0) {
        el("alertFeed").innerHTML = alerts.map((a) => {
          const sig = inferKddSignature(a, activeDataset);
          const feats = (a.top3 || []).map(
            (f) => `<span class="rounded bg-zinc-900 border border-zinc-800 px-1.5 py-0.5 font-mono-num text-[10px] text-zinc-300">${f.feature} <span class="text-rose-400">${f.z_contrib}σ</span></span>`
          ).join(" ");
          return `
            <div class="log-row border-l-rose-500">
              <div class="flex items-center justify-between gap-2 font-mono-num text-[10.5px]">
                <div class="flex items-center gap-2">
                  <span class="rounded bg-rose-500/20 border border-rose-500/40 px-1.5 py-0.2 text-[10px] font-semibold text-rose-300">${sig}</span>
                  <span class="text-zinc-400">B${a.bucket} · ${a.timestamp}</span>
                </div>
                <span class="text-rose-400">W₂=${a.wasserstein} (${a.z_score}σ) · +${a.m_added}</span>
              </div>
              <div class="mt-1 flex flex-wrap items-center gap-1">${feats}</div>
            </div>
          `;
        }).join("");
      }
    }
  }

  // -------------------------------------------------------------------------
  // Controls & Keyboard Shortcuts
  // -------------------------------------------------------------------------
  function sendConfigure() {
    sendWs({
      action: "configure",
      dataset: selDataset.value,
      buffer_policy: selBuffer.value,
      compaction_policy: selCompaction.value,
    });
  }

  function requestTimeTravel() {
    let b0 = Number(sliderStart.value);
    let b1 = Number(sliderEnd.value);
    if (b0 > b1) { b0 = b1; sliderStart.value = String(b0); }
    sendWs({ action: "time_travel", b_start: b0, b_end: b1 });
  }

  selDataset.addEventListener("change", sendConfigure);
  selBuffer.addEventListener("change", sendConfigure);
  selCompaction.addEventListener("change", sendConfigure);

  btnStart.addEventListener("click", () => sendWs({ action: "start" }));
  btnPause.addEventListener("click", () => sendWs({ action: "pause" }));
  btnReset.addEventListener("click", () => {
    acidBanner.classList.add("hidden");
    sendWs({ action: "reset" });
  });
  btnBurst.addEventListener("click", () => sendWs({ action: "inject_burst" }));
  btnAdversarial.addEventListener("click", () => sendWs({ action: "inject_adversarial" }));
  btnSigkill.addEventListener("click", () => sendWs({ action: "sigkill" }));

  sliderStart.addEventListener("input", requestTimeTravel);
  sliderEnd.addEventListener("input", requestTimeTravel);

  window.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (e.code === "Space") { e.preventDefault(); sendWs({ action: isPaused ? "start" : "pause" }); }
    else if (e.key === "Escape") { focusedMod = null; applyLayout(); }
    else if (["1", "2", "3", "4"].includes(e.key)) {
      const id = `p${e.key}`;
      focusedMod = focusedMod === id ? null : id;
      applyLayout();
    } else if (e.key.toLowerCase() === "b") sendWs({ action: "inject_burst" });
    else if (e.key.toLowerCase() === "a") sendWs({ action: "inject_adversarial" });
    else if (e.key.toLowerCase() === "k") sendWs({ action: "sigkill" });
  });

  connectWs();
})();
