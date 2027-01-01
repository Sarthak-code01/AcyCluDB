# AcyCluDB — ACM SIGMOD 2027 Demonstration Video Script & OBS Shot List

**Target Runtime:** 4 minutes 30 seconds (0:00 – 4:30)  
**Target Format:** 1920×1080 (1080p), 30 fps, MP4 (H.264 + AAC 192 kbps), uploaded as **Unlisted** on YouTube (link embedded in `paper/main.tex` Abstract).  
**Pre-Recording Checklist:**
- Start PostgreSQL 16 (`docker compose up -d`) and verify `make confirm` passes cleanly.
- Launch Mission-Control Cockpit (`make demo` or `.\scripts\run_all.ps1 -Task demo`) and open `http://localhost:8080` in Chrome/Edge at **100% zoom** (hide bookmarks bar and OS notifications).
- Pre-position a terminal window on a second monitor (or split bottom-right) ready to show `pg_stat_user_tables` / worker PID if desired, though all four live cockpit panels are self-contained.
- In OBS Studio: add **Window Capture** (browser) + **Audio Input Capture** (noise suppression filter + limiter at -3 dB). Keep mouse movements slow, deliberate, and paused 1 second before clicking Chaos Buttons.

---

## Second-by-Second Narrated Script & Shot List

### Segment 0: Hook & Architecture Overview (0:00 – 0:35)
| Time | Screen / OBS Action | Narration Script (Read at ~145 WPM) |
| :--- | :--- | :--- |
| **0:00–0:12** | **Title Card (Slide 1)** showing `AcyCluDB` logo, SIGMOD 2027 Demo title, IIT Ropar team, and the architecture diagram (`fig_arch`). | "Modern streaming analytics pipelines often push evolving micro-clusters directly into transactional databases like PostgreSQL. But when bursty streams meet a real MVCC storage engine, two classic failures collide: recency-based ingestion buffers thrash violently, and in-place SQL compaction buries PostgreSQL under write amplification and dead tuples." |
| **0:12–0:35** | **Crossfade to Live Cockpit** (`http://localhost:8080`). Slowly hover cursor across the 4 live panels: (1) Buffer Pool Race, (2) MVCC Forensics & Bandit, (3) EvoGuard Radar, (4) ACID Checkpoint Monitor. | "Welcome to **AcyCluDB**—our learning-augmented acyclic stream buffering and MVCC-aware in-database clustering system. In the next four minutes, we'll walk through four live scenarios in our Mission-Control Cockpit running on PostgreSQL 16: breaking the buffer under adversarial bursts, curing PostgreSQL MVCC bloat on the fly, catching multi-wave KDD-99 cyber-attacks in real time, and pulling the plug with a live `SIGKILL` crash." |

---

### Segment 1: Scenario 1 — Breaking the Buffer (0:35 – 1:35)
| Time | Screen / OBS Action | Narration Script |
| :--- | :--- | :--- |
| **0:35–0:50** | Click **Start** in the top bar. Zoom / focus viewer attention on **Panel 1 (Buffer Pool Race)**. Show `LRU`, `Static-Partition`, `HALF`, `BUFFEREDHEAD`, and `Learned-HALF` streaming calmly. | "Let's start the multi-stream feed with a shared 32-frame buffer pool. Under steady arrivals, all five buffer policies look well-behaved. Now let's stress the system." |
| **0:50–1:12** | Hover over the amber **Inject Burst** Chaos Button, pause 1 s, and click it. Watch Panel 1's cumulative thrash chart shoot up for `LRU` while `BUFFEREDHEAD` and `Learned-HALF` stay flat. | "I'm clicking **Inject Burst**. Immediately, `LRU` evicts the active head pages of quieter streams just before consumption, causing its thrash counter to climb sharply. `BUFFEREDHEAD` enforces a protected-head invariant so active queue heads stay pinned, while `Learned-HALF` uses an online EWMA burst predictor to trim long-horizon tail pages proactively." |
| **1:12–1:35** | Click the orange **Adversarial Shift** Chaos Button. Point cursor at `Static-Partition` spiking and highlight the **Fallback Guard Activated** badge on `Learned-HALF`. | "Now let's inject an **Adversarial Shift** that rotates traffic skew onto cold streams. Notice how `Static-Partition` collapses—reaching over 2× offline oracle cost—while `Learned-HALF` detects the predictor drift, fires its shadow competitive fallback guard once, and holds a 1.041× empirical competitive ratio with 99.7% less thrashing than `LRU`." |

---

### Segment 2: Scenario 2 — Taming PostgreSQL MVCC Bloat Live (1:35 – 2:35)
| Time | Screen / OBS Action | Narration Script |
| :--- | :--- | :--- |
| **1:35–1:55** | Focus on **Panel 2 (MVCC Forensics & AutoCompact-Bandit)**. Ensure compaction strategy dropdown is set to **In-Place (FF=100)**. Point to rising `n_dead_tup`, WAL MB, and compaction latency gauges. | "Next, let's look inside PostgreSQL 16 storage. When micro-clusters are compacted in place using SQL `UPDATE` and `DELETE` with default fillfactor 100, PostgreSQL MVCC creates new tuple versions on every merge. Watch the live `pg_stat_user_tables` dead-tuple gauge climb past thousands while WAL traffic balloons and throughput drops." |
| **1:55–2:15** | Switch strategy dropdown to **In-Place HOT (FF=65)** briefly (5 s) to show partial relief, then switch to **Partition-Swap**. Point to `n_dead_tup` dropping to **0** and throughput doubling. | "Lowering fillfactor to 65 unlocks Heap-Only Tuple updates and trims WAL, but still leaves dead tuples behind. Switching to **Partition-Swap** builds compacted bucket rows into a fresh table and atomically executes `DETACH` and `ATTACH PARTITION` before dropping the old partition. Dead tuples drop straight to **zero**, WAL shrinks by 81%, and ingestion throughput more than doubles to nearly 29,000 points per second." |
| **2:15–2:35** | Switch strategy to **AutoCompact-Bandit** and workload selector to **Overlap** (then **UCI Seeds**). Highlight the LinUCB arm-selection bar chart shifting away from aggressive 90% merges toward gentler retention ratios. | "Static compaction budgets can still hurt clustering accuracy when classes overlap. Enabling **AutoCompact-Bandit** activates our label-free LinUCB controller. Using only internal bucket statistics and exact Ward $\Delta\text{SSE}$ penalties—never ground-truth labels—LinUCB automatically relaxes compaction on overlapping streams, recovering +0.087 ARI while preserving near-zero MVCC bloat." |

---

### Segment 3: Scenario 3 — Cyber-Attack Evolution Radar & Time-Travel (2:35 – 3:35)
| Time | Screen / OBS Action | Narration Script |
| :--- | :--- | :--- |
| **2:35–2:58** | Switch workload to **KDD-99** and focus on **Panel 3 (EvoGuard Evolution Radar)**. Show the Moment-Wasserstein $W_1$ timeline hovering around `0.10` during normal traffic, then spiking above `7.0` as `neptune` / `smurf` wave hits. | "Now let's switch to our multi-wave KDD-99 network intrusion stream. **EvoGuard** computes closed-form 1D Moment-Wasserstein drift directly from stored Cluster Feature moments—without scanning raw rows. During benign traffic, $W_1$ stays around 0.10 against an adaptive 0.80 threshold. The exact bucket a `neptune` SYN-flood or `smurf` wave arrives, $W_1$ spikes past 7.0—firing an instant alert with zero-bucket detection latency and 1.00 F1." |
| **2:58–3:18** | Click the highlighted alert card in Panel 3. Point to the SQL `GIN` lineage counts ($\mathcal{M}^{	ext{added}}, \mathcal{M}^{	ext{deleted}}, \mathcal{M}^{	ext{retained}}$) and the **Top-3 Root-Cause Features** pill badges (`serror_rate`, `srv_serror_rate`, `count`). | "Clicking the alert displays our in-database SQL `GIN` lineage diff—showing exactly how many micro-clusters spawned, retired, or persisted—alongside the top-three root-cause features ranked by per-dimension Wasserstein shift: `serror_rate`, `srv_serror_rate`, and `count`, matching the true attack signature with 100% accuracy." |
| **3:18–3:35** | Drag the **Pyramidal Time-Travel Slider** (`b_start` to `b_end`) across the attack boundary and click **Reconstruct Horizon**. Show the updated macro-cluster scatter / summary updating instantly. | "Finally, attendees can scrub our **Pyramidal Time-Travel Slider** across any historical bucket window. AcyCluDB subtracts PostgreSQL CF snapshots on the fly to reconstruct macro-clusters for that exact time horizon." |

---

### Segment 4: Scenario 4 — Live `SIGKILL` ACID Crash Recovery & Closing (3:35 – 4:30)
| Time | Screen / OBS Action | Narration Script |
| :--- | :--- | :--- |
| **3:35–3:58** | Focus on **Panel 4 (ACID Checkpoint & CF Conservation Monitor)**. Hover over the bright red **Send SIGKILL** Chaos Button, pause 1 s, and click it. Watch status turn red (`WORKER KILLED - SIGKILL`), then green (`RECOVERED in ~490 ms`). | "What happens if the ingestion worker dies mid-transaction? Let's pull the plug right now by clicking **Send SIGKILL**, issuing a real OS `SIGKILL` signal to the background worker process." *(pause 2 s while supervisor respawns worker)* "In under half a second—493 milliseconds on average—the supervisor respawns the worker." |
| **3:58–4:18** | Point cursor at Panel 4's audit readout: `Tuples Lost: 0`, `Duplicate Batches Skipped (batch_receipts): >0`, `ΔN = 0`, `‖ΔLS‖₂ = 0.0`, `‖ΔSS‖₂ = 0.0`. | "Because every batch commits its idempotency key to `batch_receipts`, updates micro-clusters, and advances `stream_checkpoints` inside one PostgreSQL ACID transaction, uncommitted work rolls back cleanly and replayed batches are skipped idempotently. Our live conservation audit confirms **zero lost tuples** and **exact zero error** across $N$, $\text{LS}$, and $\text{SS}$." |
| **4:18–4:30** | **Closing Card (Slide 2)** showing summary table highlights (99.9% less thrashing, 81% less WAL, 0 dead tuples, +0.087 ARI, 1.00 F1, 0 lost tuples) + GitHub/artifact QR placeholder + IIT Ropar credits. | "AcyCluDB shows how learning-augmented buffering, MVCC-aware partition compaction, and explainable SQL drift detection work together inside PostgreSQL. Come try the chaos buttons yourself at our ACM SIGMOD 2027 demo booth. Thank you!" |

---

## Post-Recording Verification
1. Verify total length is strictly **$\le$ 4:30** (SIGMOD demo videos are typically 3–5 minutes; 4:30 is the sweet spot).
2. Play back the exported MP4 with headphones to confirm crisp narration and legible dashboard text at 1080p.
3. Upload to YouTube as **Unlisted**, copy the `https://youtu.be/<VIDEO_ID>` URL, and replace `INSERT_VIDEO_ID` in `paper/main.tex` before final PDF export.
