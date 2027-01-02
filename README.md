# AcyCluDB — PostgreSQL-Native Streaming Micro-Clustering with Adaptive Buffer Management, MVCC Partition-Swap Compaction & EvoGuard Radar

AcyCluDB is a PostgreSQL 17-backed streaming analytics and micro-clustering engine engineered for **ACM SIGMOD 2027**. It unifies four research pillars inside a single reproducible codebase:

1. **Thrash-Resistant Hierarchical Buffering (`LRU`, `HALF`, `BUFFEREDHEAD`, `Learned-HALF`)**: Bounds competitive ratio against the offline Belady oracle under 10× bursty floods while preserving worst-case HALF fallback guarantees under adversarial shifts.
2. **MVCC-Aware Partition-Swap Compaction**: Eliminates PostgreSQL MVCC write-amplification and dead-tuple bloat (`n_dead_tup = 0`) via atomic `COPY` + `DETACH`/`ATTACH`/`DROP` bucket partition swaps with exact additive Clustering Feature (CF) conservation ($\Delta N = 0, \Delta \mathrm{LS} = 0, \Delta \mathrm{SS} = 0$).
3. **Label-Free LinUCB `AutoCompact-Bandit`**: Selects per-bucket compaction strategies (`partition_swap` vs. `inplace_hot`) and scale-invariant $\Delta\text{SSE}$ thresholds directly from 6D SQL bucket statistics—recovering `Seeds` Macro-ARI where static thresholds over-merge.
4. **EvoGuard Cyber-Attack Radar**: Combines SQL-native `GIN`-indexed `idlist &&` lineage diffs (`M_added`, `M_deleted`, `M_retained`) with closed-form Moment-Wasserstein ($W_2$) drift detection and Top-3 Feature Attribution (`neptune`, `smurf`, `portsweep`).

---

## One-Command Quickstart

### Linux / WSL / macOS (`Makefile`)
```bash
make demo                  # Start PostgreSQL 17 + launch live UI at http://localhost:8080
make confirm               # Run full Phase 1-4 regression & SIGKILL ACID verification suite
make reproduce             # Run sigmod_eval.py (fast) + build all 3 vector-PDF figures
make reproduce SCALE=full  # Full publication scale (50k-200k tuples across 5 seeds)
```

### Windows PowerShell (`scripts/run_all.ps1`)
```powershell
.\scripts\run_all.ps1 -Task demo
.\scripts\run_all.ps1 -Task confirm
.\scripts\run_all.ps1 -Task reproduce
.\scripts\run_all.ps1 -Task reproduce -Scale full -Seeds 5
```

---

## SIGMOD 2027 Interactive Mission-Control Cockpit (`http://localhost:8080`)

Zero-build-step dark-mode UI (FastAPI + WebSockets + Tailwind CDN + Apache ECharts 5 CDN) mapped 1:1 to four conference demo scenarios:

| Panel | Demo Scenario | Live Controls & Observability |
| :--- | :--- | :--- |
| **Panel 1** | The Thrashing Seismograph | Stacked `HEAD` / `TAIL` / `SPILLED` memory meter + real-time Cumulative Thrash & Empirical Competitive Ratio vs. `LRU`/`HALF`. |
| **Panel 2** | Split-Screen Cluster & Time-Travel Canvas | Left: RAM micro-clusters ($q \le 32$, RMS radii); Right: PostgreSQL disk clusters fusing + interactive Time-Horizon Slider comparing Exact SQL vs. Pyramidal Snapshot subtraction. |
| **Panel 3** | MVCC Write-Amplification & Bandit X-Ray | Live WAL MB, Dead Tuples (`n_dead_tup`), Row Reduction %, Macro-ARI, and live LinUCB Bandit Arm rationale log (`partition_swap` vs. `inplace_hot`). |
| **Panel 4** | EvoGuard Cyber-Attack Radar | Live Moment-Wasserstein drift timeline, SQL Evolution Diff (`M_added`, `M_deleted`, `M_retained`), and Top-3 Feature Attribution alert feed. |

**3 Interactive Chaos Buttons:**
- **`[Inject 10x Traffic Burst]`** — triggers a live transient burst flood.
- **`[Inject Adversarial Shift]`** — shifts working-set keys to exercise the `Learned-HALF` safe fallback guardrail live.
- **`[SIGKILL Engine & Recover]`** — genuinely terminates `ui/worker_proc.py` via POSIX `SIGKILL` / Windows `TerminateProcess`, displays `ENGINE CRASHED`, then respawns from `stream_checkpoints` with live green verification: `ACID RECOVERY VERIFIED: 0 TUPLES LOST | ΔN = 0, ΔLS = 0.000000`.

---

## Contributors

- **Sarthak Keshaowar** ([@Sarthak-code01](https://github.com/Sarthak-code01))
- **Harshit Sahu** ([@Harshit-S1](https://github.com/Harshit-S1))
