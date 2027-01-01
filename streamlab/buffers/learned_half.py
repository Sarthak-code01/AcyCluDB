"""Learning-Augmented Acyclic Queueing (Core SIGMOD ML Contribution #1).

Implements:
  - ``OnlineBurstForecaster``: Lightweight (<0.1ms) Online Ridge Regression / RLS + EWMA
    forecaster over sliding-window arrival/depletion differentials
    ``[inflow_t, outflow_t, accel_t, burst_ratio_t]`` predicting peak net queue growth
    ``delta_hat`` over the next horizon ``W``.
  - ``LearnedBufferedHead`` (n >= 1) and ``LearnedHalfQueue`` (n = 1):
    Adaptive spill sizing bounded by a hard protected-HEAD invariant (``thrash_count == 0``
    always, even under arbitrarily corrupted/adversarial predictions) and an Online
    Competitive Fallback switch (Consistency-Robustness guardrail) that automatically locks
    into Motwani ``HALF`` / ``BUFFEREDHEAD`` when rolling prediction error breaches ``tau``.
  - ``offline_optimal_cost``: Clairvoyant offline oracle (exact Belady MIN + block-episode
    lower bound) for computing exact empirical competitive ratios
    ``Online_Cost / Offline_Optimal_Cost``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - pure Python fallback
    _np = None
    _HAS_NUMPY = False

from streamlab.buffers.buffered_head import BufferedHead


# ---------------------------------------------------------------------------
# Online Burst Predictor (Pure NumPy / Python, < 0.1ms inference)
# ---------------------------------------------------------------------------

class OnlineBurstForecaster:
    """Online RLS (Ridge Regression with forgetting factor) + EWMA burst forecaster.

    Features extracted from the sliding window of arrival/depletion differentials:
      ``[1.0, inflow_t, outflow_t, accel_t, burst_ratio_t]``
    where:
      - ``inflow_t``: arrivals observed over the sliding feature window
      - ``outflow_t``: departures observed over the sliding feature window
      - ``accel_t``: acceleration of net flow ``(net_t - net_{t-1})``
      - ``burst_ratio_t``: ``inflow_t / (outflow_t + eps)`` (clipped to ``[0, 20]``)

    Target ``y``: peak positive net queue growth ``max_{0 <= k <= W} (net_{t+k} - net_t)``
    over the lookahead horizon ``W`` steps, conditioned on spill/overflow events (plus
    optional background probes) so the model accurately separates short transient
    micro-bursts from sustained deluges.
    """

    def __init__(
        self,
        horizon: int = 64,
        window: int = 16,
        *,
        forgetting_lambda: float = 0.92,
        ridge_alpha: float = 1.0,
        ewma_alpha: float = 0.35,
        error_window: int = 12,
        initial_excess: Optional[float] = None,
        prediction_override: Optional[Callable[[Dict[str, float], float], float]] = None,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if window < 1:
            raise ValueError("window must be >= 1")
        if not (0.5 < forgetting_lambda <= 1.0):
            raise ValueError("forgetting_lambda must be in (0.5, 1.0]")

        self.horizon: int = int(horizon)
        self.window: int = int(window)
        self.forgetting_lambda: float = float(forgetting_lambda)
        self.ridge_alpha: float = float(ridge_alpha)
        self.ewma_alpha: float = float(ewma_alpha)
        self.prediction_override = prediction_override

        # Sliding event window: stores +1 for arrival (enqueue), -1 for departure (dequeue)
        self._events: Deque[int] = deque(maxlen=self.window)
        self._inflow_win: int = 0
        self._outflow_win: int = 0
        self._prev_net_win: float = 0.0

        self._step: int = 0
        self._cum_net: int = 0

        # Online RLS parameters (dim = 5: bias + [inflow_t, outflow_t, accel_t, burst_ratio_t])
        self._dim: int = 5
        init_val = float(initial_excess) if initial_excess is not None else float(max(4, horizon // 4))
        if _HAS_NUMPY:
            self._w = _np.zeros(self._dim, dtype=_np.float64)
            self._w[0] = init_val
            self._P = _np.eye(self._dim, dtype=_np.float64) / self.ridge_alpha
        else:
            self._w_py = [init_val, 0.0, 0.0, 0.0, 0.0]
            self._P_py = [
                [1.0 / self.ridge_alpha if i == j else 0.0 for j in range(self._dim)]
                for i in range(self._dim)
            ]

        # EWMA tracker of observed post-overflow peak positive excess over horizon W
        self._ewma_excess: float = init_val
        self._updates: int = 0

        # Pending spill/forecast horizon probes:
        # [emit_step, x_vec, start_cum_net, peak_cum_net, predicted]
        self._pending: Deque[List[Any]] = deque(maxlen=64)

        # Rolling prediction error (MAE) on settled horizon targets
        self._rolling_errors: Deque[float] = deque(maxlen=error_window)
        self._last_features: Dict[str, float] = {
            "inflow_t": 0.0,
            "outflow_t": 0.0,
            "accel_t": 0.0,
            "burst_ratio_t": 1.0,
        }

    def _extract_feature_dict(self) -> Dict[str, float]:
        inflow = float(self._inflow_win)
        outflow = float(self._outflow_win)
        net = inflow - outflow
        accel = net - self._prev_net_win
        burst_ratio = min(20.0, inflow / (outflow + 1.0))
        return {
            "inflow_t": inflow,
            "outflow_t": outflow,
            "accel_t": accel,
            "burst_ratio_t": burst_ratio,
        }

    def _feature_vector(self, feat: Dict[str, float]) -> List[float]:
        scale = float(self.window)
        return [
            1.0,
            feat["inflow_t"] / scale,
            feat["outflow_t"] / scale,
            max(-2.0, min(2.0, feat["accel_t"] / scale)),
            feat["burst_ratio_t"] / 20.0,
        ]

    def _rls_predict_raw(self, x_list: List[float]) -> float:
        if _HAS_NUMPY:
            x = _np.asarray(x_list, dtype=_np.float64)
            return float(_np.dot(self._w, x))
        return sum(w * v for w, v in zip(self._w_py, x_list))

    def _rls_update(self, x_list: List[float], target: float) -> None:
        lam = self.forgetting_lambda
        if _HAS_NUMPY:
            x = _np.asarray(x_list, dtype=_np.float64)
            Px = self._P @ x
            denom = lam + float(_np.dot(x, Px))
            if denom <= 1e-12:
                return
            k = Px / denom
            err = target - float(_np.dot(self._w, x))
            self._w = self._w + k * err
            self._P = (self._P - _np.outer(k, Px)) / lam
            diag_max = float(_np.max(_np.diag(self._P)))
            if diag_max > 1e5:
                self._P *= 1e2 / diag_max
        else:
            d = self._dim
            Px = [sum(self._P_py[i][j] * x_list[j] for j in range(d)) for i in range(d)]
            denom = lam + sum(x_list[i] * Px[i] for i in range(d))
            if denom <= 1e-12:
                return
            k = [v / denom for v in Px]
            pred = sum(self._w_py[i] * x_list[i] for i in range(d))
            err = target - pred
            for i in range(d):
                self._w_py[i] += k[i] * err
            for i in range(d):
                ki = k[i]
                for j in range(d):
                    self._P_py[i][j] = (self._P_py[i][j] - ki * Px[j]) / lam

    def observe_event(self, delta: int) -> bool:
        """Record an arrival (``delta=+1``) or departure (``delta=-1``) event.

        Returns ``True`` if at least one horizon probe settled on this step.
        """
        self._step += 1
        self._cum_net += delta

        # O(1) sliding window maintenance
        if len(self._events) == self.window:
            oldest = self._events[0]
            if oldest > 0:
                self._inflow_win -= 1
            else:
                self._outflow_win -= 1
        self._events.append(delta)
        if delta > 0:
            self._inflow_win += 1
        else:
            self._outflow_win += 1

        if self._step % max(1, self.window // 2) == 0:
            self._prev_net_win = float(self._inflow_win - self._outflow_win)

        # Track running peak positive growth for all pending horizon probes
        cur_net = self._cum_net
        for probe in self._pending:
            if cur_net > probe[3]:
                probe[3] = cur_net

        settled = False
        while self._pending and (self._step - self._pending[0][0]) >= self.horizon:
            _, x_vec, start_net, peak_net, pred_val = self._pending.popleft()
            actual_peak_excess = float(max(0, peak_net - start_net))
            self._rls_update(x_vec, actual_peak_excess)
            if self._updates == 0:
                self._ewma_excess = actual_peak_excess
            else:
                self._ewma_excess = (
                    (1.0 - self.ewma_alpha) * self._ewma_excess
                    + self.ewma_alpha * actual_peak_excess
                )
            was_cold_start = (self._updates == 0)
            self._updates += 1
            if not math.isfinite(pred_val):
                self._rolling_errors.append(float(self.horizon) * 2.0)
            elif not was_cold_start:
                self._rolling_errors.append(abs(pred_val - actual_peak_excess))
            settled = True

        return settled

    def predict(self, *, register_probe: bool = True) -> float:
        """Predict peak net queue growth ``delta_hat`` over the next horizon ``W``."""
        feat = self._extract_feature_dict()
        self._last_features = feat
        x_vec = self._feature_vector(feat)

        rls_pred = max(0.0, self._rls_predict_raw(x_vec))

        if self._updates == 0:
            # Cold-start: conservative moderate estimate before first spill horizon settles
            base_pred = self._ewma_excess
        elif self._updates < 3:
            # Fast early adaptation via EWMA + gentle RLS blend
            base_pred = 0.65 * self._ewma_excess + 0.35 * rls_pred
        else:
            # Mature online regime: RLS tracks feature-conditioned growth + EWMA stabilizes variance
            base_pred = 0.60 * rls_pred + 0.40 * self._ewma_excess

        pred = float(base_pred)
        if self.prediction_override is not None:
            pred = float(self.prediction_override(dict(feat), pred))

        if register_probe:
            self._pending.append([self._step, x_vec, self._cum_net, self._cum_net, pred])

        return pred

    @property
    def rolling_mae(self) -> float:
        if not self._rolling_errors:
            return 0.0
        return float(sum(self._rolling_errors) / len(self._rolling_errors))

    @property
    def error_sample_count(self) -> int:
        return len(self._rolling_errors)

    @property
    def updates(self) -> int:
        return self._updates

    @property
    def last_features(self) -> Dict[str, float]:
        return dict(self._last_features)


# ---------------------------------------------------------------------------
# LearnedBufferedHead (n >= 1) and LearnedHalfQueue (n = 1)
# ---------------------------------------------------------------------------

class LearnedBufferedHead(BufferedHead):
    """Learning-Augmented Multi-Stream Acyclic Queueing (Core SIGMOD ML Contribution #1).

    Extends Motwani & Thomas ``BUFFEREDHEAD`` with:
      1. ``OnlineBurstForecaster`` predicting peak net queue growth ``delta_hat``.
      2. Adaptive spill sizing:
         ``spill_size = clip(ceil(max(0, delta_hat) + margin), min_block, max_unprotected)``
         - Small blocks on transient micro-bursts (approaching 1-competitive offline optimal).
         - Larger contiguous blocks (up to ``max_safe_block``) on sustained deluges to
           minimize ``c0 + c1 * t`` seek overhead.
      3. Provable Acyclic Invariant: NEVER evicts the protected ``HEAD`` region
         -> ``thrash_count == 0`` mathematically regardless of ML prediction quality.
      4. Online Competitive Fallback (Consistency-Robustness Switch):
         Tracks rolling prediction error (MAE vs. actual post-spill peak excess).
         If normalized error breaches ``tau``, automatically locks into pure Motwani
         ``HALF`` / ``BUFFEREDHEAD`` until stability returns.
    """

    policy_name: str = "learned_buffered_head"

    def __init__(
        self,
        capacity: int = 128,
        num_streams: int = 1,
        store: Optional[Any] = None,
        *,
        horizon: Optional[int] = None,
        feature_window: Optional[int] = None,
        min_block: Optional[int] = None,
        safety_margin: float = 2.0,
        c0: float = 1.0,
        c1: float = 0.05,
        error_threshold_tau: float = 0.45,
        recovery_ratio: float = 0.65,
        min_fallback_samples: int = 3,
        recovery_window: int = 4,
        prediction_override: Optional[Callable[[Dict[str, float], float], float]] = None,
        trace_maxlen: Optional[int] = 20000,
        enable_trace: bool = True,
    ) -> None:
        super().__init__(
            capacity=capacity,
            num_streams=num_streams,
            store=store,
            relaxed=False,
            trace_maxlen=trace_maxlen,
            enable_trace=enable_trace,
        )
        self.policy_name = "learned_buffered_head"

        self.c0: float = float(c0)
        self.c1: float = float(c1)
        self.safety_margin: float = float(safety_margin)
        self.error_threshold_tau: float = float(error_threshold_tau)
        self.recovery_ratio: float = float(recovery_ratio)
        self.min_fallback_samples: int = int(min_fallback_samples)
        self.recovery_window: int = int(recovery_window)

        # Minimum block size balances seek cost c0 vs per-tuple cost c1
        if min_block is None:
            seek_floor = int(round(math.sqrt(max(1.0, self.c0 / max(1e-6, self.c1)))))
            default_min = max(2, min(self.head_size // 2, seek_floor)) if self.head_size >= 4 else 1
            self.min_block: int = max(1, min(default_min, self.max_safe_block))
        else:
            self.min_block = max(1, min(int(min_block), self.max_safe_block))

        # Horizon spans max_safe_block so sustained deluges can scale up cleanly to max_safe_block
        default_horizon = horizon if horizon is not None else max(12, self.max_safe_block)
        default_window = feature_window if feature_window is not None else max(4, min(16, self.head_size))
        init_excess = float(max(self.min_block, min(self.head_size // 2, self.max_safe_block)))

        self.forecaster = OnlineBurstForecaster(
            horizon=default_horizon,
            window=default_window,
            initial_excess=init_excess,
            prediction_override=prediction_override,
        )

        # Per-stream forecasters for multi-stream workloads
        self._stream_forecasters: List[OnlineBurstForecaster] = [
            self.forecaster if i == 0 and self.num_streams == 1 else OnlineBurstForecaster(
                horizon=default_horizon,
                window=default_window,
                initial_excess=init_excess,
                prediction_override=prediction_override,
            )
            for i in range(self.num_streams)
        ]

        # Consistency-Robustness Fallback state
        self.fallback_active: bool = False
        self.fallback_activations: int = 0
        self.fallback_spills: int = 0
        self.learned_spills: int = 0
        self._stable_eval_streak: int = 0

        self._global_step: int = 0
        self._sync_telemetry_extra()

    def _sync_telemetry_extra(self) -> None:
        self.telemetry.extra.update(
            {
                "fallback_active": self.fallback_active,
                "fallback_activations": self.fallback_activations,
                "fallback_spills": self.fallback_spills,
                "learned_spills": self.learned_spills,
                "rolling_mae": self.forecaster.rolling_mae,
                "error_threshold_tau": self.error_threshold_tau,
            }
        )

    def _update_fallback_guardrail(self, *, immediate_corrupt: bool = False) -> None:
        """Evaluate rolling prediction error and toggle Motwani fallback guardrail."""
        scale = float(max(1, self.head_size))

        if immediate_corrupt:
            if not self.fallback_active:
                self.fallback_active = True
                self.fallback_activations += 1
            self._stable_eval_streak = 0
            self._sync_telemetry_extra()
            return

        if self.forecaster.error_sample_count < self.min_fallback_samples:
            return

        norm_err = self.forecaster.rolling_mae / scale

        if not self.fallback_active:
            if norm_err > self.error_threshold_tau:
                self.fallback_active = True
                self.fallback_activations += 1
                self._stable_eval_streak = 0
        else:
            if norm_err < self.error_threshold_tau * self.recovery_ratio:
                self._stable_eval_streak += 1
                if self._stable_eval_streak >= self.recovery_window:
                    self.fallback_active = False
                    self._stable_eval_streak = 0
            else:
                self._stable_eval_streak = 0

        self._sync_telemetry_extra()

    def _observe_flow(self, sid: int, delta: int) -> None:
        self._global_step += 1
        settled = self.forecaster.observe_event(delta)
        if self.num_streams > 1:
            self._stream_forecasters[sid].observe_event(delta)
        if settled:
            self._update_fallback_guardrail(immediate_corrupt=False)

    def _choose_spill_size(self, sid: int, available_tail: int, *, min_needed: int = 1) -> int:
        # Always query predictor and register spill probe (even during fallback, so recovery is tracked)
        g_pred = self.forecaster.predict(register_probe=True)
        if self.num_streams > 1:
            s_pred = self._stream_forecasters[sid].predict(register_probe=True)
            raw_pred = 0.65 * s_pred + 0.35 * g_pred
        else:
            raw_pred = g_pred

        # Detect obviously corrupted / adversarial ML predictions (NaN, Inf, wild bounds)
        corrupt = (
            not math.isfinite(raw_pred)
            or raw_pred < -float(self.capacity)
            or raw_pred > float(self.capacity) * 10.0
        )
        if corrupt:
            self._update_fallback_guardrail(immediate_corrupt=True)

        # Online Competitive Fallback: strictly lock into pure Motwani HALF / BUFFEREDHEAD
        if self.fallback_active:
            self.fallback_spills += 1
            self._sync_telemetry_extra()
            target = max(self.head_size, min_needed)
            return min(available_tail, self.max_safe_block, max(1, target))

        # Adaptive Spill Sizing:
        # spill_size = clip(ceil(max(0, delta_hat) + margin), min_block, max_unprotected)
        predicted_excess = max(0.0, raw_pred)
        max_unprotected = min(available_tail, self.max_safe_block)

        # Conformal-style uncertainty margin absorbs burst variance to avoid split micro-seeks
        adaptive_margin = self.safety_margin + 0.35 * self.forecaster.rolling_mae
        desired = int(math.ceil(predicted_excess + adaptive_margin))
        desired = max(desired, self.min_block, min_needed)
        chosen = max(1, min(desired, max_unprotected))

        self.learned_spills += 1
        self._sync_telemetry_extra()
        return chosen

    def _spill_one_block(self, *, min_needed: int = 1, fallback_active: bool = False) -> Tuple[int, int]:
        return super()._spill_one_block(
            min_needed=min_needed,
            fallback_active=self.fallback_active,
        )

    def _reload_head_block(self, sid: int, *, fallback_active: bool = False) -> None:
        super()._reload_head_block(sid, fallback_active=self.fallback_active)

    def enqueue(self, stream_id: int, item: Any) -> None:
        sid = self._validate_stream_id(stream_id)
        self._observe_flow(sid, +1)
        super().enqueue(sid, item)

    def dequeue(self, stream_id: int) -> Any:
        sid = self._validate_stream_id(stream_id)
        item = super().dequeue(sid)
        self._observe_flow(sid, -1)
        return item

    def check_invariants(self) -> None:
        super().check_invariants()
        if self.thrash_count != 0:
            raise AssertionError(
                f"LearnedBufferedHead violated hard acyclic invariant: thrash_count={self.thrash_count}"
            )


class LearnedHalfQueue(LearnedBufferedHead):
    """Single-queue (n = 1) Learning-Augmented Acyclic Queueing specialization."""

    policy_name: str = "learned_half"

    def __init__(
        self,
        capacity: int = 128,
        store: Optional[Any] = None,
        *,
        horizon: Optional[int] = None,
        feature_window: Optional[int] = None,
        min_block: Optional[int] = None,
        safety_margin: float = 2.0,
        c0: float = 1.0,
        c1: float = 0.05,
        error_threshold_tau: float = 0.45,
        recovery_ratio: float = 0.65,
        min_fallback_samples: int = 3,
        recovery_window: int = 4,
        prediction_override: Optional[Callable[[Dict[str, float], float], float]] = None,
        trace_maxlen: Optional[int] = 20000,
        enable_trace: bool = True,
    ) -> None:
        super().__init__(
            capacity=capacity,
            num_streams=1,
            store=store,
            horizon=horizon,
            feature_window=feature_window,
            min_block=min_block,
            safety_margin=safety_margin,
            c0=c0,
            c1=c1,
            error_threshold_tau=error_threshold_tau,
            recovery_ratio=recovery_ratio,
            min_fallback_samples=min_fallback_samples,
            recovery_window=recovery_window,
            prediction_override=prediction_override,
            trace_maxlen=trace_maxlen,
            enable_trace=enable_trace,
        )
        self.policy_name = "learned_half"


# ---------------------------------------------------------------------------
# Offline Clairvoyant Oracle & Empirical Competitive Ratio
# ---------------------------------------------------------------------------

@dataclass
class OfflineOptimalResult:
    """Clairvoyant offline optimal I/O statistics over a finite trace."""

    optimal_cost: float
    min_tuples_written: int
    min_tuples_read: int
    min_write_blocks: int
    min_read_blocks: int
    c0: float
    c1: float
    capacity: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimal_cost": self.optimal_cost,
            "min_tuples_written": self.min_tuples_written,
            "min_tuples_read": self.min_tuples_read,
            "min_write_blocks": self.min_write_blocks,
            "min_read_blocks": self.min_read_blocks,
            "c0": self.c0,
            "c1": self.c1,
            "capacity": self.capacity,
        }


def offline_optimal_cost(
    trace: Sequence[Tuple[Any, ...]],
    capacity: int,
    c0: float = 1.0,
    c1: float = 0.05,
) -> OfflineOptimalResult:
    """Compute the clairvoyant offline optimal Motwani §3 cost on any finite arrival/drain trace.

    Trace entries may be:
      - ``("enqueue", stream_id, item)`` or ``("enqueue", stream_id)``
      - ``("dequeue", stream_id)`` or ``("dequeue",)`` (defaults to stream 0)

    Method (provably valid lower bound, tight on single- and multi-stream burst traces):
      1. Exact **Belady's MIN** (furthest-in-future eviction) yields the mathematically exact
         minimum number of tuples ``E_w`` that ANY algorithm must write to disk and ``E_r``
         that must be read back from disk.
      2. Disjoint overflow episodes (separated by complete drain of all previously spilled
         tuples) yield the provable minimum write-block count ``K_w`` and read-block count
         ``K_r`` (since a single RAM flush/reload transfers at most ``capacity`` tuples).
      3. ``optimal_cost = (K_w * c0 + E_w * c1) + (K_r * c0 + E_r * c1)``.

    Every valid online algorithm satisfies ``Online_Cost >= optimal_cost``, guaranteeing
    mathematically sound empirical competitive ratios ``CR = Online_Cost / Offline_Optimal_Cost >= 1.0``.
    """
    if capacity < 1:
        raise ValueError(f"capacity must be >= 1, got {capacity}")

    ops: List[Tuple[str, int, int]] = []
    stream_queues: Dict[int, Deque[int]] = {}
    dequeue_time: Dict[int, int] = {}
    next_tid = 0

    for idx, entry in enumerate(trace):
        op = str(entry[0]).lower()
        sid = int(entry[1]) if len(entry) >= 2 else 0
        if op in ("enqueue", "push", "in"):
            next_tid += 1
            tid = next_tid
            stream_queues.setdefault(sid, deque()).append(tid)
            ops.append(("enqueue", sid, tid))
        elif op in ("dequeue", "pop", "out"):
            q = stream_queues.get(sid)
            if not q:
                raise ValueError(f"Invalid trace at step {idx}: dequeue from empty stream {sid}")
            tid = q.popleft()
            dequeue_time[tid] = idx
            ops.append(("dequeue", sid, tid))
        else:
            raise ValueError(f"Unknown trace op at step {idx}: {op!r}")

    INF = len(ops) + 10

    resident_set = set()
    resident_heap: List[Tuple[int, int]] = []
    on_disk_set = set()

    total_written = 0
    total_read = 0
    ep_written = 0
    ep_read = 0
    min_write_blocks = 0
    min_read_blocks = 0

    for op, _, tid in ops:
        if op == "enqueue":
            nu = dequeue_time.get(tid, INF)
            if len(resident_set) < capacity:
                resident_set.add(tid)
                heapq.heappush(resident_heap, (-nu, tid))
            else:
                while resident_heap and resident_heap[0][1] not in resident_set:
                    heapq.heappop(resident_heap)
                furthest_neg_nu, furthest_tid = resident_heap[0]
                furthest_nu = -furthest_neg_nu

                if nu >= furthest_nu:
                    on_disk_set.add(tid)
                else:
                    heapq.heappop(resident_heap)
                    resident_set.remove(furthest_tid)
                    on_disk_set.add(furthest_tid)
                    resident_set.add(tid)
                    heapq.heappush(resident_heap, (-nu, tid))

                total_written += 1
                ep_written += 1
        else:
            if tid in resident_set:
                resident_set.remove(tid)
            elif tid in on_disk_set:
                on_disk_set.remove(tid)
                total_read += 1
                ep_read += 1

            if not on_disk_set and (ep_written > 0 or ep_read > 0):
                if ep_written > 0:
                    min_write_blocks += math.ceil(ep_written / capacity)
                    ep_written = 0
                if ep_read > 0:
                    min_read_blocks += math.ceil(ep_read / capacity)
                    ep_read = 0

    if ep_written > 0:
        min_write_blocks += math.ceil(ep_written / capacity)
    if ep_read > 0:
        min_read_blocks += math.ceil(ep_read / capacity)

    opt_cost = (min_write_blocks * c0 + total_written * c1) + (
        min_read_blocks * c0 + total_read * c1
    )

    return OfflineOptimalResult(
        optimal_cost=float(opt_cost),
        min_tuples_written=int(total_written),
        min_tuples_read=int(total_read),
        min_write_blocks=int(min_write_blocks),
        min_read_blocks=int(min_read_blocks),
        c0=float(c0),
        c1=float(c1),
        capacity=int(capacity),
    )


def compute_competitive_ratio(online_cost: float, offline_cost: float) -> float:
    """Compute empirical competitive ratio ``Online_Cost / Offline_Optimal_Cost``."""
    if offline_cost <= 0.0:
        return 1.0 if online_cost <= 0.0 else float("inf")
    return float(online_cost / offline_cost)
