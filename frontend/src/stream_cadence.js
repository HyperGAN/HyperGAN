// Adaptive stream query, gap recovery, and frame-rate-aligned render scheduling.

export function buildStreamQuery({
  mapRevision,
  ready = false,
  controlsOnly = false,
  cursor = null,
  series = [],
  supportsAdaptive = false,
}) {
  const query = new URLSearchParams({ stream_id: `projection:${mapRevision}` });
  if (!ready || controlsOnly) {
    query.set("frames", "0");
    return query;
  }
  if (cursor) query.set("cursor", cursor);
  if (supportsAdaptive) {
    query.set("framing", "adaptive");
    const sorted = [...new Set(series)].filter(Boolean).sort();
    if (sorted.length > 0 && sorted.length <= 32) {
      query.set("series", sorted.join(","));
    }
  }
  return query;
}

export function createGapTracker() {
  return { lastCursor: null, consecutiveSameCursor: 0 };
}

// Preserve reduced worker state when a gap occurs after forward cursor progress,
// but switch cleanly to a fresh bootstrap if the server recommends it or if
// repeated gaps stall at the exact same cursor (preventing infinite reconnect loops).
export function classifyGapRecovery(payload, currentCursor, tracker = createGapTracker()) {
  const reason = payload?.reason || "";
  const recover = payload?.recover || "";
  if (reason === "catchup_bootstrap_recommended") {
    return {
      action: "rebootstrap",
      delayMs: 0,
      notice: "Stream fell far behind live training; refreshing bounded history…",
      tracker: createGapTracker(),
    };
  }
  const sameCursor = tracker.lastCursor === currentCursor;
  const count = sameCursor ? tracker.consecutiveSameCursor + 1 : 1;
  const nextTracker = { lastCursor: currentCursor, consecutiveSameCursor: count };
  if (
    (recover === "request_fresh_bootstrap" && sameCursor && count >= 2) ||
    (sameCursor && count >= 3)
  ) {
    return {
      action: "rebootstrap",
      delayMs: 0,
      notice: "Refreshing bounded history to catch up with fast training updates…",
      tracker: createGapTracker(),
    };
  }
  return {
    action: "reconnect",
    delayMs: 100,
    notice: "Catching up from the last applied frame…",
    tracker: nextTracker,
  };
}

export class AdaptiveRenderScheduler {
  constructor(
    callback,
    {
      minIntervalMs = 120,
      maxIntervalMs = 500,
      slowRenderMs = 28,
      fastRenderMs = 10,
      now = () => (typeof performance !== "undefined" ? performance.now() : Date.now()),
      isHidden = () => typeof document !== "undefined" && document.hidden === true,
      scheduleTimeout = (fn, ms) => setTimeout(fn, ms),
      cancelTimeout = (id) => clearTimeout(id),
      scheduleRaf =
        typeof requestAnimationFrame === "function"
          ? (fn) => requestAnimationFrame(fn)
          : null,
      cancelRaf =
        typeof cancelAnimationFrame === "function"
          ? (id) => cancelAnimationFrame(id)
          : null,
    } = {},
  ) {
    this.callback = callback;
    this.minIntervalMs = minIntervalMs;
    this.maxIntervalMs = maxIntervalMs;
    this.slowRenderMs = slowRenderMs;
    this.fastRenderMs = fastRenderMs;
    this.intervalMs = minIntervalMs;
    this._now = now;
    this._isHidden = isHidden;
    this._scheduleTimeout = scheduleTimeout;
    this._cancelTimeout = cancelTimeout;
    this._scheduleRaf = scheduleRaf;
    this._cancelRaf = cancelRaf;
    this._timer = null;
    this._raf = null;
    this._dirty = false;
    this._lastRenderAt = -Infinity;
  }

  schedule() {
    this._dirty = true;
    if (this._isHidden()) return;
    if (this._timer !== null || this._raf !== null) return;
    const elapsed = this._now() - this._lastRenderAt;
    const delay = Math.max(0, this.intervalMs - elapsed);
    if (delay <= 0 && this._scheduleRaf) {
      this._raf = this._scheduleRaf(() => {
        this._raf = null;
        this._flush();
      });
      return;
    }
    this._timer = this._scheduleTimeout(() => {
      this._timer = null;
      if (this._isHidden()) return;
      if (this._scheduleRaf) {
        this._raf = this._scheduleRaf(() => {
          this._raf = null;
          this._flush();
        });
      } else {
        this._flush();
      }
    }, Math.max(delay, this._scheduleRaf ? 0 : this.intervalMs));
  }

  onVisible() {
    if (!this._dirty || this._isHidden()) return;
    this.cancel();
    this._flush();
  }

  cancel() {
    if (this._timer !== null) {
      this._cancelTimeout(this._timer);
      this._timer = null;
    }
    if (this._raf !== null && this._cancelRaf) {
      this._cancelRaf(this._raf);
      this._raf = null;
    }
  }

  _flush() {
    if (!this._dirty || this._isHidden()) return;
    this._dirty = false;
    const started = this._now();
    try {
      this.callback();
    } finally {
      const finished = this._now();
      this._lastRenderAt = finished;
      const duration = Math.max(0, finished - started);
      if (duration >= this.slowRenderMs) {
        this.intervalMs = Math.min(this.maxIntervalMs, Math.round(this.intervalMs * 1.5));
      } else if (duration <= this.fastRenderMs && this.intervalMs > this.minIntervalMs) {
        this.intervalMs = Math.max(this.minIntervalMs, Math.round(this.intervalMs * 0.85));
      }
    }
  }
}
