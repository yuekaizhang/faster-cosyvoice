"""Opt-in front-process allocator diagnostics on the batcher's event loop."""

import asyncio
import json
import logging
import os
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)
_MIB = 1024**2
_JUMP_BYTES = 512 * _MIB
_INTERVAL_S = 60


class GpuMemoryMonitor:
    """Sample even when idle. Never retain a session or reset allocator peaks."""

    def __init__(self, model, memory_stats: Callable):
        self._model = model
        self._memory_stats = memory_stats
        self._timer: asyncio.TimerHandle | None = None
        self._previous: tuple[int, int] | None = None

    def start(self):
        self._periodic()

    def stop(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _periodic(self):
        self._timer = asyncio.get_running_loop().call_later(_INTERVAL_S, self._periodic)
        self._sample("periodic")

    def after_batch(self, sessions, plans):
        if self._timer is not None:
            self._sample("jump", sessions, plans)

    def _sample(self, reason, sessions=None, plans=None):
        try:
            self._record(reason, sessions, plans)
        except Exception:
            # Diagnostics should never prevent a completed batch from being delivered.
            self.stop()
            logger.exception("Disabling GPU memory diagnostics after a sampling error")

    def _record(self, reason, sessions, plans):
        model = self._model
        stats = self._memory_stats(model.device)
        reserved = stats["reserved_bytes.all.current"]
        peak = stats["allocated_bytes.all.peak"]
        prev_reserved, prev_peak = self._previous or (reserved, peak)
        # A periodic sample can fall inside a batch. Keep the last completed
        # batch as the baseline so that we still report its shape on return.
        if self._previous is None or sessions is not None:
            self._previous = reserved, peak
        if sessions is not None and max(reserved - prev_reserved, peak - prev_peak) < _JUMP_BYTES:
            return

        flow = model.flow
        hift_graph = getattr(model.hift, "_stream_graph", None)
        record = {
            "event": "gpu_memory",
            "reason": reason,
            "unix_s": time.time(),
            "pid": os.getpid(),
            "device": str(model.device),
            "allocated_mib": stats["allocated_bytes.all.current"] // _MIB,
            "reserved_mib": reserved // _MIB,
            "peak_allocated_mib": peak // _MIB,
            "inactive_split_mib": stats.get("inactive_split_bytes.all.current", 0) // _MIB,
            "flow_graph_count": len(getattr(flow.decoder.estimator, "_graph_cache", {})),
            "hift_graph_count": len(hift_graph.entries) if hift_graph else 0,
        }
        if sessions is not None:
            # _finish_chunk has appended the generated prefix to each cache.
            # Flow also sees the reference. HiFT only sees generated frames.
            hift_lengths = [s.mel_cache.shape[-1] for s in sessions]
            lengths = [
                s.cond.prompt_feat.shape[1] + n for s, n in zip(sessions, hift_lengths, strict=True)
            ]
            record.update(
                reserved_delta_mib=(reserved - prev_reserved) // _MIB,
                peak_delta_mib=(peak - prev_peak) // _MIB,
                batch_size=len(sessions),
                mel_lengths=lengths,
                hift_lengths=hift_lengths,
                max_mel_length=max(lengths),
                finalize_count=sum(p.finalize for p in plans),
            )
        logger.info(json.dumps(record))
