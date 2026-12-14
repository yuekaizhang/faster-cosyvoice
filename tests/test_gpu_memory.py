"""Exercise the front-process monitor with synthetic allocator counters only."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from faster_cosyvoice.server.arguments import build_argument_parser, build_server_configs
from faster_cosyvoice.streaming.gpu_memory import GpuMemoryMonitor, logger
from faster_cosyvoice.streaming.token2wav_batcher import Token2WavWorker

MIB = 1024**2


def session(prompt, generated):
    return SimpleNamespace(
        cond=SimpleNamespace(prompt_feat=SimpleNamespace(shape=(1, prompt, 80))),
        mel_cache=SimpleNamespace(shape=(1, 80, generated)),
    )


class TestGpuMemory(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stats = {
            "reserved_bytes.all.current": 800 * MIB,
            "allocated_bytes.all.current": 400 * MIB,
            "allocated_bytes.all.peak": 600 * MIB,
        }
        self.model = SimpleNamespace(
            device="cuda:1",
            flow=SimpleNamespace(decoder=SimpleNamespace(estimator=SimpleNamespace())),
            hift=SimpleNamespace(),
        )
        self.read = Mock(return_value=self.stats)
        self.monitor = GpuMemoryMonitor(self.model, self.read)
        self.addCleanup(self.monitor.stop)

    def test_opt_in(self):
        parser = build_argument_parser()
        for args in ([], ["--log-gpu-memory"]):
            _, _, server = build_server_configs(parser.parse_args(args))
            self.assertEqual(server.log_gpu_memory, bool(args))

    async def test_periodic_and_batch_threshold(self):
        sessions = [session(40, 200), session(60, 400)]
        plans = [SimpleNamespace(finalize=False), SimpleNamespace(finalize=True)]
        with self.assertLogs(logger, "INFO") as log:
            self.monitor.start()
            self.read.assert_called_once_with("cuda:1")
            self.stats["reserved_bytes.all.current"] += 511 * MIB
            self.monitor.after_batch(sessions, plans)
            self.model.flow.decoder.estimator._graph_cache = {512: object()}
            self.model.hift._stream_graph = SimpleNamespace(entries={64: object()})
            self.stats["reserved_bytes.all.current"] += 512 * MIB
            self.monitor.after_batch(sessions, plans)
            self.stats["allocated_bytes.all.peak"] += 600 * MIB
            self.monitor.after_batch(sessions, plans)
            timer = self.monitor._timer
            self.monitor.stop()
            self.assertTrue(timer.cancelled())
        initial, jump, peak = [json.loads(r.getMessage()) for r in log.records]
        self.assertEqual(initial["reason"], "periodic")
        self.assertEqual(initial["flow_graph_count"], 0)
        self.assertEqual(jump["reason"], "jump")
        self.assertEqual(jump["reserved_delta_mib"], 512)
        self.assertEqual(jump["flow_graph_count"], 1)
        self.assertEqual(jump["hift_graph_count"], 1)
        self.assertEqual(jump["mel_lengths"], [240, 460])
        self.assertEqual(jump["hift_lengths"], [200, 400])
        self.assertEqual(jump["finalize_count"], 1)
        self.assertEqual(peak["peak_delta_mib"], 600)

    async def test_sampling_failure_does_not_drop_pcm(self):
        for mode in ("serial", "packed"):
            self.model.stream_step = Mock(return_value=b"pcm")
            self.model.stream_step_batched = Mock(return_value=[b"pcm"])
            self.read.side_effect = [self.stats, RuntimeError("unavailable")]
            worker = Token2WavWorker(self.model, mode=mode, memory_monitor=self.monitor)
            await worker.start()
            try:
                with self.assertLogs(logger, "ERROR"):
                    pcm = await worker.submit(session(40, 200), SimpleNamespace(finalize=True), 0)
                self.assertEqual(pcm, b"pcm")
                self.assertIsNone(self.monitor._timer)
            finally:
                await worker.stop()
