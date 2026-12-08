"""Pure-logic tests for QLC+ Simple Desk read-back and edit adoption."""

from __future__ import annotations

import asyncio
import io
import sys
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

import app


class VerboseLoggingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._old_verbose = app.VERBOSE
        self._old_env_verbose = app.os.environ.get("APP_VERBOSE")
        app._vlog_last.clear()

    def tearDown(self) -> None:
        app.VERBOSE = self._old_verbose
        if self._old_env_verbose is None:
            app.os.environ.pop("APP_VERBOSE", None)
        else:
            app.os.environ["APP_VERBOSE"] = self._old_env_verbose
        app._vlog_last.clear()

    def _capture(self, level: int, message: str, key: str | None = None) -> str:
        buf = io.StringIO()
        with redirect_stdout(buf):
            app.vlog(level, message, key=key)
        return buf.getvalue()

    def test_level_zero_is_silent(self) -> None:
        app.VERBOSE = 0
        self.assertEqual(self._capture(1, "hidden"), "")

    def test_level_one_prints_timestamped_line(self) -> None:
        app.VERBOSE = 1
        self.assertRegex(
            self._capture(1, "poll failed", key="poll"),
            r"^\d{2}:\d{2}:\d{2} poll failed\n$",
        )

    def test_same_key_is_rate_limited_within_one_second(self) -> None:
        app.VERBOSE = 1
        self.assertIn("poll failed", self._capture(1, "poll failed", key="poll"))
        self.assertEqual(self._capture(1, "poll failed", key="poll"), "")

    def test_rate_limit_expires_after_one_second(self) -> None:
        app.VERBOSE = 1
        clock = [100.0]
        with mock.patch.object(
            app.time, "monotonic", side_effect=lambda: clock[0]
        ):
            self.assertIn("tick", self._capture(1, "tick", key="tick"))
            clock[0] += 0.5
            self.assertEqual(self._capture(1, "tick", key="tick"), "")
            clock[0] += 0.6
            self.assertIn("tick", self._capture(1, "tick", key="tick"))

    def test_different_keys_both_print(self) -> None:
        app.VERBOSE = 1
        self.assertIn("one", self._capture(1, "one", key="a"))
        self.assertIn("two", self._capture(1, "two", key="b"))

    def test_level_two_requires_verbose_two(self) -> None:
        app.VERBOSE = 1
        self.assertEqual(self._capture(2, "detail", key="detail"), "")
        app.VERBOSE = 2
        self.assertIn("detail", self._capture(2, "detail", key="detail"))

    def test_verbose_argv_forms(self) -> None:
        for argv, expected in (
            (["-v"], 1),
            (["--verbose"], 1),
            (["--verbose", "2"], 2),
        ):
            with mock.patch.object(sys, "argv", ["app.py", *argv]):
                app.configure_verbose_from_argv()
            self.assertEqual(app.VERBOSE, expected)
            self.assertEqual(app.os.environ.get("APP_VERBOSE"), str(expected))

    def test_env_verbose_used_without_argument(self) -> None:
        with mock.patch.dict(app.os.environ, {"APP_VERBOSE": "2"}):
            with mock.patch.object(sys, "argv", ["app.py"]):
                app.configure_verbose_from_argv()
            self.assertEqual(app.VERBOSE, 2)


class Phase0StatsTests(unittest.TestCase):
    def test_line_reports_s_p_t_and_resets_window(self) -> None:
        stats = app.Phase0Stats()
        stats.window_start = 10.0
        stats.note_dmx_frame(10.0)
        stats.note_dmx_frame(10.02)
        stats.note_send(0.001)
        stats.note_poll_request()
        stats.note_poll_request()
        stats.note_poll_reply(0.004, 2048)
        stats.note_poll_timeout()
        stats.note_telemetry(10.0, {"1": 10})
        stats.note_telemetry(10.03, {"1": 11, "2": 5})
        line = stats.take_line(11.0)
        self.assertIn("S 2.0 frames/s", line)
        self.assertIn("max_gap 20.0 ms", line)
        self.assertIn("sent 1.0/s", line)
        self.assertIn("P 2.0 req/s", line)
        self.assertIn("reply 2048 B", line)
        self.assertIn("rtt 4.0/4.0 ms", line)
        self.assertIn("timeouts 1", line)
        self.assertIn("T 2.0 frames/s", line)
        self.assertIn("chg 2.0/s", line)
        self.assertEqual(stats.dmx_frames, 0)
        self.assertEqual(stats.poll_requests, 0)
        self.assertEqual(stats.channel_changes, 0)

    def test_send_delta_histogram_reports_and_resets(self) -> None:
        stats = app.Phase0Stats()
        stats.window_start = 0.0
        for delta in (1, 1, 2, 3):
            stats.note_send_delta(delta)
        line = stats.take_line(1.0)
        self.assertIn("d1 50% d2 25% d3+ 25%", line)
        self.assertEqual(
            (stats.send_delta_1, stats.send_delta_2, stats.send_delta_3p),
            (0, 0, 0),
        )
        # Seeded channel state survives the window reset.
        stats.note_telemetry(11.1, {"1": 11, "2": 5})
        self.assertEqual(stats.channel_changes, 0)


class ChannelReplyParsingTests(unittest.TestCase):
    def test_parses_four_field_v5_reply(self) -> None:
        message = "QLC+API|getChannelsValues|1|121||1|2|103||1|3|0||0"
        rows = app.parse_channels_values_reply(message, 3)
        self.assertEqual(
            rows,
            [(1, 121, True), (2, 103, True), (3, 0, False)],
        )

    def test_parses_three_field_legacy_reply(self) -> None:
        message = "QLC+API|getChannelsValues|1|121|255|2|103|0"
        rows = app.parse_channels_values_reply(message, 2)
        self.assertEqual(rows, [(1, 121, None), (2, 103, None)])

    def test_tolerates_one_trailing_separator(self) -> None:
        message = "QLC+API|getChannelsValues|5|7||0|6|8||0|"
        rows = app.parse_channels_values_reply(message, 2)
        self.assertEqual(rows, [(5, 7, False), (6, 8, False)])

    def test_rejects_foreign_or_malformed_replies(self) -> None:
        with self.assertRaises(ValueError):
            app.parse_channels_values_reply("QLC+API|getFunctionsList|1|x", 1)
        with self.assertRaises(ValueError):
            app.parse_channels_values_reply("QLC+API|getChannelsValues|1|x||0", 1)
        with self.assertRaises(ValueError):
            app.parse_channels_values_reply("QLC+API|getChannelsValues|1|2|3", 2)


class MergedViewTests(unittest.TestCase):
    def test_fresh_readback_overrides_sent_values(self) -> None:
        sent = {1: 10, 2: 20, 3: 30}
        readback = {1: bytearray([11, 20, 0])}
        merged = app.merge_readback_channels(
            sent, readback, {1: 100.0}, 100.1, fresh_sec=0.6
        )
        self.assertEqual(merged, {1: 11, 2: 20, 3: 0})

    def test_recent_send_wins_over_older_poll_reply(self) -> None:
        sent = {1: 10, 2: 20}
        readback = {1: bytearray([11, 22])}
        merged = app.merge_readback_channels(
            sent,
            readback,
            {1: 100.0},
            100.1,
            fresh_sec=0.6,
            sent_recent={1: [(100.05, 10)], 2: [(99.0, 20)]},
        )
        self.assertEqual(merged, {1: 10, 2: 22})

    def test_old_send_lets_fresh_readback_override(self) -> None:
        sent = {1: 10}
        readback = {1: bytearray([11])}
        merged = app.merge_readback_channels(
            sent,
            readback,
            {1: 100.0},
            100.4,
            fresh_sec=0.6,
            sent_recent={1: [(100.0, 10)]},
        )
        self.assertEqual(merged, {1: 11})

    def test_stale_readback_falls_back_to_sent_values(self) -> None:
        sent = {1: 10, 2: 20}
        readback = {1: bytearray([11, 22])}
        merged = app.merge_readback_channels(
            sent, readback, {1: 100.0}, 101.0, fresh_sec=0.6
        )
        self.assertEqual(merged, sent)

    def test_readback_without_timestamp_is_ignored(self) -> None:
        sent = {1: 10}
        merged = app.merge_readback_channels(
            sent, {1: bytearray([99])}, {}, 100.0
        )
        self.assertEqual(merged, sent)

    def test_universe_offset_and_untouched_zero_channels(self) -> None:
        sent = {513: 7}
        readback = {1: bytearray([5]), 2: bytearray([9, 0, 4])}
        merged = app.merge_readback_channels(
            sent, readback, {1: 10.0, 2: 10.0}, 10.1
        )
        self.assertEqual(merged, {1: 5, 513: 9, 515: 4})

    def test_payload_keeps_string_keys_and_drops_zero(self) -> None:
        payload = app.active_channel_payload({1: 10, 2: 0, 513: 4})
        self.assertEqual(payload, {"1": 10, "513": 4})
        self.assertTrue(all(isinstance(k, str) for k in payload))


def observe(
    detector: app.QlcEditDetector,
    *,
    universe: int,
    values: bytearray,
    now: float,
    recent_sent: dict[int, list[tuple[float, int]]] | None = None,
    tracked: set[int] | None = None,
    allowed: bool = True,
    last_sent: dict[int, int] | None = None,
    overrides: bytearray | None = None,
    poll_started_at: float = 0.0,
) -> list[tuple[int, int]]:
    return detector.observe(
        universe=universe,
        values=values,
        overrides=overrides,
        now=now,
        recent_sent=recent_sent or {},
        tracked=tracked or set(),
        allowed=allowed,
        last_sent=last_sent or {},
        poll_started_at=poll_started_at,
    )


class EditDetectorTests(unittest.TestCase):
    def test_single_changed_poll_is_not_adopted(self) -> None:
        detector = app.QlcEditDetector()
        adopted = observe(
            detector,
            universe=1,
            values=bytearray([100, 0, 0]),
            now=10.0,
            last_sent={1: 10},
            tracked={1},
        )
        self.assertEqual(adopted, [])

    def test_two_consecutive_polls_adopt(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([100, 0, 0])
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.0,
                last_sent={1: 10},
                tracked={1},
            ),
            [],
        )
        adopted = observe(
            detector,
            universe=1,
            values=values,
            now=10.06,
            last_sent={1: 10},
            tracked={1},
        )
        self.assertEqual(adopted, [(1, 100)])

    def test_second_poll_too_soon_keeps_candidate(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([100, 0, 0])
        observe(
            detector,
            universe=1,
            values=values,
            now=10.0,
            last_sent={1: 10},
            tracked={1},
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.01,
                last_sent={1: 10},
                tracked={1},
            ),
            [],
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.06,
                last_sent={1: 10},
                tracked={1},
            ),
            [(1, 100)],
        )

    def test_value_close_to_recent_sent_is_not_adopted(self) -> None:
        detector = app.QlcEditDetector(delta=2)
        values = bytearray([12, 0, 0])
        recent = {1: [(10.0, 10)]}
        for offset in (0.0, 0.06, 0.12):
            self.assertEqual(
                observe(
                    detector,
                    universe=1,
                    values=values,
                    now=10.0 + offset,
                    recent_sent=recent,
                    tracked={1},
                ),
                [],
            )

    def test_value_close_to_last_sent_is_not_adopted_after_history_expiry(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([100, 0, 0])
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.0,
                last_sent={1: 100},
                tracked={1},
            ),
            [],
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.06,
                last_sent={1: 100},
                tracked={1},
            ),
            [],
        )

    def test_zero_value_for_tracked_channel_can_be_adopted(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([0, 0, 0])
        observe(
            detector,
            universe=1,
            values=values,
            now=10.0,
            last_sent={1: 100},
            tracked={1},
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.06,
                last_sent={1: 100},
                tracked={1},
            ),
            [(1, 0)],
        )

    def test_untouched_zero_channels_are_ignored(self) -> None:
        detector = app.QlcEditDetector()
        empty = bytearray(512)
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=empty,
                now=10.0,
            ),
            [],
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=empty,
                now=10.06,
            ),
            [],
        )

    def test_output_value_without_simple_desk_override_is_ignored(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([100, 0, 0])
        overrides = bytearray([0, 0, 0])
        for offset in (0.0, 0.06):
            self.assertEqual(
                observe(
                    detector,
                    universe=1,
                    values=values,
                    overrides=overrides,
                    now=10.0 + offset,
                    tracked={1},
                ),
                [],
            )

    def test_first_poll_after_reconnect_only_seeds(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([100, 0, 0])
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.0,
                tracked={1},
            ),
            [],
        )
        detector.reset()
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=20.0,
                tracked={1},
            ),
            [],
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=20.06,
                tracked={1},
            ),
            [(1, 100)],
        )

    def test_not_allowed_clears_candidates(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([100, 0, 0])
        observe(
            detector,
            universe=1,
            values=values,
            now=10.0,
            last_sent={1: 10},
            tracked={1},
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.5,
                last_sent={1: 10},
                tracked={1},
                allowed=False,
            ),
            [],
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.56,
                last_sent={1: 10},
                tracked={1},
            ),
            [],
        )


class StaleReplyGuardTests(unittest.TestCase):
    def test_late_reply_after_a_newer_write_is_not_a_candidate(self) -> None:
        detector = app.QlcEditDetector()
        observe(
            detector,
            universe=1,
            values=bytearray([100]),
            now=9.0,
            recent_sent={1: [(9.0, 100)]},
            last_sent={1: 100},
            tracked={1},
            poll_started_at=8.99,
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=bytearray([100]),
                now=10.1,
                recent_sent={1: [(9.0, 100), (10.05, 130)]},
                last_sent={1: 130},
                tracked={1},
                poll_started_at=10.02,
            ),
            [],
        )
        self.assertEqual(detector.held(10.11, 0.5), set())

    def test_write_before_request_does_not_hide_a_real_edit(self) -> None:
        detector = app.QlcEditDetector()
        observe(
            detector,
            universe=1,
            values=bytearray([100]),
            now=10.0,
            recent_sent={1: [(10.0, 100)]},
            last_sent={1: 100},
            tracked={1},
            poll_started_at=9.99,
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=bytearray([130]),
                now=10.3,
                recent_sent={1: [(10.0, 100)]},
                last_sent={1: 100},
                tracked={1},
                poll_started_at=10.25,
            ),
            [],
        )
        self.assertEqual(detector.held(10.31, 0.5), {1})
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=bytearray([130]),
                now=10.4,
                recent_sent={1: [(10.0, 100)]},
                last_sent={1: 100},
                tracked={1},
                poll_started_at=10.35,
            ),
            [(1, 130)],
        )
        self.assertEqual(detector.held(10.41, 0.5), set())


class HeldCandidateTests(unittest.TestCase):
    def test_first_poll_seeds_without_hold(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([200, 0, 0])
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.0,
                last_sent={1: 10},
                tracked={1},
            ),
            [],
        )
        self.assertEqual(detector.held(10.01, 0.5), set())
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.02,
                last_sent={1: 10},
                tracked={1},
            ),
            [],
        )
        self.assertEqual(detector.held(10.03, 0.5), {1})
        self.assertEqual(detector.held(10.6, 0.5), set())

    def test_confirmation_releases_hold(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([200, 0, 0])
        observe(
            detector,
            universe=1,
            values=values,
            now=10.0,
            last_sent={1: 10},
            tracked={1},
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.1,
                last_sent={1: 10},
                tracked={1},
            ),
            [(1, 200)],
        )
        self.assertEqual(detector.held(10.11, 0.5), set())

    def test_second_poll_too_soon_keeps_hold(self) -> None:
        detector = app.QlcEditDetector()
        values = bytearray([200, 0, 0])
        observe(
            detector,
            universe=1,
            values=values,
            now=10.0,
            last_sent={1: 10},
            tracked={1},
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=values,
                now=10.01,
                last_sent={1: 10},
                tracked={1},
            ),
            [],
        )
        self.assertEqual(detector.held(10.02, 0.5), {1})

    def test_dropped_candidate_releases_hold(self) -> None:
        detector = app.QlcEditDetector()
        observe(
            detector,
            universe=1,
            values=bytearray([200, 0, 0]),
            now=10.0,
            last_sent={1: 10},
            tracked={1},
        )
        self.assertEqual(
            observe(
                detector,
                universe=1,
                values=bytearray([10, 0, 0]),
                now=10.1,
                last_sent={1: 10},
                tracked={1},
            ),
            [],
        )
        self.assertEqual(detector.held(10.11, 0.5), set())

    def test_not_allowed_clears_hold(self) -> None:
        detector = app.QlcEditDetector()
        observe(
            detector,
            universe=1,
            values=bytearray([200, 0, 0]),
            now=10.0,
            last_sent={1: 10},
            tracked={1},
        )
        observe(
            detector,
            universe=1,
            values=bytearray([200, 0, 0]),
            now=10.1,
            last_sent={1: 10},
            tracked={1},
            allowed=False,
        )
        self.assertEqual(detector.held(10.11, 0.5), set())

    def test_is_held_matches_only_the_pending_channel(self) -> None:
        detector = app.QlcEditDetector()
        observe(
            detector,
            universe=1,
            values=bytearray([200, 0]),
            now=10.0,
            last_sent={1: 10},
            tracked={1},
        )
        observe(
            detector,
            universe=1,
            values=bytearray([200, 0]),
            now=10.01,
            last_sent={1: 10},
            tracked={1},
        )
        self.assertTrue(detector.is_held(1, 10.02, 0.5))
        self.assertFalse(detector.is_held(2, 10.02, 0.5))
        self.assertFalse(detector.is_held(1, 10.6, 0.5))

    def test_drop_held_channels_filters_engine_updates(self) -> None:
        updates = [(1, 100), (2, 50), (513, 7)]
        self.assertEqual(
            app.drop_held_channels(updates, {1, 513}),
            [(2, 50)],
        )
        self.assertEqual(app.drop_held_channels(updates, set()), updates)


class ForceGraceTests(unittest.IsolatedAsyncioTestCase):
    async def test_grace_is_set_before_force_sends_and_holds_clear(self) -> None:
        class ProbeBridge(app.QlcBridge):
            def __init__(self) -> None:
                super().__init__()
                self.seen_ignore_until: list[float] = []
                self.seen_holds: list[set[int]] = []
                self.seen_reported: list[set[int]] = []

            async def send_raw(self, message: str) -> bool:
                self.seen_ignore_until.append(self._adopt_ignore_until)
                self.seen_holds.append(self.held_channels())
                self.seen_reported.append(set(self._reported_holds))
                return True

        bridge = ProbeBridge()
        seed_at = time.monotonic()
        for offset in (0.0, 0.01):
            bridge._detector.observe(
                universe=1,
                values=bytearray([200, 0, 0]),
                overrides=None,
                now=seed_at + offset,
                recent_sent={},
                tracked={1},
                allowed=True,
                last_sent={1: 10},
            )
        self.assertEqual(bridge.held_channels(), {1})

        started = time.monotonic()
        await bridge.set_channels([(1, 0), (2, 0)], force=True)

        self.assertEqual(len(bridge.seen_ignore_until), 2)
        self.assertTrue(
            all(
                value >= started + app.ADOPT_IGNORE_SEC - 0.01
                for value in bridge.seen_ignore_until
            )
        )
        self.assertTrue(all(not held for held in bridge.seen_holds))
        self.assertTrue(all(not reported for reported in bridge.seen_reported))
        self.assertEqual(bridge.held_channels(), set())
        self.assertEqual(bridge._reported_holds, set())

    async def test_global_gate_clears_holds_in_every_universe(self) -> None:
        bridge = app.QlcBridge()
        bridge._function_status_ready = True
        now = time.monotonic()
        for offset in (0.0, 0.01):
            for universe in (1, 2):
                bridge._detector.observe(
                    universe=universe,
                    values=bytearray([200, 0, 0]),
                    overrides=None,
                    now=now + offset,
                    recent_sent={},
                    tracked={1},
                    allowed=True,
                    last_sent={1: 10},
                )
        self.assertEqual(bridge.held_channels(), {1, 513})

        saved_functions = app.state.functions
        app.state.functions = [{"id": 1, "name": "running", "active": True}]
        try:
            bridge._maybe_adopt(1, now)
        finally:
            app.state.functions = saved_functions

        self.assertEqual(bridge.held_channels(), set())
        self.assertEqual(bridge._reported_holds, set())


class MidFrameHoldTests(unittest.IsolatedAsyncioTestCase):
    async def test_set_channels_skips_a_channel_held_mid_frame(self) -> None:
        class ProbeBridge(app.QlcBridge):
            def __init__(self) -> None:
                super().__init__()
                self.sent: list[str] = []

            async def send_raw(self, message: str) -> bool:
                self.sent.append(message)
                return True

        bridge = ProbeBridge()
        started = time.monotonic()
        for offset in (0.0, 0.01):
            bridge._detector.observe(
                universe=1,
                values=bytearray([200, 0]),
                overrides=None,
                now=started + offset,
                recent_sent={},
                tracked={1},
                allowed=True,
                last_sent={1: 10},
            )
        self.assertTrue(bridge.is_held(1))
        self.assertFalse(bridge.is_held(2))

        await bridge.set_channels([(1, 50), (2, 60)])

        self.assertEqual(bridge.sent, ["CH|2|60"])
        self.assertNotIn(1, bridge.last_sent)
        self.assertEqual(bridge.last_sent.get(2), 60)


class SendDeltaTests(unittest.IsolatedAsyncioTestCase):
    class ProbeBridge(app.QlcBridge):
        def __init__(self) -> None:
            super().__init__()
            self.sent: list[str] = []

        async def send_raw(self, message: str) -> bool:
            self.sent.append(message)
            return True

    async def test_audio_channel_skips_one_level_updates(self) -> None:
        bridge = self.ProbeBridge()
        app.state.manual_channels.pop((1, 100), None)
        try:
            await bridge.set_channels([(100, 10)])
            await bridge.set_channels([(100, 11)])
            await bridge.set_channels([(100, 12)])
        finally:
            app.state.channels.pop(100, None)
        self.assertEqual(bridge.sent, ["CH|100|10", "CH|100|12"])
        self.assertEqual(bridge.last_sent[100], 12)

    async def test_manual_channel_sends_every_level(self) -> None:
        bridge = self.ProbeBridge()
        app.state.manual_channels[(1, 100)] = 10
        try:
            await bridge.set_channels([(100, 10)])
            await bridge.set_channels([(100, 11)])
        finally:
            app.state.manual_channels.pop((1, 100), None)
            app.state.channels.pop(100, None)
        self.assertEqual(bridge.sent, ["CH|100|10", "CH|100|11"])

    async def test_force_sends_one_level_update(self) -> None:
        bridge = self.ProbeBridge()
        app.state.manual_channels.pop((1, 100), None)
        try:
            await bridge.set_channels([(100, 10)])
            await bridge.set_channels([(100, 11)], force=True)
        finally:
            app.state.channels.pop(100, None)
        self.assertEqual(bridge.sent, ["CH|100|10", "CH|100|11"])


class FunctionStatusRefreshTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_blocks_adoption_and_schedules_retry(self) -> None:
        class SilentBridge(app.QlcBridge):
            async def send_raw(self, message: str) -> bool:
                return True

        bridge = SilentBridge()
        bridge.ws = object()
        original = app.state.functions
        app.state.functions = [{"id": 7, "name": "silent", "active": False}]
        try:
            await bridge.refresh_function_statuses()
        finally:
            app.state.functions = original
        self.assertFalse(bridge._function_status_ready)
        self.assertGreater(bridge._function_status_retry_at, 0.0)

    async def test_running_function_is_noted_before_adoption(self) -> None:
        class RunningBridge(app.QlcBridge):
            async def send_raw(self, message: str) -> bool:
                asyncio.get_running_loop().call_soon(
                    self._resolve_function_status, "Running"
                )
                return True

        bridge = RunningBridge()
        bridge.ws = object()
        original = app.state.functions
        app.state.functions = [{"id": 8, "name": "running", "active": False}]
        try:
            await bridge.refresh_function_statuses()
            self.assertTrue(bridge._function_status_ready)
            self.assertTrue(app.state.functions[0]["active"])
            self.assertEqual(bridge._function_status_retry_at, 0.0)
        finally:
            app.state.functions = original


class AudioResumeDetectorResetTests(unittest.TestCase):
    def test_audio_resume_clears_stale_holds_and_only_seeds(self) -> None:
        bridge = app.QlcBridge()
        original_audio = app.state.audio_enabled
        try:
            app.state.audio_enabled = False
            bridge._audio_was_enabled = False
            started = time.monotonic()
            # Seed and then start a candidate while audio is off; the read-back
            # can be stale because nothing is refreshing those channels.
            for offset in (0.0, 0.01):
                bridge._detector.observe(
                    universe=1,
                    values=bytearray([200, 0]),
                    overrides=None,
                    now=started + offset,
                    recent_sent={},
                    tracked={1},
                    allowed=True,
                    last_sent={1: 10},
                )
            self.assertEqual(bridge.held_channels(), {1})

            app.state.audio_enabled = True
            bridge.note_audio_state()

            self.assertEqual(bridge.held_channels(), set())
            # The next poll after resume must seed, not adopt the stale value.
            self.assertEqual(
                bridge._detector.observe(
                    universe=1,
                    values=bytearray([200, 0]),
                    overrides=None,
                    now=started + 0.02,
                    recent_sent={},
                    tracked={1},
                    allowed=True,
                    last_sent={1: 10},
                ),
                [],
            )
            self.assertEqual(bridge.held_channels(), set())
            self.assertEqual(
                bridge._detector.observe(
                    universe=1,
                    values=bytearray([200, 0]),
                    overrides=None,
                    now=started + 0.03,
                    recent_sent={},
                    tracked={1},
                    allowed=True,
                    last_sent={1: 10},
                ),
                [],
            )
            self.assertEqual(bridge.held_channels(), {1})
        finally:
            app.state.audio_enabled = original_audio


class AdoptionGateTests(unittest.TestCase):
    def test_edits_are_adopted_by_default(self) -> None:
        self.assertTrue(app.ADOPT_QLC_EDITS)
        self.assertTrue(app.adoption_allowed([], 255, 10.0, 0.0))

    def test_active_function_blocks_adoption(self) -> None:
        self.assertFalse(
            app.adoption_allowed([{"id": 1, "active": True}], 255, 10.0, 0.0)
        )

    def test_grand_master_below_full_blocks_adoption(self) -> None:
        self.assertFalse(app.adoption_allowed([], 254, 10.0, 0.0))
        self.assertFalse(app.adoption_allowed([], 0, 10.0, 0.0))

    def test_blackout_grace_blocks_adoption(self) -> None:
        self.assertFalse(app.adoption_allowed([], 255, 10.0, 10.5))
        self.assertTrue(app.adoption_allowed([], 255, 10.5, 10.5))
        self.assertTrue(app.adoption_allowed([], 255, 10.51, 10.5))


if __name__ == "__main__":
    unittest.main()
