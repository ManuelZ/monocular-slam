import time
from collections import defaultdict
from contextlib import AbstractContextManager, nullcontext

# Name under which callers record the time of a whole frame. It spans the other
# operations, so it is left out of the TOTAL row to avoid counting time twice.
FRAME_TOTAL = "frame_total"


class PerformanceMonitor:
    """Tracks execution times of named operations and prints periodic summaries."""

    def __init__(self, report_interval: int = 50, enabled: bool = True):
        """
        Args:
            report_interval: Print a summary every N calls to report().
            enabled: When False, timing, recording and reporting do nothing, so the
                instrumentation can stay in the code at almost no cost.
        """
        self.report_interval = report_interval
        self.enabled = enabled
        self._timings: dict[str, list[float]] = defaultdict(list)
        self._call_count = 0
        self._frame_times: list[float] = []
        self._extras: dict[str, object] = {}

    def time(self, name: str) -> AbstractContextManager:
        """Return a context manager that records elapsed time for `name` (a no-op when disabled)."""
        return _Timer(self, name) if self.enabled else nullcontext()

    def record(self, name: str, elapsed: float):
        """Store one elapsed time in seconds for `name` (ignored when disabled)."""
        if self.enabled:
            self._timings[name].append(elapsed)

    def report(self):
        """Increment call counter and print summary at intervals."""
        if not self.enabled:
            return

        self._call_count += 1
        if self._call_count % self.report_interval != 0:
            return

        frame = self._call_count
        print(f"\n{'=' * 70}")
        print(f" PERF REPORT  |  frame {frame}  |  last {self.report_interval} calls")
        print(f"{'=' * 70}")
        print(
            f" {'Operation':<30} {'avg ms':>8} {'max ms':>8} {'calls':>6}  {'total ms':>9}"
        )
        print(f" {'-' * 30} {'-' * 8} {'-' * 8} {'-' * 6}  {'-' * 9}")

        total_frame_time = 0.0
        for name, times in self._timings.items():
            recent = times[-self.report_interval :]
            avg = sum(recent) / len(recent) * 1000
            mx = max(recent) * 1000
            total = sum(recent) * 1000
            if name != FRAME_TOTAL:
                total_frame_time += total
            print(f" {name:<30} {avg:8.2f} {mx:8.2f} {len(recent):6d}  {total:9.1f}")

        print(f" {'-' * 30} {'-' * 8} {'-' * 8} {'-' * 6}  {'-' * 9}")
        print(f" {'TOTAL':<30} {'':>8} {'':>8} {'':>6}  {total_frame_time:9.1f}")

        # Scene geometry count
        print(f"\n Trajectory pts: {len(self._extras.get('trajectory_pts', []))}")
        if "scene_geometries" in self._extras:
            print(f" Scene geometries: {self._extras['scene_geometries']}")
        print(f"{'=' * 70}\n")

    def set_extra(self, key: str, value):
        """Store extra info (e.g., geometry counts) for reporting."""
        self._extras[key] = value

    def final_report(self, label: str = ""):
        """Print a comprehensive summary of all recorded timings across the entire run."""
        if not self.enabled:
            return

        if not self._timings:
            print(f"\n[{label}] No performance data recorded.")
            return

        total_calls = self._call_count
        print(f"\n{'#' * 70}")
        print(
            f" FINAL PERF REPORT{f' ({label})' if label else ''}  |  {total_calls} total frames"
        )
        print(f"{'#' * 70}")
        print(
            f" {'Operation':<30} {'avg ms':>8} {'max ms':>8} {'min ms':>8} {'calls':>6}"
        )
        print(f" {'-' * 30} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 6}")

        for name, times in self._timings.items():
            if not times:
                continue
            avg = sum(times) / len(times) * 1000
            mx = max(times) * 1000
            mn = min(times) * 1000
            print(f" {name:<30} {avg:8.2f} {mx:8.2f} {mn:8.2f} {len(times):6d}")

        print(f" {'-' * 30} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 6}")

        # Show trend: compare first 50 vs last 50 frames for each operation
        print(f"\n {'TREND (first 50 vs last 50)':}")
        print(f" {'Operation':<30} {'early ms':>9} {'late ms':>9} {'change':>9}")
        print(f" {'-' * 30} {'-' * 9} {'-' * 9} {'-' * 9}")
        for name, times in self._timings.items():
            if len(times) < 100:
                continue
            early = sum(times[:50]) / 50 * 1000
            late = sum(times[-50:]) / 50 * 1000
            change_pct = ((late - early) / early * 100) if early > 0 else 0
            arrow = "+" if change_pct > 0 else ""
            print(f" {name:<30} {early:9.2f} {late:9.2f} {arrow}{change_pct:8.1f}%")

        # Extras
        if self._extras:
            print()
            for k, v in self._extras.items():
                if hasattr(v, "__len__"):
                    print(f" {k}: {len(v)}")
                else:
                    print(f" {k}: {v}")

        print(f"{'#' * 70}\n")


class _Timer:
    """Context manager that records elapsed time into a PerformanceMonitor."""

    def __init__(self, monitor: PerformanceMonitor, name: str):
        self._monitor = monitor
        self._name = name

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        elapsed = time.perf_counter() - self._start
        self._monitor.record(self._name, elapsed)
        return False
