"""Control the event count independently of the values returned by the device."""
from tkb import harness


def test_blocks_preserve_input_order(monkeypatch):
    widths = []

    def trace(call, count, profiler):
        widths.append(count)
        return [0.5] * count, [call(i) for i in range(count)]

    monkeypatch.setattr(harness, "device_ms", trace)
    times, values = harness.trace_blocks(lambda i: i % 4, 7, None, 3)
    assert widths == [3, 3, 1]
    assert values == [0, 1, 2, 3, 0, 1, 2]
    assert times == [0.5] * 7


def test_incomplete_trace_keeps_outputs(monkeypatch):
    def trace(call, count, profiler):
        value = call(0)
        return (None if value == 1 else [1.0]), [value]

    monkeypatch.setattr(harness, "device_ms", trace)
    assert harness.trace_blocks(int, 3, None, 1) == (None, [0, 1, 2])
