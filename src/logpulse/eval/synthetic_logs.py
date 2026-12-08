"""Made-up logs for demonstrations. They are not evidence of accuracy.

    python -m logpulse.eval.synthetic_logs       # writes data/samples/demo/4_* to 7_*

4 and 5 are in BGL format and start right after the real data ends (4 Jan 2006, 16:05 UTC). The failure story uses messages
that occur nowhere in BGL: a cooling pump weakens, nodes slow down, then shut down.

6 and 7 are the same web shop log with CPU, memory and response time. On web-01 the CPU climbs slowly;
web-02 has one harmless spike. 6 stops before the CPU reaches 80%, 7 goes on until web-01 fails.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

from logpulse.parse.pipeline import SAMPLES

START = datetime(2006, 1, 4, 16, 5, tzinfo=timezone.utc)
NORMAL = [
    "instruction cache parity error corrected",
    "1 ddr error(s) detected and corrected on rank 0, symbol {a} over {b} seconds",
    "total of 1 ddr error(s) detected and corrected over {b} seconds",
    "1 tree receiver 2 in re-synch state event(s) (dcr 0x019a) detected over {b} seconds",
    "1 torus receiver x+ input pipe error(s) (dcr 0x02ec) detected and corrected over {b} seconds",
]
# (first minute, last minute, lines, midplanes, level, message)
STORY = [
    (20, 25, 3, ["R12-M0"], "WARNING", "coolant pump speed dropping, now {p} percent of target"),
    (25, 30, 6, ["R12-M0"], "WARNING", "coolant outlet temperature rising, sensor reads {t} celsius"),
    (35, 40, 25, ["R12-M0", "R12-M1"], "ERROR", "processor clock throttled because chip temperature is {t} celsius"),
    (45, 50, 60, ["R12-M0", "R12-M1", "R13-M0"], "FATAL", "emergency thermal shutdown of compute chip at {h} celsius"),
    (46, 50, 20, ["R12-M0", "R12-M1", "R13-M0"], "FATAL", "job aborted after losing contact with overheated node"),
]


def line(rng: random.Random, minute: float, midplane: str, level: str, message: str) -> tuple[datetime, str]:
    t = START + timedelta(minutes=minute)
    local = t - timedelta(hours=8)                    # BGL writes US Pacific time
    node = f"{midplane}-N{rng.choice('0123456789ABCDEF')}-C:J{rng.randint(2, 17):02d}-U{rng.choice(['01', '11'])}"
    text = message.format(a=rng.randint(0, 35), b=rng.randint(400, 30000), p=rng.randint(55, 75), t=rng.randint(71, 88), h=rng.randint(96, 108))
    return t, (f"- {int(t.timestamp())} {local:%Y.%m.%d} {node} {local:%Y-%m-%d-%H.%M.%S.%f} {node} RAS KERNEL {level} {text}")


def make(story: list, seed: int) -> str:
    rng = random.Random(seed)
    rows = [line(rng, rng.uniform(0, 55), f"R{rng.randint(0, 7)}{rng.randint(0, 7)}-M{rng.randint(0, 1)}", "INFO", rng.choice(NORMAL)) for _ in range(60)]
    rows.append(line(rng, 0.1, "R24-M0", "INFO", NORMAL[0]))
    for a, b, n, midplanes, level, message in story:
        rows += [line(rng, rng.uniform(a, b - 0.05), rng.choice(midplanes), level, message) for _ in range(n)]
    return "\n".join(text for _, text in sorted(rows)) + "\n"


def server(minutes: int, seed: int = 3) -> str:
    rng, t0, out = random.Random(seed), datetime(2026, 12, 7, 9, 0), []
    say = lambda m, level, host, text: out.append((m, f"{t0 + timedelta(minutes=m):%Y-%m-%d %H:%M:%S} {level} [{host}] {text}"))
    for m in range(150):
        climb = max(0, m - 70) * 0.65                    # about 80% at minute 125
        for k, (host, cpu, mem) in enumerate((("web-01", 44 + climb, 58 + climb / 4), ("web-02", 46, 60), ("db-01", 35, 70))):
            cpu += rng.gauss(0, 1.5) + (30 if host == "web-02" and m == 40 else 0)
            slow = 120 + max(0, cpu - 60) * 14 + rng.gauss(0, 8)
            say(m + 0.1 * k, "INFO", host, f"health cpu={min(cpu, 99):.1f}% memory={mem + rng.gauss(0, 0.6):.1f}% response_time={slow:.0f}ms")
        for _ in range(rng.randint(1, 3)):
            say(m + rng.uniform(0.3, 0.95), "INFO", rng.choice(["web-01", "web-02"]), f"order {rng.randint(10000, 99999)} completed")
        if m >= 112 and m % 4 == 0:
            say(m + 0.5, "WARNING", "web-01", f"worker queue growing, {20 + (m - 112) * 6} requests waiting")
        if m >= 134:
            for _ in range(rng.randint(2, 5)):
                say(m + rng.uniform(0.3, 0.95), "ERROR", "web-01", f"request timed out after {rng.randint(5000, 9000)} ms")
        if m == 147:
            say(m + 0.96, "CRITICAL", "web-01", "service stopped responding, health check failed")
    return "\n".join(x for m, x in sorted(out) if m < minutes) + "\n"


def main():
    out = SAMPLES / "demo"
    out.mkdir(parents=True, exist_ok=True)
    for name, story in (("4_synthetic_cooling_failure", STORY), ("5_synthetic_normal", [])):
        text = make(story, seed=7)
        (out / f"{name}.log").write_text(text, encoding="utf-8")
        print(name, text.count("\n"), "lines")
    for name, minutes in (("6_synthetic_server_cpu_rising", 117), ("7_synthetic_server_cpu_failure", 150)):
        (out / f"{name}.log").write_text(server(minutes), encoding="utf-8")
        print(name, minutes, "minutes")


if __name__ == "__main__":
    main()
