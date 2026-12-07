"""Message type -> suggested check. Written by hand from the BGL message texts, not by a hardware expert."""
from __future__ import annotations

import re

RULES = [
    (r"uncorrectable|machine check|parity error|data tlb|data storage interrupt|data address",
     "Memory or processor fault", "Drain jobs from the affected nodes and run hardware diagnostics before using them again."),
    (r"correctable|\becc\b|ddr|edram|symbol",
     "Corrected memory errors", "Watch whether the corrected-error count keeps rising on the same card; plan a swap if it does."),
    (r"torus|tree (receiver|network)|link|ethernet|midplaneswitch|\bido\b",
     "Network or link problem", "Check the link cards and cabling of the affected midplanes."),
    (r"ciod|socket|stream|connection|login",
     "I/O node connection problem", "Check the I/O nodes and the control daemon (ciod), then restart the affected connection."),
    (r"lustre|nfs|mount|file system|no such file|read-only|directory",
     "File system problem", "Check that the shared file system is mounted and reachable from the I/O nodes."),
    (r"power|voltage|fan|temperature|node card|service card",
     "Power, cooling or card problem", "Check power, fans and card status in the affected rack."),
    (r"kernel (panic|terminated)|rts", "Kernel stopped", "Collect the core files and restart the partition."),
]


def suggest(incident: dict, limit: int = 3) -> list[dict]:
    """The first matching rule for each sample line, with the line that triggered it."""
    found = {}
    for i, s in enumerate(incident["sample_lines"], 1):
        for pattern, problem, action in RULES:
            if re.search(pattern, s["text"], re.I):
                found.setdefault(problem, {"problem": problem, "action": action, "because": f"L{i}"})
                break
    return list(found.values())[:limit]
