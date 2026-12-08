"""Message type -> suggested check. Written by hand, not by a hardware expert."""
from __future__ import annotations

import re

BGL_RULES = [
    (r"uncorrectable|machine check|parity error|data tlb|data storage interrupt|data address",
     "Memory or processor fault", "Drain jobs from the affected nodes and run hardware diagnostics before using them again."),
    (r"correctable|\becc\b|ddr|edram|symbol",
     "Corrected memory errors", "Watch whether the corrected-error count keeps rising on the same card; plan a swap if it does."),
    (r"torus|tree (receiver|network)|link|ethernet|midplaneswitch|\bido",
     "Network or link problem", "Check the link cards and cabling of the affected midplanes."),
    (r"ciod|socket|stream|connection|login",
     "I/O node connection problem", "Check the I/O nodes and the control daemon (ciod), then restart the affected connection."),
    (r"lustre|nfs|mount|file system|no such file|read-only|directory",
     "File system problem", "Check that the shared file system is mounted and reachable from the I/O nodes."),
    (r"power|voltage|\bfans?\b|temperature|cooling|coolant|thermal|overheat|node card|service card",
     "Power, cooling or card problem", "Check power, fans and card status in the affected rack."),
    (r"kernel (panic|terminated)|rts", "Kernel stopped", "Collect the core files and restart the partition."),
]
GENERAL_RULES = [
    (r"VM start is stuck", "VM start is stuck", "Check the compute host: hypervisor, disk speed and image storage. Rebuild or move the VM if it does not start."),
    (r"log lines from a service almost stopped", "Log lines from a service almost stopped", "Check that the service is running and reachable, then the services it depends on."),
    (r"validating token|identity (server|service)|keystone", "Token or identity server error", "Check the identity service (Keystone) and the network path to it."),
    (r"cpu", "High CPU", "Find the process using the most CPU, then move load to another instance or scale out."),
    (r"memory|heap|out of memory|\boom\b", "Memory running out", "Check for a memory leak, and restart the service in a controlled way before it is killed."),
    (r"disk|no space|storage", "Disk problem", "Free or add disk space, and check log rotation."),
    (r"connection pool|too many connections|database|\bdb\b|query", "Database connection problem", "Check slow queries and the connection pool size."),
    (r"time[d ]?-?out|latency|response.?time|slow", "Slow responses", "Check the service being called and its load before raising any timeout."),
    (r"temperature|overheat|thermal|\bfans?\b", "Overheating", "Check cooling and airflow, and reduce load on the machine."),
    (r"refused|unreachable|network|socket", "Network problem", "Check that the target service is running and reachable."),
    (r"auth|login|permission|denied", "Access problem", "Check credentials and permissions, including recent changes."),
]


def suggest(texts: list[str], bgl: bool, limit: int = 3) -> list[dict]:
    """The first matching rule for each text, with the text that triggered it."""
    found: dict[str, dict] = {}
    for t in texts:
        for pattern, problem, action in BGL_RULES if bgl else GENERAL_RULES:
            if re.search(pattern, t, re.I):
                found.setdefault(problem, {"problem": problem, "action": action, "because": t[:160]})
                break
    return list(found.values())[:limit]
