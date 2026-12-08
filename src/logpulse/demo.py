"""Early-warning demo: replay past alarms in time order and ask the agents about each one.

    python -m logpulse.demo                          # full BGL (needs bgl_events.parquet)
    python -m logpulse.demo --data bgl_sample        # the 2k-line sample; numbers are illustrative only
    python -m logpulse.demo --data bgl_sample --rebuild --llm --limit 5

For every alarm the Detective raised, the Retrieve agent looks only at incidents whose outcome was
already known at that moment, the Advise agent explains, and the Skeptic checks the claims. What
really happened (from the labels) is printed only after the warning, as the check.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

LEVEL_MARK = {"High": "!!!", "Medium": "!! ", "Low": "   ", "Unknown": " ? "}


def rebuild(data: str) -> None:
    """Incident history (outcomes) and the vector database for `data`."""
    env = os.environ | {"LOGPULSE_DATA": data}
    for module in ("logpulse.eval.outcomes", "logpulse.advise.store"):
        subprocess.run([sys.executable, "-m", module], env=env, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="bgl", help="bgl or bgl_sample")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the incident history and vector database first")
    ap.add_argument("--llm", action="store_true", help="let Claude write the explanation (needs an API key or `ant auth login`)")
    ap.add_argument("--limit", type=int, help="replay only the first N alarms")
    ap.add_argument("--verbose", action="store_true", help="print every verified claim")
    a = ap.parse_args()
    os.environ["LOGPULSE_DATA"] = a.data      # read when the store module is imported
    if a.rebuild:
        rebuild(a.data)

    import pandas as pd

    from logpulse.advise import store
    from logpulse.advise.agent import ask

    history = store.load_history()
    order = sorted(history, key=lambda i: history[i]["incident"]["first_signal_at"])[:a.limit]
    print(f"Replaying {len(order)} alarms from {a.data}" + (" (2k sample: illustrative, not a result)" if "sample" in a.data else ""))
    print("Risk uses only incidents whose outcome was known at the time of each alarm.\n")

    rows = []
    for iid in order:
        rec = history[iid]
        inc = rec["incident"]
        r = ask(iid, use_llm=a.llm)
        risk = r["risk"] or {"level": "Unknown"}
        level = risk["level"]
        print(f"{LEVEL_MARK[level]} {inc['first_signal_at'][:16].replace('T', ' ')}  {iid}  {inc['first_component']:<8} "
              f"{','.join(inc['detectors_fired'])}")
        if level == "Unknown":
            print(f"      risk unknown: {risk.get('reason', 'no similar past incidents')}")
        else:
            print(f"      risk {level}: P(already failing) {risk['p_already_failing']:.2f}, "
                  f"P(failure within the hour) {risk['p_failure_within_hour']:.2f} "
                  f"(usual: {risk['usual_already_failing']:.2f} / {risk['usual_failure_within_hour']:.2f}), "
                  f"from {risk['similar']} similar of {risk['past_incidents']} past incidents")
        past = [c for c in r["verified_claims"] if c["kind"] == "past"]
        steps = [c for c in r["verified_claims"] if c["kind"] in ("next_step", "possible_cause")]
        for c in (r["verified_claims"] if a.verbose else past[:1] + steps[:1]):
            print(f"      - {c['text'][:160]}")
        n_ok, n_all = len(r["verified_claims"]), len(r["claims"])
        lead = f", failure {rec['minutes_to_failure']} min later" if rec["minutes_to_failure"] is not None else ""
        print(f"      claims verified {n_ok}/{n_all} ({r['written_by'][:40]}) | actually: {rec['outcome']}{lead}\n")
        rows.append({"risk": level, "actual outcome": rec["outcome"]})

    d = pd.DataFrame(rows)
    print("Warning level vs what actually happened:")
    print(pd.crosstab(d["risk"], d["actual outcome"]).to_string())


if __name__ == "__main__":
    main()
