"""Write the list of routine OpenStack messages that ships with the repo.

    python -m logpulse.eval.openstack_known      # writes src/logpulse/parse/openstack_known.json

Source: one fault-free run (16 May 2017), with numbers, IDs and paths masked. Choosing a run because it
is fault-free uses the dataset's answers, so this lives in eval/. The list describes normal operation; it
is not an earlier history, as the run with failures was recorded two days before. The run ends with two
"503" login errors, so those count as routine here.
"""
from __future__ import annotations

import json

from logpulse.parse import openstack
from logpulse.parse.anylog import OPENSTACK_KNOWN
from logpulse.parse.pipeline import RAW
from logpulse.parse.templates import mask, normalise


def main():
    with open(RAW / "openstack/openstack_normal1.log", encoding="utf-8", errors="replace", newline="\n") as fh:
        parsed = [openstack.parse_line(x.rstrip("\r\n")) for x in fh if x.strip()]
    known = sorted({mask(normalise(p[0]["message"])) for p in parsed if p})      # traceback lines too: a log can start in the middle of one
    OPENSTACK_KNOWN.write_text(json.dumps(known, indent=1) + "\n", encoding="utf-8")
    print(f"{len(known)} routine messages written to {OPENSTACK_KNOWN}")


if __name__ == "__main__":
    main()
