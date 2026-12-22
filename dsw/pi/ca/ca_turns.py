"""Pi-side only: public observations. Never loads a private task or scores."""

import json
import os
import shutil
from pathlib import Path


class Recorder:
    def __init__(self, work):
        self.work = Path(work)
        self.out = self.work.parent / "ca"
        self.out.mkdir(mode=0o700)
        self.k, self.limit = map(int, os.environ["PI_CA_TURNS"].split(","))
        self.edits = 0
        self.rows = []

    def action(self, name, status):
        if name in {"create", "merge", "delete"} and status == "ok":
            self.edits += 1

    def turn(self, message):
        n = message["step"]
        assert n == len(self.rows) + 1
        probe = n % self.k == 0 and n // self.k <= self.limit and message["reason"] == "completed"
        self.rows.append(
            dict(
                turn_idx=n,
                writes=self.edits,
                compact_after=False,
                probe=probe,
                reason=message["reason"],
                output_tokens=message["usage"].get("output"),
            )
        )
        if probe:
            snap = self.out / f"probe-{n}"
            snap.mkdir(mode=0o700)
            shutil.copyfile(self.work / "state.json", snap / "state.json")

    def finish(self, info):
        assert len(self.rows) == info["steps"]
        assert info["compactions"] == sum(x["compact_after"] for x in self.rows)
        assert not self.rows[-1]["probe"]
        (self.out / "turns.json").write_text(json.dumps(self.rows))
