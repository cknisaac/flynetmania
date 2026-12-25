"""Save a local recovery note before automatic compaction. No transcript access."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


def snapshot(root):
    def git(*args):
        return subprocess.run(["git","--no-optional-locks","-C",str(root),*args],
                              check=True,capture_output=True,timeout=5).stdout.decode("utf-8","replace").strip()

    state=(root/"PROJECT_STATE.md").read_text(encoding="utf-8")
    header=state.split("## Research direction",1)[0][:8500]
    now=datetime.now(timezone.utc)
    note=f"""# Local context recovery · {now.isoformat()}

Read AGENTS.md and the current PROJECT_STATE.md. Check for newer work on GitHub.
Use research/CONTINUITY.md to prepare a fresh chat. Check for an existing successor first.

## Checkout at compaction

```text
{git("status","-sb","--untracked-files=normal")}
{git("log","-5","--format=%h %s")}
```

## What to avoid

Do not repeat finished trials, tune to closed tests, overwrite recordings, or start a second
worker. Recheck live processes and job handles. Git status does not establish liveness.

## Last saved project notes (may predate this interruption)

{header}
"""
    folder=root/".cache"/"handoffs"
    if folder.resolve()!=root.resolve()/".cache"/"handoffs":
        raise ValueError("Recovery folder must stay inside the project")
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(now.strftime("%Y%m%dT%H%M%SZ-")+uuid4().hex[:8]+".md")
    with path.open("x",encoding="utf-8") as f:
        f.write(note)
    return path


def main():
    event=json.load(sys.stdin)
    if event.get("hook_event_name")!="PreCompact" or event.get("trigger")!="auto":
        return
    root=Path(__file__).resolve().parents[1]
    if not Path.cwd().resolve().is_relative_to(root):
        return
    try:
        path=snapshot(root)
        status=f"FlyNet - Mania recovery note saved at {path.relative_to(root)}. See research/CONTINUITY.md."
    except (OSError,ValueError,subprocess.SubprocessError) as e:
        status=f"Local recovery note unavailable ({type(e).__name__}). Read PROJECT_STATE.md on recovery."
    print(json.dumps({"continue":True,"systemMessage":status}))


if __name__=="__main__":
    main()
