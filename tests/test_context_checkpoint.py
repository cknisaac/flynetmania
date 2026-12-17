import io
import json
import subprocess
import sys
from tools.context_checkpoint import main, snapshot


def test_local_note_keeps_unsaved_paths_without_copying_their_contents(tmp_path):
    def git(*args):
        return subprocess.check_output(["git","-C",str(tmp_path),*args])
    git("init","-q")
    (tmp_path/"PROJECT_STATE.md").write_text("What to avoid\nKeep earlier runs.")
    git("add","PROJECT_STATE.md")
    git("-c","user.name=Test","-c","user.email=local@example.invalid","commit","-qm","initial")
    (tmp_path/"partial.log").write_text("sensitive contents")
    first=snapshot(tmp_path)
    assert first!=snapshot(tmp_path)
    note=first.read_text(encoding="utf-8")
    assert "partial.log" in note and "sensitive contents" not in note
    assert "Keep earlier runs" in note
    assert git("diff","--cached")==b""


def test_manual_compaction_does_not_request_a_new_chat(monkeypatch,capsys):
    msg={"hook_event_name":"PreCompact","trigger":"manual"}
    monkeypatch.setattr(sys,"stdin",io.StringIO(json.dumps(msg)))
    main()
    assert capsys.readouterr().out==""
