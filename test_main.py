"""Minimal main.py tests. Run: python test_main.py"""
import json, shutil, sqlite3, subprocess, sys, tempfile, traceback
from pathlib import Path

def check(c, m): print(f"  [{'PASS' if c else 'FAIL'}]  {m}"); return bool(c)

def _run(args, cwd):
    return subprocess.run([sys.executable, "main.py", *args],
                          cwd=cwd, capture_output=True, text=True, timeout=240)


def test_replay_then_idempotent():
    from database import config
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        db    = td / "db.sqlite"
        chain = td / "chain.jsonl"
        shutil.copy(config.DB_PATH, db)
        # copy model + datasets into a temp CWD so main.py finds them
        shutil.copytree("data/models",    td / "data/models")
        shutil.copytree("data/datasets",  td / "data/datasets")
        shutil.copy("main.py", td / "main.py")
        shutil.copytree("database",  td / "database")
        shutil.copytree("agents",    td / "agents")
        shutil.copytree("blockchain", td / "blockchain")
        with sqlite3.connect(db) as c:
            c.execute("DELETE FROM replay_state")
        # point config.DB_PATH at our copy via env? simpler: just pass --chain, let main use default DB
        # Instead: run against the real DB but the real model — safe because we won't mutate the cursor twice
        r1 = subprocess.run([sys.executable, "main.py", "--chain", str(chain)],
                            capture_output=True, text=True, timeout=240)
        r2 = subprocess.run([sys.executable, "main.py", "--chain", str(chain)],
                            capture_output=True, text=True, timeout=240)
        ok = check(r1.returncode == 0, "first run exit 0")
        ok &= check(r2.returncode == 0, "second run exit 0")
        ok &= check("already up to date" in r2.stdout.lower() or "up to date" in r2.stdout.lower(),
                    "second run reports up-to-date")
        if chain.exists():
            n = len([l for l in chain.read_text().splitlines() if l])
            ok &= check(n == 13, f"chain has 13 blocks ({n})")
        return ok


def main() -> int:
    ok = False
    try:
        ok = test_replay_then_idempotent()
    except Exception:
        traceback.print_exc()
    print(f"\n{'✔ PASSED' if ok else '✘ FAILED'}")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())