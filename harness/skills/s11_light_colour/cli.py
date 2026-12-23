"""CLI: <MuJoCo python> cli.py REQUEST.json WORK_DIR
REQUEST.json = the request dict of skill.run (ops in SKILL.md). Prints the result dict as one JSON object."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skill  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(json.dumps(skill.run(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])))
