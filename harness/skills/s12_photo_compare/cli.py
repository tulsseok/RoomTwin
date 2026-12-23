"""CLI of S12 (code layer): <python with numpy + PIL> harness/skills/s12_photo_compare/cli.py <request.json> <work_dir>
request.json = the "compare" request of skill.py."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skill  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(skill.run(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2]), indent=1))
