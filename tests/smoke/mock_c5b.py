"""mock_c5b.py <evidence dir (vlm28/evidence)> <out dir> - stand-in c5b answers for ANY scene (0 calls): every closed question = "unknown"
(the chain's own meaning: keep the current state). Written in the format s14_ask_vlm.py writes (answers.json)."""
import json, sys
from pathlib import Path
idx = json.loads((Path(sys.argv[1]) / "evidence_index.json").read_text()); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
a = {i: {"id": i, "answer": "unknown", "reason": "smoke stand-in, no photo was read", "_batch": b, "_attempt": 1} for b, ids in idx["batches"].items() for i in ids}
(out / "answers.json").write_text(json.dumps(a, indent=1)); print(len(a), "stand-in answers")
