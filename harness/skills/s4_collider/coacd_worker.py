"""Child process of collider.decompose: coacd_worker.py IN.npz OUT.npz MAX_PARTS  (own interpreter, so a timeout can
end it and the caller's __main__ is never re-run)."""
import sys

import numpy as np

if __name__ == "__main__":
    import coacd
    d = np.load(sys.argv[1])
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(d["V"], d["F"]), threshold=0.05, max_convex_hull=int(sys.argv[3]), seed=0)
    np.savez(sys.argv[2], **{f"p{i}": np.asarray(p[0], float) for i, p in enumerate(parts)})
