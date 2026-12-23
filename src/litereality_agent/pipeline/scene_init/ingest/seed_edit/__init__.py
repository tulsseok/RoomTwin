"""seed_edit: seed object list correction between merge_for_scan and run_layout. Hooked in scene_init/flow.py behind
$LR_SEED_EDIT=1 (run.flow_hook -> run_all -> write.run_for_scan).
evidence/rank = the depth evidence computation (no model calls)."""
from .evidence import DEFAULT_PARAMS, compute, measure, pcd_a, pcd_sha256, sha256_file, source_key
from .rank import RANK_PARAMS, rank
from .run import run_all  # one entry -> seed_edits.json (called by run.flow_hook from flow.py)

__all__ = ["DEFAULT_PARAMS", "RANK_PARAMS", "compute", "measure", "pcd_a", "pcd_sha256", "rank",
           "run_all", "sha256_file", "source_key"]
