"""seed_edit audit core. CPU only, no model calls.

Off by default (LR_AUDIT=0/shadow/1); importing this package changes no pipeline behaviour.
  blocks.py      per-block evidence cache (free / occupied counts per query point, additive over blocks)
  candidates.py  candidate set H: P, U, L, background, S (VLM-free depth cuts); N / X need evidence E
  select.py      exact set-partition solve (scipy.optimize.milp / HiGHS), brute force (tests), refit
  cpss.py        complementary-pairs stability selection over the 126 block pairs
  vsource.py     candidate source V (boxes proposed outside the audit)
"""
