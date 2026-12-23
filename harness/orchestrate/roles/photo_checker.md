# Role: photo checker (outside the builder)

The photo check is NOT a role-agent call of this harness: it is the separate tool tools/visual_judge.py
(Codex, its own prompt inside the tool; raw prompts are saved in <judge dir>/raw/prompt_gNN.txt).
Judging the scene after every small step tells little; it is judged when the whole room stands. So:
- inside the run: no verdict per round, and no call of the judge tool; the role agents look at photo | render pair sheets
  at other frames than the judge's.
- after the run ends: one whole-room check on the 30 judge frames (launcher post step).
This file is kept in the run dir so that every role has its file; no call uses it as a prompt.
