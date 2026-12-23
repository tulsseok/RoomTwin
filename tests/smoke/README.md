# Smoke test

    bash tests/smoke/smoke.sh <phone video> <new output folder>

Cuts 8 seconds from your video and runs every stage once, from the video to a MuJoCo room and short clips. The model answers are stand-ins:
`codex` and `claude` are replaced by stubs that fail, API keys are removed from the environment, and the script ends with an error if a stage tried to
call them. Fill in `config.env` first (`python3 video/run_video.py --check`).

What a pass means: each stage starts, reads the files of the stage before and writes the files of the next one.
What it does not mean: anything about quality. Object names come from box sizes, objects are small tables, the physics settle is cut to 1 s, and four
plain walls are added when the short clip shows no closed room.

Not covered: real Codex answers, the image API, TRELLIS meshes, small props, the final judge, a second harness round, and the full-length videos.

| file | use |
|---|---|
| `smoke.sh` | the test |
| `mkclip.sh` | short, thinned clip without metadata (a phone video can hold your location) |
| `add_walls.py` | test walls for a clip without a closed outline |
| `mock_c5b.py`, `standin_g_smoke.py` | stand-in answers of stage 1 |
| `smoke_harness.py` | the harness loop with stand-in agent answers |
| `visuals_smoke.sh` | the scripts of the visuals step with 4 frames |
