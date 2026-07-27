# mtg_cube_draft

Card recognition and pick logic that let the Yahboom RDK X3 robot act as a
player in a Magic: the Gathering **Cube** draft.

Humans lay a pack face-up on a mat and press a button. The robot recognises
every card, picks one using its pool as context, and announces the pick out
loud. Humans move the physical cards; the robot never touches one.

Recognition is contour detection plus perceptual hashing against a database
built from the cube's own card images. No neural network, no retraining when the
cube list changes.

This repo is deliberately **robot-agnostic**: it is a pure Python plus OpenCV
library, developed and tested on a PC, and consumed by the robot repos as a git
submodule.

- [docs/DESIGN.md](docs/DESIGN.md) - architecture and the reasoning behind it
- [docs/PLAN.md](docs/PLAN.md) - phased plan and current status

## Layout

| Path | Runs on | Contents |
|---|---|---|
| `mtg_cube_draft/offline/` | development PC only | Scryfall download, hash database construction, mat generation, test harness, accuracy reports |
| `mtg_cube_draft/runtime/` | the robot | detection, matching, draft state, pick engine. Lean dependencies, Python 3.8 syntax |
| `mtg_cube_draft/paths.py`, `config.py` | both | project-root path anchoring and TOML config loading, so they follow the stricter runtime rules |
| `configs/` | both | TOML configuration, one file per script, with a usable default for every parameter |

## Development

```bash
uv sync --all-extras     # add --native-tls behind a TLS-inspecting network
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
uv run vermin mtg_cube_draft   # hard check that robot-bound code is Python 3.8 safe
```

`ruff` defaults to a `py38` target repo-wide; `mtg_cube_draft/offline/ruff.toml` lifts it
to `py312` for the PC-only half. Ruff's target guides its rules but does not reject newer
syntax, which is why `vermin` is the actual gate. See
[docs/DESIGN.md section 11](docs/DESIGN.md#11-tooling-and-python-versions).

## Related repos

- [`yahboom_rdk_x3_robot`](https://github.com/marco-conciatori-public/yahboom_rdk_x3_robot) - the robot application (RDK X3)
- [`voice_robot_interaction`](https://github.com/marco-conciatori-public/voice_robot_interaction) - the Jetson Nano side
- `robot_link` - the shared wire protocol between the two boards
