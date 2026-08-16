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

`configs/mat_geometry.toml` is the exception to "one file per script": it is a generated,
committed artifact describing where the mat's ArUco markers sit, written by the mat generator
and read by the detector so the two cannot disagree.

## The mat

```bash
uv run python mtg_cube_draft/offline/generate_mat.py   # or just press Run in the IDE
```

Writes `data/mat/draft_mat.pdf` (the thing to print), a preview PNG next to it, and
regenerates `configs/mat_geometry.toml`.

**Print the PDF at 100% scale, not "fit to page", then measure the 100 mm calibration bar on
the left edge with a ruler.** Every millimetre the robot later reports is derived from the
printed marker size, so a silently rescaled print is a constant error in everything
downstream with nothing to reveal it.

## The cube list

The cube is the [MTGO Vintage Cube](https://cubecobra.com/cube/list/modovintage). Save an
export into `data/cube/`, then:

```bash
uv run python mtg_cube_draft/offline/ingest_cube_list.py   # or just press Run in the IDE
```

Writes `data/cube/cube_cards.json`, the normalized card list every later step reads. The
JSON export (`https://cubecobra.com/cube/api/cubeJSON/modovintage`) is preferred over the CSV
because it carries a Scryfall oracle id per card, so nothing has to be looked up by name.

**That list rotates.** 123 of its 540 cards changed between December 2024 and August 2026, so
refresh the export and rebuild the hash database before a draft.

## Development

```bash
uv sync --all-extras     # runtime + offline dependencies
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
uv run vermin mtg_cube_draft   # hard check that robot-bound code is Python 3.8 safe
```

`ruff` defaults to a `py38` target repo-wide; `mtg_cube_draft/offline/ruff.toml` and
`tests/ruff.toml` lift it to `py312` for the two PC-only halves. Ruff's target guides its
rules but does not reject newer syntax, which is why `vermin` is the actual gate. See
[docs/DESIGN.md section 11](docs/DESIGN.md#11-tooling-and-python-versions).

## Related repos

- [`yahboom_rdk_x3_robot`](https://github.com/marco-conciatori-public/yahboom_rdk_x3_robot) - the robot application (RDK X3)
- [`voice_robot_interaction`](https://github.com/marco-conciatori-public/voice_robot_interaction) - the Jetson Nano side
- `robot_link` - the shared wire protocol between the two boards
