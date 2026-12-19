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
| `mtg_cube_draft/runtime/` | the robot (the Jetson) | detection, matching, draft state, pick engine. Lean dependencies: OpenCV and numpy |
| `mtg_cube_draft/paths.py`, `config.py` | both | project-root path anchoring and TOML config loading, so they keep to the runtime's dependencies |
| `configs/` | both | TOML configuration, one file per script, with a usable default for every parameter |

`configs/mat_geometry.toml` is the exception to "one file per script": it is a generated,
committed artifact describing where the mat's ArUco markers sit, written by the mat generator
and read by the detector so the two cannot disagree. `configs/pick_order.csv` is the other
one, the table the pick engine drafts by ([configs/README.md](configs/README.md)).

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

## The card database

The cube is the [MTGO Vintage Cube](https://cubecobra.com/cube/list/modovintage). Five
scripts turn it into what the robot reads, in this order:

```bash
uv run python mtg_cube_draft/offline/fetch_cube_list.py      # download the export from CubeCobra
uv run python mtg_cube_draft/offline/ingest_cube_list.py     # normalize it into cube_cards.json
uv run python mtg_cube_draft/offline/fetch_card_images.py    # every art of every card, from Scryfall
uv run python mtg_cube_draft/offline/build_hash_database.py  # hash them into the lookup table
uv run python mtg_cube_draft/offline/build_pick_order.py     # rate every card for the picks
```

| Writes | What it is |
|---|---|
| `data/cube/modovintage.json` | the raw CubeCobra export, plus a `.fetch.json` record of URL, time and digest |
| `data/cube/cube_cards.json` | the normalized card list, one entry per cube card with its Scryfall ids |
| `data/card_images/` | one image per art, named by Scryfall id |
| `data/cube/card_images.json` | the catalogue: every image with the card it belongs to |
| `data/cube/hash_database.npz` | the 256-bit pHash of every image, with the card it belongs to |
| `configs/pick_order.csv` | every card's rating and colour identity, best first: what the robot picks by. Committed, unlike the rest |

The JSON export is preferred over the CSV because it carries a Scryfall oracle id per card, so
nothing is ever looked up by name.

**The first image fetch takes a few minutes and a couple of hundred megabytes.** Every run
after that is seconds: resolved cards come from the catalogue and images already on disk are
skipped, so an interrupted run resumes where it stopped.

**The cube list rotates.** 123 of its 540 cards changed between December 2024 and August 2026,
so rerun all five before a draft. The hash database takes ~15 seconds for 2083 images.

The hash database stores the `hash_size` and `inset_fraction` it was built with, because the
robot has to normalize captured cards **exactly** the same way
(`mtg_cube_draft/runtime/card_image.py`). A database and a robot that disagree about either
would reject every card, with nothing anywhere to say why, so the robot checks rather than
assumes.

## Development

```bash
uv sync --all-extras     # runtime + offline dependencies
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
```

Everything is Python 3.12, the robot included: the Jetson runs `runtime/` from its own uv
venv on 3.12, with `opencv-python` 5.1, the same versions the PC develops against. Until task
1.1 the robot-bound code kept to Python 3.8 for the RDK X3, checked by `vermin`; see
[docs/DESIGN.md section 11](docs/DESIGN.md#11-tooling-and-python-versions) for why that went.

## Related repos

- [`yahboom_rdk_x3_robot`](https://github.com/marco-conciatori-public/yahboom_rdk_x3_robot) - the robot application (RDK X3)
- [`voice_robot_interaction`](https://github.com/marco-conciatori-public/voice_robot_interaction) - the Jetson Nano side
- `robot_link` - the shared wire protocol between the two boards
