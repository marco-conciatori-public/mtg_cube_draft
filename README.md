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
| `build/` | development PC only | Scryfall download, hash database construction, test harness, accuracy reports |
| `runtime/` | the robot | detection, matching, draft state, pick engine. Lean dependencies, conservative syntax |
| `configs/` | both | TOML configuration, with a usable default for every parameter |

## Related repos

- [`yahboom_rdk_x3_robot`](https://github.com/marco-conciatori-public/yahboom_rdk_x3_robot) - the robot application (RDK X3)
- [`voice_robot_interaction`](https://github.com/marco-conciatori-public/voice_robot_interaction) - the Jetson Nano side
- `robot_link` - the shared wire protocol between the two boards
