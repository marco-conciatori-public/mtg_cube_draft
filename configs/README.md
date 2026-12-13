# configs

One TOML file per script, named after the script: `foo.py` reads `configs/foo.toml`,
resolved by `mtg_cube_draft.config.import_args(caller_name=__file__)`.

Rules:

- **Every parameter has a default here.** Running any script with zero command line
  arguments must work, because scripts are launched from the IDE Run button, which passes
  none.
- **Command line arguments are overrides only**, never the only way to set something. Every
  CLI argument needs a config entry; a config entry does not need a CLI argument.
- **Flat top-level keys.** Nested tables load fine but get no command line override.
- A `verbose` integer key is conventional; at 3 or above the loader prints the resolved
  config path and every parameter.

## Shared configs

`card_recogniser.toml` is not named after a script either. It holds the recogniser's
parameters (thresholds, search grids, colour threshold), read by every script that runs the
recogniser and later by the robot, so that what the PC scores is what the robot runs. Each of
those scripts names it in its own config as `recogniser_config`. Tuning recognition (task
0.10) means editing this file and rerunning `score_photos.py`.

## Generated artifacts

`mat_geometry.toml` is not a script config and is **not edited by hand**. It is written by
`mtg_cube_draft/offline/generate_mat.py` and describes where the printed mat's ArUco markers
sit, in millimetres. It lives here rather than under the gitignored `data/` because the
detector depends on it and it has to be committed: it is the contract that stops the mat and
the detector disagreeing. Regenerate it by running the mat generator, and reprint the mat
whenever it changes.
