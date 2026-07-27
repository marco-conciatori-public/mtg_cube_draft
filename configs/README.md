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
