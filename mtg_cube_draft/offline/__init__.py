"""
Code that runs only on the development PC: fetching card images from Scryfall, building the
perceptual hash database, generating the printable ArUco mat, and scoring recognition
accuracy against labelled photos.

None of this ships to the robot, so it is free to use modern Python and any dependency it
likes. Its extra dependencies live in the ``offline`` optional group in ``pyproject.toml``,
and ``mtg_cube_draft/offline/ruff.toml`` lifts the ``py38`` syntax floor back to ``py312``.

The folder is called ``offline`` rather than ``build`` because ``build/`` collides with the
conventional Python build output directory, which is gitignored.
"""
