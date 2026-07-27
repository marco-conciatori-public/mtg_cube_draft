"""
Code that runs on the robot: detection, matching, draft state, pick engine.

Two rules apply here, and to the shared ``paths`` and ``config`` modules one level up:

1. **Python 3.8 compatible syntax**, because the target boards ship old, pinned system
   interpreters (RDK X3 on 3.8, Jetson Nano on 3.6). In particular, annotations use
   ``typing.Dict`` / ``typing.Optional`` rather than ``dict[...]`` / ``X | None``, and
   ``from __future__ import annotations`` is not used. Ruff is pinned to ``py38`` by the
   repo root config, but a lint target only guides rules, it does not reject newer syntax.
   The real check is::

       vermin mtg_cube_draft

   which picks up ``vermin.ini`` and fails the build on a violation.

2. **Lean dependencies.** OpenCV and numpy only. Anything heavier belongs in ``offline``.
   OpenCV is treated as assumed-present: declared for development on the PC, but imported
   on the robot against the vendor's system build, which may be CUDA-linked. This is the
   same pattern the robot application already uses for the Hobot libraries.

This half is what the robot repos consume as a git submodule.
"""
