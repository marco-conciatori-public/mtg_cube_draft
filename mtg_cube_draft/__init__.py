"""
Card recognition and pick logic for a robot drafting MTG Cube.

Two halves, kept apart on purpose (see docs/DESIGN.md section 10.1):

- ``offline``  runs only on the development PC: fetching card images, building the
  hash database, scoring recognition accuracy.
- ``runtime``  runs on the robot: detection, matching, draft state, pick engine.
  Lean dependencies, Python 3.8 compatible syntax.

``paths`` and ``config`` are shared by both, so they follow the stricter runtime rules.

Nothing heavy is imported here. Importing this package must stay cheap, because on the
robot it happens inside an already slow start-up.
"""

__version__ = '0.1.0'
