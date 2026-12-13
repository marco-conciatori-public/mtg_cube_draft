"""
Code that runs on the robot: detection, matching, draft state, pick engine.

It runs on the Jetson, from the Jetson repo's own uv venv on Python 3.12, the same version
as the development PC. Until task 1.1 this code kept to Python 3.8 syntax, for the RDK X3;
docs/DESIGN.md section 11 has why that went.

The one rule that stays: **lean dependencies.** OpenCV and numpy only, both already in the
Jetson's venv. Anything heavier belongs in ``offline``. OpenCV is treated as assumed-present:
declared for development on the PC, imported on the robot against whatever build the Jetson
repo installed. This is the same pattern the robot application already uses for the Hobot
libraries.

This half is what the robot repos consume as a git submodule.
"""
