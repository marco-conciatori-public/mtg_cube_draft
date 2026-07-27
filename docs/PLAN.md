# Plan and status

Phased implementation plan. This document is the "where are we". Update the
status block and tick boxes as work lands. For the "why" behind these choices,
see [DESIGN.md](DESIGN.md).

Tasks marked **[M]** need Marco to do something physical (print, photograph,
check hardware). Everything else is code.

---

## Status

**Current phase:** 0, tasks 0.1 and 0.2 done.

**Repo state:** package skeleton in place with the `offline/` and `runtime/`
split, project-root path helper, TOML config loader, ruff and vermin wired up.
The mat generator produces a print-ready A3 PDF, a preview PNG and the committed
`configs/mat_geometry.toml`. 80 tests passing, including a round trip that
renders the mat and has `cv2.aruco` find all four markers at the millimetre
positions the artifact promises. No card-recognition code yet.

**Next action:** task 0.3, print the mat. Task 0.4 (cube list ingestion) needs
nothing physical and can run in parallel.

**Blocked on:** nothing.

---

## Phase 0: viability, PC only

The point of this phase is to answer one question: **does contour plus pHash
actually recognise these cards, in these sleeves, under this lighting?** Nothing
here touches the robot's application code, and everything runs on the PC.

Gate to pass before phase 1: **top-1 accuracy at or above ~98% on real photos,
with the remainder confidently rejected rather than wrongly matched.** A wrong
match is much worse than a rejection, since a rejection can ask a human.

- [ ] **0.0 (optional) Spike.** Run `tmikonen/magic-card-detector` as-is against
      a couple of photos. If it works out of the box that is a fast, cheap
      signal that the approach is sound. Do not build on it either way, expect
      bit-rot. Timebox this.
- [x] **0.1 Repo skeleton.** Package layout with the `offline/` and `runtime/`
      split. Shared project-root path helper (`paths.py`). TOML config loading
      under `configs/` (`config.py`), with the zero-CLI-arguments rule enforced
      from the start. Ruff at `py38` repo-wide with a `py312` override for
      `offline/`, plus vermin as the real compatibility gate. Dependencies split
      into a runtime set (opencv-contrib-python pinned `<5`, numpy, tomli for old
      interpreters) and an `offline` extra (requests). 29 tests cover the path
      helper and the config priority rules.

      Deviations from the original wording, all recorded in DESIGN.md:
      the PC-only package is `offline/` not `build/` (which collides with the
      gitignored Python build directory); ruff scoping is inverted so `py38` is
      the default and `offline/` opts out; `imagehash` was left out for now,
      since pHash is ~15 lines on top of `cv2.dct` and pulling scipy plus
      PyWavelets onto an old ARM board for it is a bad trade. Revisit at 0.6 if
      a reference implementation is wanted for cross-checking.
- [x] **0.2 Mat generator.** `offline/generate_mat.py`, config-only, driven by
      `configs/generate_mat.toml`. A3 landscape, `DICT_4X4_50` markers with ids
      0 to 3 clockwise from the top left, 18mm square, dark matte field, faint
      5x3 card-slot outlines. Emits `configs/mat_geometry.toml`, which is
      committed and read by the detector, so the mat and the detector cannot
      disagree about where the markers are. See
      [DESIGN.md 4.1](DESIGN.md#41-the-printed-mat-and-its-geometry-artifact).

      Decisions worth knowing, all recorded in DESIGN.md 4.1: the printable
      output is a **PDF**, not a PNG, because the whole millimetre coordinate
      system assumes a 100% scale print and no raster format survives a print
      dialog; it is written by a small hand-rolled vector PDF writer rather than
      by taking on reportlab. Each marker sits on a **white quiet zone**, without
      which its black outer ring has nothing to contrast against on a dark field.
      A **100mm calibration bar** is printed down the left strip so the print
      scale can actually be checked. The layout **refuses to emit** a mat whose
      card slots could cover a marker.
- [ ] **0.3 [M] Print the mat** (`data/mat/draft_mat.pdf`, at 100% scale, not
      "fit to page", then check the calibration bar with a ruler) and set up the
      drafting geometry (robot on the table, or on a box). Confirm the view angle
      is 45 degrees or steeper.
- [ ] **0.4 Cube list ingestion.** Read a CubeCobra export (CSV or JSON) into a
      list of oracle names, keeping per-card printing IDs when present. Fallback
      path: a plain text list of names resolved against Scryfall.
- [ ] **0.5 Scryfall fetch.** Resolve names to oracle IDs, fetch every distinct
      art per card, download images to a local cache. Respect the rate limit
      (~10 req/s, 50-100ms delay). Cache aggressively, this should be run once
      and then be instant.

      Known gotcha: **Avast intercepts TLS on this machine** and re-signs with
      its own root CA, which is in the Windows certificate store but not in
      certifi. `requests` will therefore fail certificate verification. Fix it
      inside the downloader with the `truststore` package (a few lines, makes
      Python use the OS trust store) rather than by disabling verification.
      Avast's own CA is at `C:\ProgramData\Avast Software\Avast\wscert.pem`, but
      that file holds only its single root, so it is not usable as a bundle on
      its own.
- [ ] **0.6 Hash database builder.** Normalize each database image through the
      **same** warp and inset-crop pipeline as captured cards, compute the
      256-bit pHash, write a compact artifact (hashes plus `hash -> oracle name`
      mapping). Must be regenerable in seconds when the cube list changes.
- [ ] **0.7 [M] Capture ~20 photos** of real packs laid out on the mat, varying
      pack size (15 down to a few), lighting, and headlight on/off. Arm camera
      preferred since that is the deployment condition, but a phone is fine to
      unblock. Label them (list of card names per photo).
- [ ] **0.8 Detector and matcher.** The full pipeline from
      [DESIGN.md section 2](DESIGN.md#2-recognition-approach): ArUco to
      homography to rectify to contours to quads to warp to inset crop to hash
      to nearest-neighbour, with a margin threshold and explicit rejection.
- [ ] **0.9 Test harness.** Score top-1 accuracy over the labelled photos.
      Report per-card match distance and margin, and write annotated output
      images (boxes plus predicted names plus confidence) for eyeballing. This
      is the tool that tunes every threshold in the system.
- [ ] **0.10 Decision point.** Review accuracy. Settle the open questions in
      [DESIGN.md section 13](DESIGN.md#13-open-questions) that phase 0 can
      answer empirically: headlight on or off, whether the glare sweep is needed
      at all, inset-crop percentage, hash size, margin threshold, and whether the
      mat's dark field is the right background or a mid-tone colour separates
      black-bordered cards better.

## Phase 1: recognition on the robot

Recognition running on real hardware, with output to the GUI. No picking yet.

- [ ] 1.1 Decide which board runs the CV (see
      [DESIGN.md 10.2](DESIGN.md#102-which-board-runs-the-recognition)). Check
      the Jetson repo's Python version, benchmark both boards.
- [ ] 1.2 Wire `runtime/` into the chosen board as a git submodule.
- [ ] 1.3 New message types in `robot_link.protocol` (`pack_recognized`, and so
      on). Commit and push in `robot_link`, then bump the submodule pointer in
      both robot repos.
- [ ] 1.4 Drafting mode / sub-mode in the robot app, with the trigger button.
      Disable drive motors while in this mode.
- [ ] 1.5 Frame capture and the adaptive glare sweep: centre pose first, arm
      moves left and right only if cards are unresolved, best-of per card in mat
      coordinates.
- [ ] 1.6 GUI overlay: captured frame with boxed cards, predicted names,
      confidence, and unresolved cards clearly flagged.
- [ ] 1.7 **Enrollment mode.** Scan the physical cube in batches of 30 to 40 and
      report only the unmatched cards. Hand-label those and append them to the
      database. See [DESIGN.md 3.1](DESIGN.md#31-enrollment-pass). This is the
      real validation of the whole recognition stack.
- [ ] 1.8 OCR close-up fallback for low-confidence cards (arm moves in, OCR the
      title line). Only if 1.7 shows it is actually needed.

## Phase 2: picking

- [ ] 2.1 `pick(pack, pool, pack_num, pick_num) -> card` interface.
- [ ] 2.2 Static pick-order engine: `card_name -> rating` CSV, highest rating in
      pack, plus a small colour-commitment bonus from the pool.
- [ ] 2.3 [M] Produce the pick-order ratings for the cube.
- [ ] 2.4 Announce the pick by TTS over the existing audio bridge (port 65435).
- [ ] 2.5 Highlight the chosen card in the GUI overlay.
- [ ] 2.6 Refuse-to-guess path: speak "I can't read the card on the left"
      instead of picking blind.

## Phase 3: draft state machine

- [ ] 3.1 Track pool, pack number, pick number.
- [ ] 3.2 Pack boundary inference from card count (`count > previous_count`
      means a new pack), plus an explicit long-press for "new draft".
- [ ] 3.3 Singleton constraints fed back into recognition: exclude already-drafted
      cards from the candidate set, forbid duplicates within a pack.
- [ ] 3.4 Correction path: a "that's wrong" input that re-runs recognition or
      lets a human fix the pool.
- [ ] 3.5 Draft log persisted to disk, so a crash mid-draft is recoverable.

## Phase 4: real draft bot

- [ ] 4.1 Investigate how CubeCobra's draftbot can actually be invoked. Prefer
      running the model locally over a network call mid-draft.
- [ ] 4.2 Implement it behind the phase 2.1 interface.
- [ ] 4.3 Compare against the static list on recorded packs before switching the
      default.

## Phase 5: arm pointing

- [ ] 5.1 Hand-eye calibration: camera to arm base transform. The ArUco mat
      already supplies real-world millimetre coordinates.
- [ ] 5.2 Point at the chosen card, keeping TTS as the authoritative signal.
- [ ] 5.3 Accuracy check: cards sit ~7cm apart, so the point needs to be
      unambiguous at that spacing.

---

## Risks

- **Sleeve glare** is the main practical risk. Mitigated by matte sleeves,
  diffuse lighting, and the multi-pose sweep. Phase 0 measures how bad it is.
- **Custom-art proxies** would be invisible to a Scryfall-derived database.
  Mitigated by the enrollment pass, which finds them explicitly.
- **Draft pacing.** Eight humans will not wait patiently. The per-pick ritual
  must be "drop pack on mat, press button" and nothing more. Budget a few
  seconds, which the common single-pose path meets easily.
- **Pick quality.** Cube draftbots are mediocre by human standards and the table
  will notice. Acceptable, this is a demo, not a competitor.
- **State desync.** One misrecognition corrupts the pool for the rest of the
  draft. Mitigated by announcing every pick and by the phase 3.4 correction
  path.
