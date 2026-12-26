# Plan and status

Phased implementation plan. This document is the "where are we". Update the
status block and tick boxes as work lands. For the "why" behind these choices,
see [DESIGN.md](DESIGN.md).

Tasks marked **[M]** need Marco to do something physical (print, lay out cards,
change the lighting). Everything else is code, or commands on the robot, which
Claude runs itself over SSH since 2026-12-08: the RDK X3 at `root@192.168.1.10`,
the Jetson at `jetson@192.168.1.6` or through the RDK X3 with
`-J root@192.168.1.10 jetson@192.168.10.10` (addresses from
`docs/jetson_setup.md` in `voice_robot_interaction`). That covers checks,
benchmarks, restarting apps, deploying and copying files off the boards. Moving
the arm also needs Marco to be at the robot. The robot usually sits on a base
that keeps its wheels off the ground, so arm tests are reasonably safe there, but
cards or a hand can still be in the way.

---

## Status

**Current phase:** 3. Phase 0 done (0.7 to 0.10 on 2026-12-13), and 1.1 to 1.4 the same day: the
robot now enters the drafting sub-mode, aims the arm camera at the mat, sets its own focus, and
names the cards on it when the touch panel's LOOK is tapped. On 2026-12-19 the box went: the
robot drafts standing on the table at its edge, with a new drafting pose that read 15 of 15
cards in 3.2 s; 1.5 became the parking guidance, and the glare sweep was dropped.
The same day 1.5 was built, deployed and done: entering shows the mat live on the
panel in 1.4 s with one parking instruction at a time, Marco parked the robot by the
panel alone, and the drafting is ready in 17 s with one focus sweep. While the robot
charged, 1.6 (the stills show the mat from above), 2.1 and 2.2 (the pick interface and the
static pick order, rated by CubeCobra's draft Elo until 2.3) were done on the PC; 1.6 was
seen working on the robot's panel the same night. 2.5, the pick on the panel, was built
after that, and the parking's distances were fixed: "back about 26 cm" where a few would
do, from back being judged on every side of the frame ([DESIGN 4](DESIGN.md#4-physical-setup)).
Both were seen working at the robot on 2026-12-20, which closed 2.5. The same session
built and closed 2.4: the pick is said out loud with its card's clip, right after the
picture, for the 103 cards recorded so far. Then, while the robot was off, 2.6's spoken
half and 3.1's draft state, which brought 3.2's count rule with it, and 3.2's new
draft, two taps on the panel. Then 3.3, grown from Marco's question whether the draft
should check rather than assume: each pack known by its cards, the players set on the
panel, and whatever does not add up a doubt, which the same look again confirms. All of it
was deployed that night, and Marco's looks at the robot closed 2.6 and 3.1 to 3.3, after two
fixes his first looks called for. Then 3.4 the same night: UNDO on the panel takes back
the last look (Marco's choice over a pool editor or renaming a pick), deployed at once.
Marco's first looks at it brought two more, deployed too: LOOK again after a card it
cannot read picks from the cards read (2.6 amended), and the names written on the
picture's cards, toggled by a tap on it. Marco's looks at those found one gap, a card
taken out of a pack with no pick going by unwarned with one player, fixed at once. Then
3.5 the same night: each draft kept on disk with every look's capture and cards, and
entering resumes the last draft if it has picks left and changed within 3 hours.
4.1 the same day, on the PC: CubeCobra's draftbot is a small network with public weights,
which cut down to the cube runs in numpy in 0.1 ms, so phase 4 needs no new dependency on
the robot ([DESIGN 8](DESIGN.md#8-pick-engine)). Then 4.2: it is a pick engine, chosen in
config, with its weights built on the PC and kept out of git; the pick order stays the
default until 4.3. On 2026-12-21 Marco's tests at the robot closed 3.4 and 3.5, and so phase 3.
The first drafts copied to the PC showed one look counting a card that was not there, fixed
and deployed the same evening ([DESIGN 2](DESIGN.md#2-recognition-approach), step 5).
Then 4.3, by Marco's call the same evening: CubeCobra's draftbot is the pick engine, without the
comparison on recorded packs ([DESIGN 8](DESIGN.md#8-pick-engine)), deployed on 2026-12-25.

**Repo state:** package skeleton in place with the `offline/` and `runtime/`
split, project-root path helper, TOML config loader, ruff wired up. Python 3.12
throughout, the robot included, since 1.1.
The mat generator produces a print-ready A3 PDF, a preview PNG and the committed
`configs/mat_geometry.toml`. The card database pipeline runs end to end:
CubeCobra export downloaded, normalized into `data/cube/cube_cards.json` (540
cards, every one with a Scryfall oracle id), and every distinct art fetched into
`data/card_images/` with `data/cube/card_images.json` cataloguing it. That builds
into `data/cube/hash_database.npz`, 2083 pHashes of 540 cards, in 15 seconds. The
recogniser reads a photograph end to end (`runtime/card_recogniser.py`, run on
saved photos by `offline/recognise_photos.py`): on the 0.7 session it names 166
of the 191 cards and none wrongly. The harness (`offline/score_photos.py`)
scores it against the labels: **152 of the 155 gate cards (98.1%), none
wrong**, which passes the 98% gate by one card (overlaps, out of scope, not
scored), on the photos shrunk to half as 0.10 settled. **On the Jetson** (1.1)
it gives the same cards as on the PC, in 8 to 13 s for a full pack of 15, and
since 1.2 it is deployed there as a submodule of the Jetson repo. Since 1.4 the
Jetson app drives it in the drafting sub-mode (`card_drafting/` in the Jetson
repo), after the library's own focus sweep (`runtime/focus_sweep.py`).
Since 4.2, `offline/build_draft_model.py` writes CubeCobra's draftbot cut down to the cube,
`data/cube/draft_model.npz`, for `runtime/draft_model.py`, which picks since 4.3.
571 tests passing, including a round trip
that renders the mat and has `cv2.aruco` find all four markers at the
millimetre positions the artifact promises, and synthetic photographs of cards
laid on the rendered mat that the recogniser has to name and place.

**The mat is printed** (three copies, calibration bar measured at exactly 100mm,
so the sheet came out at 100% scale and every millimetre in
`configs/mat_geometry.toml` is trustworthy), and the tool that photographs it
exists: `scripts/capture_mat_photos.py` in the Jetson repo
(`voice_robot_interaction`), driven by `configs/capture_mat_photos.yaml`. It runs
the whole 0.7 session, twenty planned shots across ten card layouts, and writes
`session.json` plus one `layout_NN.cards.txt` per layout for the labels. Pointing the
robot at the mat first is `scripts/aim_camera.py` in the same repo, driven by
`configs/aim_camera.yaml`: a live view with those same measurements turned into
instructions, served to a browser on the PC when the Jetson has no display.

**The cube** is the MTGO Vintage Cube, <https://cubecobra.com/cube/list/modovintage>.
It rotates: 123 of its 540 cards changed between December 2024 and August 2026,
so all three fetch scripts get rerun before a draft and the hash database
rebuilt.

**The arm camera has been replaced.** The robot's own was 0.3MP (640x480, 110
degrees, confirmed by its mode probe on 2026-09-07), and aiming it at the mat
for 0.7 settled the question [4](DESIGN.md#4-physical-setup) had left open: at
about 1.2 px/mm on the far edge it could not even hold the four corner markers,
let alone feed the hash. Since 2026-09-19 the arm carries an **InnoMaker
U20-16MP-AF** (IMX298, 65.8 degrees, MJPG up to 4K) running at 2592x1944. Parked
and aimed, with the mat filling 48% of the frame, it reads **4.00 to 5.34 px/mm**
and a card art box 208 to 278px wide, which is better than the ~4.6 px/mm the
design assumed in the first place. Focus stays on autofocus by decision,
since a hand-tuned value would only suit one parking of the robot
([4](DESIGN.md#4-physical-setup)).

**The robot moved on while this was paused** (late September to December 2026),
and the plan was reviewed against it on 2026-12-08. Nothing done is invalidated,
since 0.1 to 0.6 run on the PC only, but the assumptions under phase 1 changed:

- The Jetson was reinstalled and runs a uv venv on **Python 3.12 with
  `opencv-python` 5.1**, no longer an old system Python, so the recognition is
  now expected to run there ([DESIGN 10.2](DESIGN.md#102-which-board-runs-the-recognition),
  [11](DESIGN.md#11-tooling-and-python-versions)).
- **Drafting will be a sub-mode of the autonomous mode** that has the robot to
  itself: camera reserved, motors off, everything started on entering and kept
  up until leaving, with no driving or vision tracking alongside
  ([DESIGN 10.3](DESIGN.md#103-drafting-is-an-exclusive-sub-mode-of-the-autonomous-mode)).
- A **touch panel** on the Jetson now exists, and is where the trigger and the
  overlay go ([DESIGN 7](DESIGN.md#7-signalling-the-pick)).

- **Claude can now reach both boards over SSH** (see the top of this file), so
  the robot-side steps that are only commands are no longer Marco's: the
  checks before 0.7, driving the capture session itself, copying the photos
  to the PC, and in phase 1 the benchmark, deployment and integration runs.

Phase 1 is reworded accordingly, and 0.7 and 1.7 now say which half is
physical; the rest of phases 0 and 2 to 5 stand.

**No box, and no glare sweep, since 2026-12-19** (Marco, after a test at the robot;
[DESIGN 4](DESIGN.md#4-physical-setup) and [6](DESIGN.md#6-glare-handling)). Measured from
the markers, the space around the mat in the frame is what is scarce, not resolution, and the
box would be a random object every time, so a different height at every draft. Standing on
the table at its edge, the robot read a full pack of 15 from three arm poses; pose A,
`[91, 70, 64, 0, 91]`, is now the drafting pose (RDK X3 repo bc75b4d), and still frames the
mat with the robot parked 6 to 8 cm off sideways or 8 cm closer. The arm cannot do much better,
having its wrist at its stop. The same measurement ruled out the glare sweep: turning the base
moves the camera about 2 cm before a marker leaves the frame, which moves a lamp's reflection
by 1 to 2 cm, against a card 6.3 cm wide. 1.5 is reworded accordingly.

**A pulled-back second look in place of the close-up, since 2026-12-20** (Marco;
[DESIGN 6](DESIGN.md#6-glare-handling)). The arm cannot move the camera sideways, but it can
pull it about 9 cm back at the same tilt, which moves a desk lamp's reflection about 5 cm along
the cards' long side, a ceiling light's about 7.5. The close-up 1.8 had planned cannot get over
the mat from the table's edge, so it neither gets OCR the resolution it needs nor moves a
reflection. 1.8 is reworded to the pulled-back look, still only if 1.7 shows glare costs cards.

**Drafting is the autonomous mode's first sub-mode, since 2026-12-20** (Marco;
[DESIGN 10.3](DESIGN.md#103-drafting-is-an-exclusive-sub-mode-of-the-autonomous-mode)). From the
user-controlled mode, "next mode" now enters the drafting, so the way to it no longer passes through
the vision sub-mode, whose tracking could drive the wheels with the robot on the table by the mat;
the way to vision passes through the drafting instead. RDK X3 repo 3f21814, seen working
at the robot on 2026-12-21.

**Next action:** at the robot, a whole draft with one player, three packs down to the last card.
The change to packs 2 and 3 and the end of a draft have only been seen in the tests, and it will be
the first draft picked by CubeCobra's draftbot (4.3). What else was deployed on 2026-12-21 was
seen working that night: UNDO on a resumed draft, NEW DRAFT then leaving and entering (an empty
draft), and the panel's last changes (Jetson repo aac8de7 to 37b194e).

Seen working there the same night: entering the drafting switches the screen to it at once, and
only the X opens the app meanwhile (Jetson repo 2bf65e7). To see there still: a bar moving on the
grey LOOK while the robot starts or looks (7caab51, deployed, [DESIGN 7](DESIGN.md#7-signalling-the-pick)).

Deployed on 2026-12-25 (Jetson repo 4398968, `robot_main` restarted), to see there still: the vision
mode's "target reached" jingle at the end of a draft, after its last pick is said (Marco, Jetson repo
aed361f), heard in the whole draft, or in six looks after NEW DRAFT: three cards one at a time,
alone on the mat, LOOK twice at each to confirm the count. Seen working there the same night:
CubeCobra's draftbot picking (4.3, Jetson repo de9c439), Marco's first few picks with it.

To deploy when the robot is on: a cash register's ka-chink before a pick rated 1750 or more is said
(Marco, 2026-12-26; [DESIGN 7](DESIGN.md#7-signalling-the-pick); d886958, Jetson repo 4f66627). On
the Jetson only, and with the submodule updated as well as the pull, or the drafting does not
start; then `robot_main` restarted. To hear there: a look at a pack with Sol Ring or a Mox.

Then 1.7's enrollment, **[M]** for feeding the cards: the scans' code comes first, without the robot.
2.3's ratings are [M], and so is copying the clips to the robot as more are recorded.
Still open to Marco's veto from 0.10: the mat's dark field (enrollment decides).

**Blocked on:** nothing.

---

## Phase 0: viability, PC only

The point of this phase is to answer one question: **does pHash actually
recognise these cards, in these sleeves, under this lighting?** (First asked as
"contour plus pHash"; 0.8 found the contours could not be had and let the hash
find each card's pose instead, [DESIGN 2.5](DESIGN.md#25-why-the-hash-finds-the-pose-08).) Nothing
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
- [x] **0.3 [M] Print the mat** (`data/mat/draft_mat.pdf`, at 100% scale, not
      "fit to page", then check the calibration bar with a ruler) and set up the
      drafting geometry (robot on the table, or on a box). Confirm the view angle
      is 45 degrees or steeper.

      Printed in three copies, and the 100mm calibration bar measures exactly
      100mm, so the sheets came out at true scale and every millimetre in
      `configs/mat_geometry.toml` describes the physical mat. The view angle is
      part of 0.7: the capture script reports how much of the frame the mat fills
      and whether all four markers are visible, which is the same question asked
      in numbers.
- [x] **0.4 Cube list ingestion.** `offline/cube_list.py` parses the three shapes
      the cube can arrive in, and `offline/ingest_cube_list.py`, config-only and
      driven by `configs/ingest_cube_list.toml`, writes the normalized
      `data/cube/cube_cards.json` that 0.5 reads. Columns are matched by name,
      because the CubeCobra CSV export gained `board`, `Custom`, `Voucher` and
      `Artist` columns between December 2024 and now.

      Better than the task assumed: the **CubeCobra JSON export already carries
      Scryfall's `oracle_id`** (and `scryfall_id`) for every card, so the cube
      needs no name resolution at all. All 540 cards come through identified.
      The CSV has no ids but does have `Set` plus `Collector Number`, which name
      a printing exactly. Only the plain text fallback leaves names to resolve.

      Deviations from the original wording: ingestion **never touches the
      network**, so the text fallback yields bare names and hands resolution to
      0.5, which keeps the whole step instant and testable from a string. The
      maybeboard and CubeCobra's basic lands are dropped by default, since
      neither is ever passed in a pack. An `expected_card_count` guard refuses to
      write an artifact of the wrong size, which is how reading the wrong file or
      the wrong board gets caught here rather than at the hash database.
- [x] **0.5 Scryfall fetch, plus the CubeCobra fetcher.** Three pieces, all
      config-only: `offline/fetch_cube_list.py` downloads the export from
      CubeCobra, `offline/scryfall.py` turns a cube card into its images, and
      `offline/fetch_card_images.py` runs the fetch and writes the catalogue.
      `offline/web.py` under all of them is the rate limited, retrying GET both
      hosts need. The chain is **fetch, ingest (0.4), fetch images**.

      The name-to-oracle-id step turned out to be moot: the CubeCobra JSON export
      supplies an oracle id for all 540 cards, so the normal path is one
      `unique=art` search per oracle id. The name path is kept for the plain text
      fallback, with a third fallback to set plus collector number when a name
      finds nothing.

      Two artifacts, so that 0.6 never has to infer a card from a file name:
      `data/card_images/` holds one image per art **named by Scryfall id**, and
      `data/cube/card_images.json` lists every image with the card it belongs to.
      Provenance runs the whole length of the chain: the fetcher records the URL,
      the time and a digest of the bytes, ingestion recomputes the digest from
      what it actually read, and the catalogue carries it forward. A rotating
      cube makes "was this database built from the list on the table" a routine
      question.

      **Run once, then instant**, as the task asked, and resumable with it. A
      rerun costs no requests at all: resolved cards come from the catalogue and
      images already on disk are skipped. An empty file does not count as cached,
      since an interrupted write is exactly how a card would go silently missing.

      Deviations and decisions worth knowing:

      - The API and the image CDN are **different hosts and get their own rate
        limiters** (100 ms and 50 ms), since one shared limiter would make each
        wait for the other for no reason.
      - A failed run **writes everything that worked and then raises**, rather
        than either crashing early or reporting success. A card missing from the
        database is a card the robot can never recognise, so it cannot pass
        quietly, but the work already done should not be thrown away either.
      - Retries cover 429 and 5xx and connection failures, with exponential
        backoff and a capped `Retry-After`. A 404 is a result, not a failure, and
        a 400 is never retried.
      - `image_size` defaults to `normal` (488x680). The hash runs on a 16x16
        DCT, so anything larger is bandwidth spent on detail that is about to be
        discarded, and `small` is soft enough that its artefacts could plausibly
        reach the hash. Changing it invalidates the cached catalogue, since the
        size is part of every image URL.
      - CubeCobra served every request fine with a custom `User-Agent`. Whether
        it also rejects the library default, the way Scryfall does, was not
        tested.

      Two things the real 540-card run turned up that no fixture would have:

      - **Scryfall throttles below its own documented rate.** The docs ask for 50
        to 100ms between requests; 100ms sustained over hundreds of requests gets
        429ed, with a `Retry-After` of 3 to 8 seconds. Since any fixed guess can
        be wrong, `web.py` halves its rate permanently on each 429 (up to a 2s
        ceiling) rather than backing off only for the retry, so one 429 protects
        the rest of the run instead of every request paying the same penalty.
        The default delay is also 0.2s, not the documented floor.
      - **Reversible cards carry no top-level oracle id.** Ten cube cards have
        Secret Lair reversible printings (`Birds of Paradise // Birds of
        Paradise`), where Scryfall puts the identity on each face instead. Those
        20 images arrived unattributable until the face fallback was added. A
        transforming card is untouched by it, since its faces carry no oracle id
        and either side should still announce the whole card's name.

      Known gotcha: Scryfall **rejects the default `python-requests` User-Agent**
      with a 400 (`subcode: generic_user_agent`). Both fetches send a custom one.

      Second gotcha, learned from the earlier `mtg_cube_recognition` project:
      **do not key the image cache on the card name.** That run silently lost
      `Life // Death`, because `/` is not legal in a Windows filename, and three
      accented names (`Lorien Revealed`, `Palantir of Orthanc`,
      `Troll of Khazad-dum`) landed on disk stripped of their accents, where a
      later lookup by name no longer finds them. Images here are named by
      Scryfall id, and the card name only ever appears inside the catalogue.
- [x] **0.6 Hash database builder.** Three new **runtime** modules, because all
      of this also runs on the robot: `runtime/card_image.py` (the shared
      normalization), `runtime/perceptual_hash.py` (pHash on `cv2.dct`, plus
      Hamming), and `runtime/hash_database.py` (the artifact and its format).
      `offline/build_hash_database.py` drives them from
      `configs/build_hash_database.toml`.

      Built from the real 2083 images: **2083 rows of 540 cards in 14.8s**, a
      152 kB `.npz` that loads in 31ms, no hash shared by two different cards.

      The task's "same pipeline both sides" is the whole point, so it is enforced
      rather than hoped for. Normalization is **one function in one place**, the
      hash refuses an image that is not the size its `hash_size` implies rather
      than quietly resizing it, and the **artifact stores the `hash_size` and
      `inset_fraction` it was built with** so 0.8 can call
      `normalization_matches` instead of assuming. A database and a robot that
      disagree here would reject every card with nothing anywhere to say why.

      Deviations and decisions worth knowing:

      - The artifact is a compressed **`.npz`, not JSON**. The hashes want to be
        a `(rows, 32)` uint8 matrix anyway, since that is the shape the Hamming
        search runs on, so the robot loads one off disk instead of parsing
        thousands of hex strings on a slow ARM core.
      - It also reports **separation**: the distance from each image to the
        nearest image of a *different* card. That number, not the build, is what
        says whether the approach works, and it is the direct input to 0.10.
      - No warp here. The task says "warp and inset-crop pipeline", but a
        database image is already flat and front-on; the perspective warp only
        applies to a captured quad and belongs to 0.8. What has to be shared is
        the **inset crop and hash**, and that is what `card_image` holds.
      - `hash_size` and `inset_fraction` stay config values. 0.10 settles them,
        so neither is written into the code.

      **Measured on the real database, and this is the phase 0 signal so far:**
      separation is **min 46, 1st percentile 60, median 84** bits of 256, while
      distortions of the *same* image cost far less: halving the resolution 2 to
      4 bits, a brightness shift up to 16, a blur 0 to 4. So the margin is
      roughly 3x, on database images. The closest pair in the whole cube is
      `Fatal Push` against `Mind Stone` at 46 bits. **None of this is the gate**,
      which is 98% top-1 on real photographs of sleeved cards: this only says the
      database can tell the cube apart before glare, angle and focus are added.
- [x] **0.7 [M] Capture ~20 photos** of real packs laid out on the mat, varying
      pack size (15 down to a few), lighting, and headlight on/off. Arm camera
      preferred since that is the deployment condition, but a phone is fine to
      unblock. Label them (list of card names per photo).

      **Who does what, since SSH access (2026-12-08).** The [M] is now only the
      physical half: laying out each layout's cards, changing the lighting, and
      checking the labels. Claude runs the rest over SSH: the checks below, the
      aim tool, the capture script itself (it is driven from its prompt, so a
      plain SSH session is enough), the retake decisions from each shot's
      measurements, and copying each run into `data/photos/` on the PC.

      **Labels drafted by Claude, checked by Marco.** At 4 to 5 px/mm the card
      names should be legible, so Claude reads them off the photographs and
      writes each `layout_NN.cards.txt`, and Marco checks every list against
      the cards on the table. Reading names this way is independent of the
      matcher being tested, so it does not bias the score; but a misread name
      that slips through becomes a wrong answer key, which is why the check is
      not optional.

      **Check first, since the Jetson was reinstalled** (December 2026, now
      Python 3.12 and `opencv-python` 5.1 in a uv venv) and neither tool below
      has run on it since. All of these are Claude's, over SSH:

      - Run `scripts/aim_camera.py` before anything else. If it warns that
        this OpenCV has no working `cv2.aruco`, the marker, coverage and px/mm
        checks are off for the whole session. ArUco has been in the main
        `opencv-python` package since 4.7, so it should work; the capture
        config's comment that it needs the contrib build dates from the old
        setup.
      - Check `video_id` again, since it moves with the USB port.
      - Stop the Jetson main app, the systemd user service `robot_main`
        (`systemctl --user stop robot_main` as `jetson`, `start` afterwards).
        It opens the camera only on demand, but a voice request, the VR
        stream or the touch panel's HUD (which shows the arm camera) would
        still collide with the capture. All three go through `robot_main`, so
        stopping it stops them all.

      **The tool for it is written**, and it lives in the Jetson repo rather than
      here, because that is where the arm camera is attached:
      `scripts/capture_mat_photos.py` in `voice_robot_interaction`, config-only
      via `configs/capture_mat_photos.yaml`. What it does beyond taking a
      picture, and why:

      - It **plans the session** as 20 shots over 10 layouts, so the spread the
        task asks for is decided once in a config rather than remembered card by
        card at the table.
      - It **groups shots by layout**. Shots sharing a layout are the same cards
        physically untouched under different light, so the card list is typed
        **once per layout** instead of once per photo, which is what makes 20
        labelled photos a twenty-minute job rather than an evening.
      - It **measures each shot as the shutter closes**: the four ArUco markers,
        how much of the frame the mat fills, focus, brightness and blown-out
        glare, then offers a retake. A photo missing a mat corner is a photo the
        detector can never use, and that has to be found while the pack is still
        on the table.
      - It **measures the pixels per millimetre actually landing on the mat**,
        from the known 378mm between the marker centres, and warns below a
        configured floor (1.0 at first, 3.0 since the camera change below). It
        was the headline number of the session while the arm camera was a
        0.3MP 110-degree module: 640x480 was the sensor, not a setting, so the
        ~4.6 px/mm that [4](DESIGN.md#4-physical-setup) assumed was not
        available and the question was how far short it fell. A rehearsal
        against a synthetically warped mat at 640x480, with the mat filling a
        realistic share of the frame, gave 0.95 to 1.25 px/mm, or a card art
        box 49 to 65px wide. It also records what the camera negotiated, the
        backend, and optionally every mode the camera claims to have.

      **The first thing the session measured**, 2026-09-07: the mode probe
      offers one mode and one only, 640x480, refusing every larger size rather
      than interpolating one, and the camera runs YUYV on the V4L2 backend
      despite the config asking for MJPG. So the 0.3MP is the hardware, the
      1.5 px/mm ceiling in [4](DESIGN.md#4-physical-setup) is real, and
      `probe_camera_modes` can go back to false. Also worth knowing for later
      runs: the camera's `/dev/video` index moves with the USB port it is
      plugged into, and it enumerated as 0 after a port change, so `video_id`
      is a thing to check rather than a constant.

      **The camera was replaced on the strength of it**, 2026-09-19. The
      0.3MP camera, aimed as well as it could be, got 1.19 to 1.50 px/mm and
      could not keep the far corner marker detected, while card art was read
      as a phantom marker. The replacement, an InnoMaker U20-16MP-AF, first
      ran at 640x480 because the config still asked for it, and reproduced
      the same failure from the same parking (0.79 to 1.03 px/mm, phantom ids
      17 and 37); at 2592x1944, from that same spot, it measured 3.20 to 4.18
      px/mm with every marker found in every reading, and 4.00 to 5.34 px/mm
      once properly aimed at 48% mat coverage. So the failure was the
      resolution alone. The phantom ids were not: one came back at 2592x1944,
      so they are card art decoding as a valid marker, which is
      [2](DESIGN.md#2-recognition-approach)'s problem and not the camera's.
      The capture config now runs 2592x1944 and warns below 3.0 px/mm, with
      the reasoning in [4](DESIGN.md#4-physical-setup). The camera exposes a
      manual focus, and it stays on autofocus anyway: a value tuned by hand
      suits one parking, and the robot will not be parked the same way twice
      (also [4](DESIGN.md#4-physical-setup)). One loose end: the aim tool's
      READY still asks for 45% mat coverage, a target set when coverage was the
      only source of pixels.

      **Run without the headlight shots**, 2026-09-26: `include_headlight_shots`
      in the capture config is false, so the session is the 13 shots of the 20
      that need no headlight, every layout still among them. The headlight is
      switched by hand on the RDK X3, seven times mid-session, and the question
      it answers (headlight on or off for the wide shot, in
      [DESIGN 13](DESIGN.md#13-open-questions)) is not on the critical path:
      it can be a short second run into the same session folder with the flag
      set true, which is why the flag filters the plan rather than editing it.

      **Aiming happens before any of that**, and has its own tool for the same reason:
      `scripts/aim_camera.py`, config-only via `configs/aim_camera.yaml`. It photographs
      nothing and writes nothing, and shows the measurements live as instructions rather
      than numbers: which marker is out of frame, which way the mat sits off centre,
      closer or further, too shallow an angle. It reads the camera and the mat geometry
      from `capture_mat_photos.yaml` rather than restating them, so the aim is measured
      under the settings the session will actually use, and it works on a headless Jetson
      by serving the view as MJPEG to a browser on the PC. The robot gets parked once,
      before the cards come out of the box.

      **The artifacts 0.9 reads**, one folder per session:
      `photo_NNN.png` (lossless, so nothing is tuned against JPEG artefacts),
      `session.json` (per photo: layout, pack size, headlight, lighting, the
      measurements above, and the `cards_file` its labels are in), and
      `layout_NN.cards.txt` (one card name per line, `#` comments ignored).
      Photographs are grouped under `runs`, since a session can be continued with
      different camera settings and those settings are part of what its photos
      mean.

      **Captured 2026-12-12/13**: session `mat_photos_20261213_000028`, **20
      photos over the 10 layouts**, 76 card appearances of 30 distinct cards,
      copied to `data/photos/` on the PC. Driven by Claude over SSH, cards and
      lights by Marco. What happened that the plan did not foresee, with the
      reasoning in DESIGN:

      - **Autofocus was unreliable**, so the session ran on **manual focus 250**,
        the middle of the 220 to 290 range an automatic sweep found sharp across
        the whole mat. The sweep on entering drafting mode is now the plan
        ([DESIGN 4](DESIGN.md#4-physical-setup), task 1.4).
      - **The headlight shots were taken after all**: Claude switched the
        headlight through the RDK X3's panel endpoint (`toggle_headlight`), so
        nobody had to touch it mid-session.
      - The aim settled at **43% mat coverage, 3.84 to 5.37 px/mm**, on a near
        top-down view (in fact 55 degrees below horizontal, measured from the
        markers on 2026-12-19: [DESIGN 4](DESIGN.md#4-physical-setup)). The
        aim tool's 45% target was not chased: closing the
        last two points would have pushed a marker to the frame's edge, for
        nothing the hash needs. With the arm locked and the mat taped down, the
        markers stayed within 4.3 px of the first photo throughout.
      - **Three photos are kept but scored apart from the gate in 0.9.**
        photo_011 is darker than any real draft. In photo_002 a single desk lamp
        threw **the robot's own shadow** onto the mat, and two mat markers were
        lost; photo_004, the same scene with the headlight, came out clean.
        photo_013 has **extreme glare** from a lamp facing the camera, which
        blanked one mat marker.
      - Harder cases than planned, all kept and noted in the label files: five
        paper **proxies** in white sleeves, one card in a blue sleeve, three
        white-bordered printings, an Italian printing, a gold-bordered World
        Championship Tinker, an upside-down card, an overlap, cards off the
        mat's edge. No green or white cards, which does not bias a hash of
        greyscale art; 1.7 covers every colour.

      `session_notes.md` in the session folder has the real conditions of every
      photo, which differ from the planned ones `session.json` records. The
      labels were read off the photographs by Claude, every name checked
      against the cube list, and Marco confirmed them all against the photos
      (2026-12-13), correcting only the notes on proxies, sleeves, borders,
      glare and shadow.
- [x] **0.8 Detector and matcher.** The full pipeline from
      [DESIGN.md section 2](DESIGN.md#2-recognition-approach): ArUco to
      homography to rectify to contours to quads to warp to inset crop to hash
      to nearest-neighbour, with a margin threshold and explicit rejection.
      The ArUco step accepts only the four ids `mat_geometry.toml` names, and
      treats an id found twice as not found at all: card art decoded as a stray
      valid id in every aiming run of 0.7, so a count of four markers proves
      nothing on its own, and a phantom wearing a mat id would otherwise put a
      corner of the mat on a card. It uses the modern `cv2.aruco.ArucoDetector`
      API, which the PC (4.13) and the Jetson (5.1) both have; only an RDK X3
      outcome at 1.1 would call for the legacy one
      ([DESIGN 13](DESIGN.md#13-open-questions)).

      **Done 2026-12-13, with the middle of the pipeline replaced.** ArUco to
      homography, the inset crop, the hash, the nearest neighbour, the margin
      threshold and the explicit rejection are as worded. "Contours to quads to
      warp" is not: on the printed dark field a black sleeve photographs as
      bright as the field, so there was no outline to find, and an outline
      would not have been precise enough for the hash anyway (1 mm off costs 10
      to 15 bits). Instead the card **faces** are found roughly, and the hash
      itself searches for each card's exact pose. Reasoning and numbers in
      [DESIGN 2.5](DESIGN.md#25-why-the-hash-finds-the-pose-08).

      - `runtime/`: `mat_geometry.py` (the artifact, loaded), `mat_locator.py`
        (ArUco: the four ids only, a duplicated id not trusted, **at least
        three markers**, sub-pixel corners), `card_finder.py` (field colour
        model, face blobs, seeds), `card_matcher.py` (pose search, batched
        hash, acceptance), `card_recogniser.py` (the loop, explain-away, one
        name per pack). Python 3.8, OpenCV and numpy only.
      - `perceptual_hash.perceptual_hashes`: the hash of a whole stack at once,
        bit-identical to the single one, which is what makes a few hundred
        crops per card affordable.
      - `offline/recognise_photos.py` with `configs/recognise_photos.toml`
        prints what it finds in a folder of photos. Every recognition
        parameter is in that config with the keys the robot will use.
      - `configs/mat_geometry.toml` gained the printed field and each marker's
        white patch (`field_mm`, `quiet_zone_mm`), since the finder has to
        know where the mat is not card. Additions only: **no reprint**, every
        existing coordinate is unchanged.

      **On the 0.7 session:** 166 of 191 cards recognised, **0 wrong**, 5
      rejected. Correct matches at a median of 24 bits and at most 58, never
      with a margin under 22. The four wrong best guesses were all at 74 bits
      or more (margins 6 to 20), so the distance threshold of 64 is what
      stopped them, and the one correct card rejected, Yawgmoth's Will under
      glare, was at 68 with a margin of 16. Where exactly to put both
      thresholds in that gap is 0.10's. The 25 misses: photo_002 (15 cards, two
      markers visible, the dim photo), Mana Leak under Burst Lightning, the
      glare cards of 006, 007 and 013, and Dark Ritual under the lamp at the
      right edge in 006 and 007. 1.1 s per photo on the PC at the median, 10.8
      s at worst (glare in 006); the Jetson is about five times slower, which
      1.x measures.

- [x] **0.9 Test harness.** Score top-1 accuracy over the labelled photos.
      Report per-card match distance and margin, and write annotated output
      images (boxes plus predicted names plus confidence) for eyeballing. This
      is the tool that tunes every threshold in the system.

      **Done 2026-12-13.** `offline/score_photos.py` with
      `configs/score_photos.toml`, reading the session through
      `offline/photo_session.py`. Per photo, each label is **recognised**,
      **rejected** (only sighting turned down with the right guess, so a
      threshold too strict) or **missed**, and each accepted card not on the
      labels is **wrong**; cards are compared by oracle id. A label the
      database cannot place stops the run with a suggestion rather than
      counting as a miss. The gate (98%, no wrong card, both in the config) is
      judged on the gate photos only, with 002, 011 and 013 scored apart.
      Written to `scoring/` in the session folder: `summary.txt` (what it
      prints, with each miss's note from its label file), `labels.csv`,
      `detections.csv` (every result, accepted or not: the tuning data), and
      one annotated JPEG per photo. An `image_scale` setting shrinks the photos
      first, for the 0.10 resolution question, and a **threshold sweep**
      re-judges the recorded results at other thresholds (approximate, since
      the search itself would have run differently).

      Beyond the wording: the annotated images also outline, in magenta,
      everything the card finder marked as face, so a miss shows whether the
      card was never found or found and rejected. And the recogniser's
      parameters moved into a shared `configs/card_recogniser.toml`, so the
      harness and the robot read the same values
      ([DESIGN 12](DESIGN.md#12-conventions-inherited-from-the-robot-project)).
      Writing the harness also showed the recogniser was not deterministic:
      k-means split merged blobs from OpenCV's global random state, so a photo
      could score differently depending on what ran before it. It is seeded
      now, with a test.

      **First scoring of `mat_photos_20261213_000028`:**

      - **Gate photos: 150 of 158 recognised (94.9%), 0 wrong. Not passed.**
        Kept apart: 16 of 33 (002 mat not found, 011 10 of 10, 013 6 of 8).
      - Correct cards at distance 8 to 58 (median 24), margin 22 to 78. The
        six wrong best guesses, all rejected, at 74 to 82, margins 4 to 22.
        No card was rejected with the right guess.
      - The sweep is flat: every maximum distance from 64 to 72 with any
        minimum margin up to 18 gives the same 150 and 0 wrong; 56 loses one
        card, 80 lets wrong ones through. **The thresholds are not what is
        missing the eight cards.**
      - The eight gate misses: Mana Leak in 005, 006 and 007, whose corner is
        under Burst Lightning; in 006 Animate Dead, Yawgmoth's Will and Dark
        Ritual; in 007 Yawgmoth's Will and Dark Ritual. The face outlines show
        why. Under the desk lamp the glared left side of the field is marked
        as one big face blob, swallowing Animate Dead and Yawgmoth's Will, and
        Dark Ritual's dark art is marked only in fragments too small to count
        as a card, so it is never searched. All of it is the card finder under
        glare, which is where 0.10 starts.

      **Then, the same day: overlapping cards are out of scope** (Marco: he
      lays every pack out himself). A label note starting with "not scored"
      now takes a card out of the score without letting its recognition count
      as wrong, and Mana Leak in layout 2 carries one. **Gate photos: 150 of
      155 (96.8%), 0 wrong.** The minimum blob area became a setting
      (`minimum_blob_area_mm2`), since it is what dropped Dark Ritual's
      largest fragment at 1160 mm². Lowered to 800 with Marco's yes: Dark
      Ritual is found in 006 and 007, those two photos take about 4 s longer,
      and **the gate photos reach 152 of 155 (98.1%), 0 wrong: the gate
      passes**, by one card. The three left are Animate Dead and Yawgmoth's
      Will under the lamp's glare.
- [x] **0.10 Decision point.** Review accuracy. Settle the open questions in
      [DESIGN.md section 13](DESIGN.md#13-open-questions) that phase 0 can
      answer empirically: **how much resolution recognition really needs**,
      by downscaling the 2592x1944 photographs until accuracy drops (the
      0.3MP arm camera this was first asked about was replaced during 0.7, see
      [4](DESIGN.md#4-physical-setup)); whether the lens needs calibrating out;
      headlight on or off; whether the glare sweep is needed at all;
      inset-crop percentage; hash size; margin threshold; and whether the mat's
      dark field is the right background or a mid-tone colour separates
      black-bordered cards better.

      **Done 2026-12-13.** Each question got its own scoring run of the 0.7
      photographs; the evidence is in DESIGN, where each answer sits.
      - **Accuracy: the gate passes**, 152 of the 155 gate cards, none wrong.
        The three misses are two cards a desk lamp washed out (photos 006 and
        007); nothing the hash or the thresholds could recover.
      - **Resolution: half** of 2592x1944, and down to a quarter scored the
        same. Recognition shrinks the photo itself (`processing_scale` in
        `configs/card_recogniser.toml`), the camera keeps capturing full size
        ([DESIGN 13](DESIGN.md#13-open-questions)). Shrinking also found the
        markers in the dim photo_002, so the photos kept apart went from 16 to
        26 of 33. It saves no time.
      - **Lens: no calibration**; cards match no worse towards the frame's
        edge ([DESIGN 13](DESIGN.md#13-open-questions)).
      - **Headlight: on** ([DESIGN 6](DESIGN.md#6-glare-handling)). Added to
        1.4, which now switches it on.
      - **Glare sweep: kept** as designed, not needed to pass the gate; only a
        real second pose can say whether it gets around a lamp
        ([DESIGN 6](DESIGN.md#6-glare-handling)). Dropped on 2026-12-19,
        before it was built: this arm cannot move the camera far enough.
      - **Inset 4% and hash 16 x 16**, unchanged; 2%, 6%, 8%, 12 x 12 and
        24 x 24 were all tried and none did better
        ([DESIGN 2.5](DESIGN.md#25-why-the-hash-finds-the-pose-08)).
      - **Thresholds 68 bits and a margin of 18** (distance was 64), in the
        same section.
      - **Dark field: kept for now**, the enrollment pass to decide; its one
        cost so far was Dark Ritual, which the smaller minimum blob found
        ([DESIGN 13](DESIGN.md#13-open-questions)).

      Beyond the wording: the scorer's own `image_scale` went, since the
      recogniser's `processing_scale` does the same and two would multiply.

## Phase 1: recognition on the robot

Recognition running on real hardware, with output to the touch panel. No
picking yet.

Reworded on 2026-12-08, after the robot code moved on during the pause: the
Jetson's Python and OpenCV, the drafting sub-mode and the touch panel. The
reasoning is in [DESIGN 7](DESIGN.md#7-signalling-the-pick),
[10.2](DESIGN.md#102-which-board-runs-the-recognition),
[10.3](DESIGN.md#103-drafting-is-an-exclusive-sub-mode-of-the-autonomous-mode)
and [11](DESIGN.md#11-tooling-and-python-versions).

- [x] 1.1 **Confirm the Jetson runs the CV**, as
      [DESIGN 10.2](DESIGN.md#102-which-board-runs-the-recognition) now
      expects, by timing the full pipeline on it at 2592x1944, on the 0.7
      photographs copied back to it, so no cards are needed. While at it,
      record the RDK X3's Python and OpenCV versions, which
      [DESIGN 13](DESIGN.md#13-open-questions) still lists as unchecked. Then settle the
      two rules [DESIGN 11](DESIGN.md#11-tooling-and-python-versions) left for
      this point: whether `runtime/` keeps the py38 floor, and which OpenCV
      major version the PC pins.

      **Done 2026-12-13.** The runtime, its configs, the hash database and the
      20 photographs were copied to a bench folder on each board
      (`~/mtg_cube_draft_bench` on the Jetson, run by the Jetson repo's venv;
      nothing installed) and timed photo by photo.
      - **The Jetson it is** ([DESIGN 10.2](DESIGN.md#102-which-board-runs-the-recognition)).
        A full pack of 15 in good light takes **8 to 13 s**, 12 cards 2.5 s,
        the glare photo 34 s: 3.9 times the PC on the same OpenCV. The RDK X3
        took 3.8 times as long as the Jetson.
      - **That misses the pacing budget** for the first picks of a pack, and
        **Marco judged it fine**: humans take longer than that over a full
        pack. The levers stay written down in
        [DESIGN 2.5](DESIGN.md#25-why-the-hash-finds-the-pose-08).
      - **The Jetson first recognised two cards fewer**, both on a gate photo,
        which would have failed the gate. The cause was OpenCV 5.1 against the
        PC's 4.13, not the ARM board (the PC on 5.1 did the same), and behind
        it a gap in the card finder: a blob two cards wide but with the area
        of one got its seed between the two. Fixed in
        `runtime/card_finder.py`, with a test; since then PC and Jetson give
        the same cards on every photo, and the gate still passes, 152 of 155.
      - **OpenCV pin: the PC moved to `opencv-python` 5.1**, the Jetson's
        build ([DESIGN 11](DESIGN.md#11-tooling-and-python-versions)).
      - **py38 floor: dropped**, Marco's call the same day. Everything is
        Python 3.12, `runtime/` included; ruff's py38 default, vermin and the
        3.8-style annotations went
        ([DESIGN 11](DESIGN.md#11-tooling-and-python-versions)).
      - **RDK X3:** Python 3.8.10, OpenCV 4.7.0, numpy 1.24.3
        ([DESIGN 13](DESIGN.md#13-open-questions)).

      Beyond the wording: the photographs were shrunk to half inside the
      recogniser, as 0.10 settled, and the RDK X3 was timed as well as the
      Jetson, so that the choice between them rests on a measurement.
- [x] 1.2 Wire `runtime/` into the Jetson repo as a git submodule. Its uv venv
      already has numpy and OpenCV. Deploying is a `git pull` on the Jetson
      plus running the tests there with its own interpreter, both over SSH.

      **Done 2026-12-13.** `mtg_cube_draft/` in the Jetson repo, next to
      `robot_link/`, on its `claude` branch. On the Jetson: `git pull`, then
      `git submodule update --init --recursive`; the suite, run from inside the
      submodule with the Jetson repo's venv, gives 293 passed and 3 skipped
      (`pypdf` is not there, nor is the downloaded cube data two tests check).
      Imported the way the drafting mode will, with the submodule folder on
      `sys.path`, it finds its own root rather than the Jetson repo's and
      recognises a photo in the same time as the 1.1 benchmark.

      Beyond the wording:
      - **This repo went public** (Marco, the same day): the Jetson clones
        anonymously, and the Jetson repo carrying it is public, as
        `robot_link` is. Nothing in it was private.
      - **The whole repo is the submodule**, since git cannot take a folder of
        one; only `runtime/` runs on the robot.
      - **The Jetson repo got a `pytest.ini`**, its first pytest setting: a
        run from its root would otherwise collect this repo's tests too, which
        cannot import from there (the package is one folder down) and stopped
        that run at collection.
      - **The hash database is copied, not pulled**, being gitignored: by
        `scp` into the submodule's `data/cube/`, again after every rebuild
        (`docs/jetson_setup.md` in the Jetson repo).
      - The test that needs `pypdf` skips itself where it is missing.
- [x] 1.3 New message types in `robot_link` (entering and leaving the drafting
      sub-mode, `pack_recognized`, and so on), placed the way the package is
      laid out by then: command channel messages in `protocol.py`, anything
      the touch panel shows or sends in `panel.py`. Commit and push in
      `robot_link`, then bump the submodule pointer in both robot repos.

      **Done 2026-12-13.** `robot_link` 614abeb: on the command channel,
      `set_draft_mode` (`active`, RDK X3 to Jetson, a state sent again on
      every connect) and `draft_look`; on the panel, the `draft_look` command
      and the `draft` status of the Jetson app (state, error, the last look's
      cards and the count of looks), plus what the HUD frames show while
      drafting. The flow is in
      [DESIGN 10.4](DESIGN.md#104-who-tells-whom-what). Bumped in the RDK X3
      repo (e1ed402) and the Jetson repo (04f5903).

      Beyond the wording:
      - **The command channel's messages went to a new `drafting.py`**, not
        `protocol.py`, which is framing only and names no command: the other
        commands are named by the handlers on each side.
      - **No `pack_recognized` or `pick_made`.** Everything that uses a result
        runs on the Jetson, the panel and the speech included, so nothing on
        the RDK X3 would read them
        ([DESIGN 10.4](DESIGN.md#104-who-tells-whom-what)).
      - **The trigger goes through the RDK X3**, as a panel command it forwards
        to the Jetson, rather than straight from the panel to the Jetson app,
        whose status server takes no commands (same section).
      - **The RDK X3 repo got its handler now, not in 1.4**: its panel server
        refuses to start when a panel command has no handler, so the bump alone
        would have stopped its main app. It forwards a look only in the drafting
        sub-mode (`SUB_MODE_DRAFTING`, named now, in the mode list from 1.4)
        and with the Jetson connected, with a test. The Jetson needed nothing:
        an unknown command there is logged and ignored.
- [x] 1.4 **Drafting sub-mode of the autonomous mode**, exclusive
      ([DESIGN 10.3](DESIGN.md#103-drafting-is-an-exclusive-sub-mode-of-the-autonomous-mode)),
      the vision tracking's sibling: the autonomous mode gets two sub-modes,
      vision and drafting (Marco, 2026-12-13). The RDK X3 tells the Jetson with
      `set_draft_mode`, also whenever the Jetson connects, and the Jetson
      publishes the `draft` status (1.3).
      Entering it switches the drive motors off, has the Jetson take the arm
      camera at 2592x1944, run the automatic focus sweep and lock the sharpest
      value ([DESIGN 4](DESIGN.md#4-physical-setup)), switch the headlight on
      ([DESIGN 6](DESIGN.md#6-glare-handling), added by 0.10), and load the hash
      database and draft state, and all
      of it stays up until the sub-mode is left, when the camera goes back to
      the Jetson app. No support for driving, vision tracking or the app's
      on-demand camera alongside it, the touch panel's HUD over the arm
      camera included: while drafting, the panel shows the drafting overlay
      instead. The "look and choose" trigger is a button on the touch panel,
      which already stays awake in the autonomous mode.

      **Done 2026-12-13**, run at the robot with Marco there. Commits:
      `robot_link` 12066bb (the mode and sub-mode names), the RDK X3 repo
      886bbb5 and 28b0477, this repo 72f75fa and af52943, the Jetson repo
      969e88e, f494374, 74eb230 and 230cbb1.
      - **RDK X3:** the mode `autonomous_vision` became `autonomous`, with the
        sub-modes `vision` (first, Marco's call: see
        [DESIGN 10.3](DESIGN.md#103-drafting-is-an-exclusive-sub-mode-of-the-autonomous-mode)
        for the risk it kept) and `drafting`. **Since 2026-12-20 `drafting`
        comes first** (Marco, same section; RDK X3 repo 3f21814). `DraftMode` (`draft_mode.py`)
        zeroes the wheels, switches the headlight on (and off on leaving only
        if it was the one that switched it on), and sends `set_draft_mode`
        on entering, on leaving and to every Jetson that connects. The vision
        agent works only in its own sub-mode. The OLED says
        "Auto: drafting, wheels off"; the Quest's select button cycles the
        autonomous sub-modes too.
      - **This library** got what the Jetson needed: the focus sweep
        (`runtime/focus_sweep.py`, `configs/focus_sweep.toml`),
        `Recognition.unread` (the cards seen but not read, for the red
        outlines) and `CardRecogniser.locate` (the mat alone, found the way a
        recognition finds it). Checked on the 0.7 photos: `unread` marks
        exactly the 6 cards missed on 4 of the 20, and nothing on the others.
      - **Jetson:** `DraftService` (`card_drafting/`) takes the arm camera
        from the app (`UsbCamera.reserve`), opens it at 2592x1944 as the 0.7
        session did (`configs/drafting.yaml`), runs the sweep and loads the
        database on entering; a look is a fresh capture and a recognition.
        The command handlers only queue: they run on the command channel's
        receiver thread, and a recognition takes seconds. It publishes the
        `draft` status, and while drafting the panel frame server sends its
        stills (the capture with the cards read outlined in green and the
        unread ones in red) instead of the camera's.
      - **Touch panel:** a drafting screen replaces the eyes and the HUD in
        the sub-mode: the still, the state, a LOOK button and the names the
        last look read. Deliberately plain: the warped view of the mat and
        the pick's name strip are 1.6.
      - **The draft state is not loaded**: there is none before phase 3.
      - **The arm pose came forward from 1.5** (replaced on 2026-12-19 by
        pose A, for the robot on the table with no box: see 1.5). The first
        run at the robot showed the camera looking at the room: outside the arm sub-modes the
        RDK X3 keeps the arm folded, so without a pose of its own the drafting
        could not see the mat. Entering the sub-mode now moves the arm to the
        drafting pose (`configs/draft_mode.yaml` in the RDK X3 repo, 5 servo
        angles) before the Jetson is told, and leaving folds it. Marco aimed
        the arm and stored it on a controller memory slot; the angles were read
        off the servos with the app stopped. A stored slot now also prints its
        angles, so recording it again is: aim, hold the slot, copy the angles.
        It is a pose of the robot, not of a draft: the robot is parked to fit
        it ([DESIGN 10.3](DESIGN.md#103-drafting-is-an-exclusive-sub-mode-of-the-autonomous-mode)).
      - **The run at the robot**, 5 cards on the mat: from the user-controlled
        mode through vision into drafting, the arm to its pose, the headlight
        on. The first frame did not show the mat (the camera's own focus at
        opening, as in the 0.7 session), so the sweep went over the middle of
        the frame (245), found the mat and swept again over it: **focus 250**,
        the very value the 0.7 photographs were taken at; ready **32.5 s**
        after entering (about 15 when the first frame finds the mat). LOOK on
        the panel: **all 5 cards named correctly, none unreadable, in 4.9 s**,
        outlined in green on the panel. Leaving: the arm folded and the camera
        went back to the app. Earlier, the Jetson service alone with no mat in
        view: a sweep 11 to 14 s, a look 0.5 to 0.8 s.
      - **The panel lists the cards as its picture shows them**, rows from the
        top and each from the left, not alphabetically, which read as random
        order at the robot (Marco). Checked on a 0.7 photo: three rows of five.
      - **The focus is set over the mat or not trusted.** With nothing in
        view the sweep measured noise (the same sharpness from 0 to 800) and
        settled on 475. So a mat not found on entering gets a sweep over the
        middle of the frame and a second look, and if it is still missing,
        the first look that finds it sweeps over it and reads again
        ([DESIGN 4](DESIGN.md#4-physical-setup)).
      - **1.5 no longer waits for the autofocus**, since the focus is locked
        here: its settling only has to cover an arm that has just moved.
- [x] 1.5 **Parking guidance on the touch panel**, for the robot standing on
      the table at its edge, with no box, the arm in pose A
      ([DESIGN 4](DESIGN.md#4-physical-setup)). Reworded 2026-12-19 with
      Marco. It was "frame capture and the adaptive glare sweep": the sweep is
      dropped, since this arm cannot move the camera far enough to move a
      reflection off a card ([DESIGN 6](DESIGN.md#6-glare-handling)), and the
      wait for a camera still swaying after a move goes with it, since the arm
      no longer moves between looks.
      - **Done 2026-12-19:** the measurements that settled it, three poses
        tried at the robot with a full pack (15 of 15 from each), and pose A,
        `[91, 70, 64, 0, 91]`, set as the drafting pose in the RDK X3 repo's
        `configs/draft_mode.yaml` (bc75b4d, pulled and the app restarted).
        Confirmed the same day: Marco entered the sub-mode, the arm went to
        pose A, the focus sweep found the mat at once (240) and the drafting
        was ready 19.8 s after entering; two looks, asked through the RDK X3's
        panel endpoint as LOOK asks, read 15 of 15 in 4.0 and 4.9 s, and the
        panel showed them outlined in green.
      - **Built 2026-12-19, waiting on Marco's parking test:** the guide is
        `runtime/parking.py` with `configs/parking.toml` (f6e90e1), the
        `parking` drafting state in `robot_link` (2c08905), and in the Jetson
        repo the live view, the panel's instruction, LOOK while parking and
        the kept focus (a0f502f), then no settle when the camera opens at the
        kept focus (336245c). On the robot, the same day: the mat live on the
        panel 1.4 s after entering, "Parked well" on the first frame, parked
        at 2.4 s, one sweep, ready at 17.0 s. Two departures from the wording
        below, reasons in [DESIGN 4](DESIGN.md#4-physical-setup): the advice
        is the library's own guide, which predicts each move through the
        homography and needs only two markers, not `aim_camera.py`'s; and
        "parked" holds for 1 s of frames (`parking_hold_seconds` in the
        Jetson repo's `configs/drafting.yaml`).
      - **Done 2026-12-19, Marco at the robot:** he started it off by several
        centimetres and turned, and parked it by the panel alone: the
        instructions made sense and were "quite accurate", and it ended
        parked well, reading 15 of 15. Two fixes came out of it (3e08313,
        robot_link f2d0d32). LOOK tapped while only half the mat was in view
        ended the parking for good: the mat was not found, so no sweep, and
        every look after it found no mat, until he left and re-entered. Now a
        look that cannot see the whole mat brings the parking back, then the
        sweep; Marco chose that over a PARK button to re-check on demand
        ([DESIGN 4](DESIGN.md#4-physical-setup)). And with the mat at the
        edge of the view the instruction flipped between "no mat in sight" and
        a move frame after frame; a new one now shows only once it has held
        for 0.5 s (`parking_steady_seconds`). Deployed and an ordinary look
        checked the same day; the return to the parking is tested on the PC
        and still to be seen at the robot.
      - **Original to do:** when the sub-mode is entered, before the focus sweep, the
        drafting screen shows the arm camera live with the mat's outline and
        one instruction at a time (left or right, closer or further, turn),
        worked out from the markers as `scripts/aim_camera.py` in the Jetson
        repo already does, until the mat sits in the frame with room to spare
        (a threshold in config). Then the sweep and the looks go on as in 1.4.
        A robot already parked well gets its OK at once, so the common path
        loses nothing. Done when Marco can park the robot by the panel alone.
        A base turn that centres the mat on its own is the fallback if parking
        by hand proves fiddly; pose A's room should make it unnecessary.
      - **Mat on screen in 2 to 3 s** (added 2026-12-19, Marco): the parking
        view is the camera live from the moment it opens, before any focus
        sweep, so the drafting screen shows the mat 2 to 3 s after entering
        instead of 15 to 30 s. A re-entry that day took 30 s: the camera's own
        focus at opening missed the mat, so two sweeps ran, 13 s each.
      - **One sweep, not two** (added 2026-12-19, Marco): the camera opens at
        the focus the last sweep found, which the Jetson app keeps across
        drafts and restarts, so the first frame already sees the mat and only
        the sweep over it runs. The value is measured, never typed into a
        config ([DESIGN 4](DESIGN.md#4-physical-setup)). The sweep over the
        middle of the frame stays for when there is no last focus yet.
- [x] 1.6 The drafting view on the touch panel
      ([DESIGN 7](DESIGN.md#7-signalling-the-pick)): the mat seen from above,
      warped with the recogniser's own homography to the screen's full height,
      a thin outline on every card recognised and a red one on any it could not
      read, and on the right a strip for the pick's name (2.5). Reworded
      2026-12-13 with Marco: first planned as the raw frame with each card's
      name and confidence on it, which are unreadable at 13x18 mm a card; they
      go in the draft log instead (3.5). `robot_link/panel.py` still calls the
      drafting frames "its capture with the recognised cards outlined": bring
      it in line here, along with who draws the name strip, the Jetson in the
      frame or the panel from the `draft` status.
      - **Done 2026-12-19, Marco at the robot**: a look showed the mat from
        above on the panel, 15 cards read and none unreadable, the picture
        about 0.4 s after the reading; a LOOK with the mat out of view brought
        the parking back, as 1.5's re-parking meant it to. Built the day
        before while the robot was off, charging: the Jetson warps each still to the mat seen
        from above, 1024 px across the A3 sheet, with its thin outlines
        (Jetson repo 06a7ec9, `top_down` in `card_drafting/draft_service.py`).
        On a 0.7 session photo it put every outline on its card, square-on,
        the far edge at the top as the camera sees it. Settled here: the panel
        draws the strip from the `draft` status, as since 1.4, and only the
        picture comes from the Jetson (`robot_link` 3d6d9e7 says so); the
        names list follows the picture's rows, now worked out in mat
        millimetres. The parking stays the raw camera view, and a look that
        finds no mat shows the raw capture. The pick's name in the strip and
        its thick outline on the picture wait for 2.5.
- [ ] 1.7 **Enrollment mode.** Scan the physical cube in batches of 30 to 40 and
      report only the unmatched cards. Hand-label those and append them to the
      database. See [DESIGN.md 3.1](DESIGN.md#31-enrollment-pass). This is the
      real validation of the whole recognition stack. **[M]** for feeding the
      cards; Claude runs the scans over SSH, reports the unmatched cards and
      drafts their labels from the photographs, as in 0.7, for Marco to check.
- [ ] 1.8 **A second look, pulled back, for cards glare leaves unread**
      ([DESIGN 6](DESIGN.md#6-glare-handling)). When a look leaves a card
      unread, the arm moves the camera about 9 cm back at the same tilt
      (`[91, 134, 0, 0, 91]` on the model), looks again, keeps each card's best
      match across the two looks, and goes back to the drafting pose. Only if
      1.7 or real drafts show that glare costs cards. It starts at the robot,
      **[M]** for watching the arm: the arm clears the Jetson head in that pose,
      the focus from pose A holds there, and a card washed out by a lamp low at
      the side, as in photo 006, reads from it. **Reworded 2026-12-20** (Marco):
      it was an OCR close-up (the arm moves in, OCR reads the title line), which
      from the table's edge can neither get close enough for OCR nor move a
      reflection off a card
      ([DESIGN 2.2](DESIGN.md#22-why-not-ocr-as-the-primary-recogniser)).

## Phase 2: picking

- [x] 2.1 `pick(pack, pool, pack_num, pick_num) -> card` interface.
      **Done 2026-12-19**: `PickEngine` in `runtime/pick_engine.py`. Cards are
      **oracle ids**, not names, in and out: the recogniser names the cube's 20
      double-faced cards differently from the cube list
      ([DESIGN 8](DESIGN.md#8-pick-engine)).
- [x] 2.2 Static pick-order engine: `card_name -> rating` CSV, highest rating in
      pack, plus a small colour-commitment bonus from the pool.
      **Done 2026-12-19**: `PickOrder`, parameters in `configs/pick_engine.toml`.
      The CSV is `configs/pick_order.csv`, committed, with the colour identity
      and the oracle id beside each name and rating; `offline/build_pick_order.py`
      writes it from the cube list and CubeCobra's draft Elo. The bonus is up to
      0.1 of the rating range, scaled by how many coloured cards are drafted (full
      at 10); in simulated drafts it takes the share of picks in the robot's two
      main colours from 46% to 59% ([DESIGN 8](DESIGN.md#8-pick-engine)).
- [ ] 2.3 [M] Produce the pick-order ratings for the cube. Into
      `configs/pick_order.csv`'s rating column, which holds Elo until then (2.2).
      `build_pick_order.py` overwrites the table, so once the ratings are
      hand-made, a rotation needs it to keep them rather than start again from Elo.
      On another scale than Elo's, `high_value_rating` in `configs/pick_engine.toml`
      changes with them ([DESIGN 7](DESIGN.md#7-signalling-the-pick)).
- [x] 2.4 Say the pick out loud over the existing audio bridge (port 65435),
      from a clip recorded ahead for its card, and nothing when there is none
      yet. **[M]** for recording the clips, a few at a time, in pick-rating
      order (2.3): Gemini TTS's free tier cannot say a draft's picks live
      ([DESIGN 13](DESIGN.md#13-open-questions), Marco 2026-12-13).
      **Recording is a script since 2026-12-15:** `offline/record_card_clips.py`,
      run once a day from the IDE, spends every free key's quota (keys in the
      gitignored `.env`) and resumes where it stopped, into `data/voice/cards/`
      plus the manifest `data/voice/card_clips.json`. It goes by CubeCobra Elo
      until 2.3's ratings exist ([DESIGN 7](DESIGN.md#7-signalling-the-pick)).
      It stops early when the model is overloaded (6 of the last 10 requests),
      and writes every failed request to `data/voice/api_errors.log`.
      Still to do here: copying the clips to the Jetson and playing them.
      - **Done 2026-12-20, Marco at the robot**: a look that picked Sol Ring
        said "I pick Sol Ring" right after the picture. The clips are copied
        by hand into the Jetson's submodule, `data/voice/cards` (the Jetson
        repo's `docs/jetson_setup.md`); 103 of 540 so far, the rest said as
        they are recorded and copied. `runtime/card_clips.py` refuses a clip
        the speaker would play wrong. The clip shares the voice's queue to
        the RDK X3 (Jetson repo 3205ee3), so it plays whether the voice is
        on or off ([DESIGN 7](DESIGN.md#7-signalling-the-pick)).
- [x] 2.5 Show the pick in the drafting view (1.6): a thick outline in its own
      colour, and its name in large type in the strip on the right. The
      primary signal ([DESIGN 7](DESIGN.md#7-signalling-the-pick)).
      - **Built 2026-12-19, waiting on a look seen on the robot's panel** (the
        robot was charging): a look that sees the whole mat and reads every
        card asks `PickOrder` for the pick, with an empty pool until 3.1.
        The still outlines it thick in cyan (`robot_link.panel.PICK_COLOUR`),
        and `last_look.pick` names it for the strip, which writes it under
        LOOK in the largest of three sizes that holds it whole (Jetson repo
        0c52c5e, `robot_link` 7232ff3). On a 0.7 session photo it picked Sol
        Ring, the pack's best by Elo. Deviation: no pick while a card could
        not be read, which brought 2.6's panel half along
        ([DESIGN 7](DESIGN.md#7-signalling-the-pick)).
      - **Done 2026-12-20, Marco at the robot**: every look that read all 15
        cards picked Sol Ring, outlined thick in cyan on the picture and
        written large in cyan under LOOK; every look with a card face down
        (14 read, 1 unreadable) gave no pick. The deploy needs the panel
        service restarted as well as the main app: with only the main app
        restarted, the outline showed and the strip did not. The same session
        saw the new parking: "back about 19 cm" then parked, and "about 5 cm
        to its left" then parked.
- [x] 2.6 Refuse-to-guess path: instead of picking blind, the unreadable card
      outlined in red and a line on the panel saying so, spoken too once its
      one fixed clip is recorded.
      **Panel half built with 2.5** (2026-12-19): no pick, and the strip says
      "No pick: cannot read the card in red". Left: the spoken line, once
      the clips play (2.4).
      **Spoken half built 2026-12-20**: the recorder's config has fixed
      notices besides the cards, recorded first into `data/voice/notices`,
      and `cannot_read`, "I can't read every card. Check the ones in red.",
      is said on a look that sees the whole mat but cannot read a card
      (Jetson repo e7f7d46). Waiting on the next daily recording run (every
      key's quota was spent that day), the copy to the robot, and a look
      with a card face down heard at the robot.
      **Done 2026-12-20**: recorded and copied, and heard at the robot on a
      look with a card it could not read.
      **Amended 2026-12-20 (Marco)**: it asks once. LOOK again at the same
      pack with the card still unread picks from the cards read, so a card
      that never reads does not stop the draft
      ([DESIGN 7](DESIGN.md#7-signalling-the-pick)). Jetson repo b7225dd.

## Phase 3: draft state machine

- [x] 3.1 Track pool, pack number, pick number.
      **Built 2026-12-20, waiting on a draft seen at the robot**:
      `runtime/draft_state.py` places every whole-mat look by its card
      count (the same = that pack again, fewer = the next pick, more = a
      new pack), a pick joins the pool when the next pack is seen, and the
      pick engine gets that pool and the numbers. The strip shows "Pack 1 ·
      pick 3" above the pick. A new draft at every entering of the
      sub-mode (Marco, 2026-12-20). Jetson repo b693449, `robot_link`
      35b3ff5 ([DESIGN 9](DESIGN.md#9-draft-state)).
      **Done 2026-12-20**: at the robot, with one player set (3.3), a
      pack taken down a card at a time went pick 1, 2, 3 with the pool
      growing by each pick.
- [x] 3.2 Pack boundary inference from card count (`count > previous_count`
      means a new pack), plus an explicit long-press for "new draft".
      **The count rule came with 3.1** (2026-12-20). **The new draft is
      built, waiting on the robot** (2026-12-20): two taps on NEW DRAFT, at
      the foot of the drafting strip, rather than a long-press (Marco's
      choice: the panel's own way of confirming, [DESIGN 9](DESIGN.md#9-draft-state)).
      Entering the sub-mode still starts one as well. Jetson repo c997feb,
      RDK X3 repo 5e51b3b, `robot_link` 9efced4.
      **Done 2026-12-20**: NEW DRAFT tapped twice at the robot emptied
      the pool, the next look placed from scratch.
- [x] 3.3 Singleton constraints fed back into recognition: exclude already-drafted
      cards from the candidate set, forbid duplicates within a pack.
      **Built 2026-12-20, waiting on the robot**, wider than worded, from
      Marco's question whether the draft should check rather than assume:
      each pack known by its cards (singleton: a shared card is the same
      pack), the players set on the panel until the first look, the pack
      due back checked card by card, and a count, a card already drafted
      or in another pack, or a pack back early or late made a doubt: no
      pick, the reason on the panel, a notice said, and the same look
      again confirms it (Marco's choice). Not hard filters as worded: a
      doubt is shown, never acted on, since a conflict does not say which
      read is wrong; but a card not read gets a second search among the
      cards expected ([DESIGN 9](DESIGN.md#9-draft-state)). Jetson repo
      9cc0e50 and 8bff0eb, RDK X3 repo 4929573, `robot_link` f232a37.
      Deployed 2026-12-20; the first tests found a card swapped into the
      pack on the mat going by unseen, and the players not following the
      taps while parking: fixed in ae3bd0a and Jetson repo 6388c34.
      **Done 2026-12-20**, with those deployed (Jetson repo 53e9741): at
      the robot, with eight players LOOK again after taking the pick out
      said it already picked; a card covered, a card of the pool put back
      and a pack short of a new one's count were doubts; the same doubt
      twice went on; and the players followed the taps while parking.
- [x] 3.4 Correction path: a "that's wrong" input (a touch panel button)
      that re-runs recognition or lets a human fix the pool.
      **Built and deployed 2026-12-20, waiting on a test at the robot**,
      as UNDO rather than either (Marco's choice): two taps at the
      strip's foot take the draft back to before the last look placed
      (its pick, the pool, the numbers), the next look judged afresh;
      again, the look before. Re-running recognition was already LOOK
      again, and a pool fixed by hand means naming cards out of 540 for
      rare errors ([DESIGN 9](DESIGN.md#9-draft-state)). `mtg_cube_draft`
      cf177bf, `robot_link` 090041c, RDK X3 repo 370d6b3, Jetson repo
      e55072e.
      **Two more from Marco's first looks at it** (2026-12-20, Jetson repo
      b7225dd, `robot_link` 034c134): LOOK again after a card it cannot
      read picks without it (2.6, amended), and the names on the picture's
      cards, toggled by a tap on it, with the app now behind an X beside
      DRAFTING ([DESIGN 7](DESIGN.md#7-signalling-the-pick)).
      Marco's looks at these found one gap, fixed the same night: with one
      player, a card taken out of a pack the robot made no pick from went
      to the next pick unwarned and lost this one; now it is a doubt, as
      with more players ([DESIGN 9](DESIGN.md#9-draft-state)).
      **Done 2026-12-21**: at the robot, with one player, that card taken
      out was "I count 12 cards, I expected 13.", and put back, the draft
      went on.
- [x] 3.5 Draft log persisted to disk, so a crash mid-draft is recoverable.
      With every capture and each card's name, distance and margin, for
      debugging from the PC, since the panel does not show them (1.6).
      **Built 2026-12-20, waiting on the robot**: each draft a numbered
      folder in `data/drafts` (`runtime/draft_log.py`), with the draft
      state after every change (`DraftState.to_dict`, the looks UNDO can
      take back included), a JSON line per look with every card's
      distance and margin, and each look's capture. Recovery is wider
      than a crash, Marco's choice: entering resumes the last draft if
      it still has picks left (`rounds` added to `draft_state.toml`) and
      changed within 3 hours, and the panel says "Resumed"; NEW DRAFT
      ends a draft for good ([DESIGN 9](DESIGN.md#9-draft-state)).
      `mtg_cube_draft` d73bcaa and f719675, `robot_link` 49d8a62, Jetson
      repo f2a970d, RDK X3 repo 4db55d2.
      **Done 2026-12-21**: Marco left mid-draft and entered again, and the
      draft was resumed; NEW DRAFT ended it and the next look started
      another. `robot_main` restarted mid-draft resumed too, the panel
      saying so, and UNDO takes the looks back from the states the robot
      kept (tried on the PC). The two drafts' logs and photographs match
      the looks, but for one: a guess across two read cards counted as a
      13th card on a mat of 12, so the pack passed for the one before and
      its pick was dropped. Fixed in 53a699c, deployed with Jetson repo
      e2b6427; that photograph now gives 12 cards on the Jetson, and the
      draft gone over on the PC keeps the pick.

## Phase 4: real draft bot

- [x] 4.1 Investigate how CubeCobra's draftbot can actually be invoked. Prefer
      running the model locally over a network call mid-draft.
      **Done 2026-12-20, on the PC**: locally, and in numpy alone. The bot is now
      a small network (an encoder of the pool and a draft decoder, three dense
      layers each) whose weights CubeCobra publishes, anonymous, at
      `assets.cubecobra.com/model/<version>/`; the served version was
      `20261111-134940`. Cut down to the cube's 540 cards, all of them in its
      vocabulary, it gives the same logits as the whole model: 3.5 MB, 0.1 ms a
      pick, no TensorFlow. It matches CubeCobra's own reference outputs, and in
      simulated drafts it stays in its colours more than `PickOrder` does with
      no bonus of its own ([DESIGN 8](DESIGN.md#8-pick-engine)). The spike's
      scripts were not kept; 4.2 builds the real ones.
- [x] 4.2 Implement it behind the phase 2.1 interface.
      **Done 2026-12-20, on the PC**: `runtime/draft_model.py` (`DraftModel`),
      chosen by `engine` in `configs/pick_engine.toml`, still `pick_order`; and
      `offline/build_draft_model.py`, which downloads the served version into
      `data/draft_model/<version>/`, refuses a graph it does not recognise or a
      model off its `parity.json`, and writes `data/cube/draft_model.npz`.
      Marco's two calls ([DESIGN 8](DESIGN.md#8-pick-engine)): the weights stay
      out of git, copied to the robot like the hash database; and a card the
      model does not know is scored from its pick-order rating, placed on the
      model's scale by its percentile among the known cards of its colours,
      which measured meaningful (94% of picks kept, 88% ranked last), though a
      brand-new card's CubeCobra Elo says little, so a rating by hand is what
      makes it count. Built for the current cube: 540 of 540 cards known,
      3.6 MB, 0.1 ms a pick.
- [x] 4.3 Compare against the static list on recorded packs before switching the
      default. The drafts 3.5 keeps (`data/drafts`, each look's cards and pool)
      are the recorded packs. Switching is then: `engine = "draft_model"`, the
      Jetson app building its engine with `pick_engine.from_config()` instead of
      `PickOrder.from_config()`, `draft_model.npz` copied into the submodule's
      `data/cube/`, and that copy added to `docs/jetson_setup.md` in the Jetson
      repo beside the hash database's.
      **Switched 2026-12-21, without the comparison** (Marco): the engine is
      CubeCobra's draftbot, with the pick order kept for a card it does not
      know ([DESIGN 8](DESIGN.md#8-pick-engine)). Switching was as above, and a
      test now checks that the model built on the PC knows every card of the
      pick order. `mtg_cube_draft` f944e15, Jetson repo de9c439.
      **Deployed 2026-12-25**: the model's file copied to the Jetson, where
      `pick_engine.from_config()` loads it (no card unknown, 1.6 ms a pick),
      and `robot_main` restarted. Marco picked a few cards with it at the
      robot the same night, and it worked.

## Phase 5: arm pointing

Optional, and last: theatre on top of the panel and the voice, which stay the authoritative
signal ([DESIGN 7](DESIGN.md#7-signalling-the-pick)). **Reworded 2026-12-20** (Marco): from
the table's edge the arm cannot reach over the mat
([DESIGN 2.2](DESIGN.md#22-why-not-ocr-as-the-primary-recogniser)), so it points from where the
robot stands, and it aims by what the camera sees rather than by a calibration. The tasks
were: 5.1 hand-eye calibration (the camera to the arm's base), 5.2 point at the chosen card,
5.3 an accuracy check at the cards' ~7 cm spacing.

- [ ] 5.1 **Aim by feedback.** The camera looks along the arm's last link, so pointing at a
      card is bringing it to the centre of the frame. A first move from where the card sat in
      the look's frame, then the base turn and the tilt corrected from each frame's markers
      until the card's centre is at the frame's centre. On the pinhole model every card keeps
      at least two markers in view when aimed at. A hand-eye calibration only if feedback
      proves too slow or unsteady. Each correction is a command from the Jetson to the RDK X3.
- [ ] 5.2 Point at the pick once it is on the panel and spoken, and go back to the drafting
      pose before the next look.
- [ ] 5.3 **Can a person tell which card it points at?** Columns are 7 to 10 degrees apart in
      the base turn, rows only 6.5 to 9 in the tilt, and depth along a pointing gesture is
      what people read worst. **[M]**: people at the table name the card it points at. If the
      rows do not read, it can still point out the column and leave the rest to the panel.

---

## Risks

- **Sleeve glare** is the main practical risk. Mitigated by matte sleeves,
  diffuse lighting with no lamp low at the side of the mat, the headlight, and
  the red outline of 2.6, so a person moves the lamp or the card and looks
  again. The side-to-side sweep was dropped, since this arm cannot move the
  camera sideways far enough; if 1.7 shows glare costs cards, a second look
  from a pose pulled back from the mat (1.8) moves a reflection about 5 cm
  ([DESIGN 6](DESIGN.md#6-glare-handling)). Phase 0 measured it: the gate's
  three misses of 155 were all under a desk lamp low at the side.
- **Custom-art proxies** would be invisible to a Scryfall-derived database.
  Mitigated by the enrollment pass, which finds them explicitly.
- **Draft pacing.** Eight humans will not wait patiently. The per-pick ritual
  must be "drop pack on mat, press button" and nothing more. Budget a few
  seconds. **1.1 measured 8 to 13 s** for a full pack on the Jetson, a few
  seconds only from about 12 cards down. Marco judged that fine (2026-12-13),
  since humans take longer over a full pack; the levers, if it ever is not,
  are in [DESIGN 2.5](DESIGN.md#25-why-the-hash-finds-the-pose-08). From the
  drafting pose without the box a full pack took **3.2 s**, and as long from a
  steeper pose next to it, against 8 to 12 s from a flatter view at the same
  table (2026-12-19, one or two runs each)
  ([DESIGN 4](DESIGN.md#4-physical-setup)).
- **Pick quality.** Cube draftbots are mediocre by human standards and the table
  will notice. Acceptable, this is a demo, not a competitor.
- **State desync.** One misrecognition corrupts the pool for the rest of the
  draft. Mitigated by announcing every pick and by the phase 3.4 correction
  path.
