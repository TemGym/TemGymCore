---
name: readable-python
description: How Python code, comments, docstrings and notebooks are written in this repository so a scientist can read them top to bottom. Use it before writing or editing any .py file or notebook here, and when reviewing one.
---

# Readable Python

The reader is a physicist who knows Python, NumPy and electron optics, has not seen the
conversation, and reads the file from the top. Code is done when that reader can follow it
without asking what a name, a number or a step is for.

The sources, in order when they disagree: this file, `CONTRIBUTING.md`, PEP 8, PEP 257,
the numpydoc docstring guide, the Google Python Style Guide (its sections on comments and
naming). `ruff` settles formatting; do not argue with it.

## Code

1. **Straight-line first.** A script or notebook cell reads as the steps of the calculation,
   in order. No class, wrapper, registry, config object or helper layer until the same code
   has been needed in three places.
2. **A function earns its place** by being called more than once or by naming a real step of
   the physics. A function called once, whose body is shorter than its docstring, is inlined.
3. **Names say the physical quantity**, with the unit where it is not SI or not obvious:
   `camera_length_m`, `kick_px_per_dac`, `cl3_dac`. No `tmp`, `data2`, `res`, `helper`,
   `process`, `handle`. Loop letters `i`, `j`, `k` and the field's symbols (`f`, `z`, `theta`)
   are fine.
   A name for a list, a collection or a step says what it holds or does, in the words of a
   microscopist. `MAG_SELECTORS` says more than `ROWS`, `VALUES_TO_RESET` more than
   `CHANGES`, and `values_at_start` more than `start`. Software words such as `snapshot`,
   `adapter`, `endpoint`, `handler`, `manager` and `normalized` give way to plain ones.
4. **Every literal number has a name or a comment with its source**: measured (where, when),
   from a document (which), or chosen (why this and not ten times more).
5. **One way to do each thing.** Use what the file and the library already use; look before
   writing a mechanism. No dependency is added without asking.
6. **No defensive code for cases nobody has hit**: no try/except around code that cannot
   fail, no `isinstance` ladders, no optional arguments nobody passes.
7. **Line length 100**, imports at the top in three groups (standard library, third party,
   this package), no unused imports or variables, no commented-out code.
8. **Delete rather than keep.** A superseded function or cell is removed in the same change;
   git has the old one.
9. **No index tricks.** `"xy".index(axis)` or `'xy'[direction[1]]` hides what changes. Name the
   directions once (`X, Y = np.array([1, 0]), np.array([0, 1])`) and write `tiltbal + 100 * X`.
10. **No nested functions that share state.** A helper inside a function, which changes the
    outer function's variables through `nonlocal`, is hidden state. Make it a plain function
    with its arguments in view, and return what it found.
11. **Rewrite a function when it gains its third special case.** A function can grow by
    patches: a probe here, a limit there, a fallback for each failure. Rewrite it around the
    steps an operator would take, in their words. Then the special cases that are still needed
    come back one at a time, each with a test that needs it.
12. **Limits are `MAX_` and `MIN_`.** Write `MAX_STEPS` and `MAX_ROUNDS`, not `MOST_STEPS`. A
    trial step is a `TRIAL_` value, and a value that is good enough is a `GOOD_ENOUGH_` value.

## Comments

A comment says what the code cannot: **why** it is this way, **where a number came from**,
**what would go wrong** if it were changed, or **what the physics is**. It is written for
someone reading the file a year from now.

Never write:

- a restatement of the line (`# loop over the lenses`, `# compute the misfit`);
- the story of the session (`# changed from 32768`, `# new version`, `# fixed`, `# as discussed`,
  `# now uses`); history belongs in the commit message;
- section banners of dashes or equals signs; a blank line and one plain sentence do it;
- a comment on every line; most lines need none;
- hedges and praise (`# simple helper`, `# robust`, `# note that`, `# importantly`).
- the IDs of the design documents (`E10`, `R15`, `Q20`, `stage 8`) and dates, in comments,
  docstrings and printed text of a script; say the plain reason, and keep a date only where
  it is the source of a number;
- a range of numbers that the comment does not explain: `range(9, 25)` needs "magnification
  selectors 9 (X15k) to 24 (X500k)".

### How a comment is worded

Comments, docstrings and notebook markdown cells follow the `clear-writing` skill. It adds
six constructions to avoid, from a study of what makes AI-written text hard to read. They also
follow the structural rules of Simplified Technical English (ASD-STE100, as in the `asd-ste100`
skill, strict mode). The rules:

1. **Full sentences.** Each sentence has its subject, its verb and its articles, and ends
   with a full stop. No fragments, no dropped words.
2. **One idea per sentence.** At most 25 words. Two ideas are two sentences.
3. **Active voice, simple tenses.** "The fit holds CM constant.", not "CM is held constant"
   and not "CM has been held constant".
4. **No semicolons, and no colon or dash that joins two statements.** Write two sentences.
5. **No rhetorical shapes.** No "X, not Y", no "not just X but Y", no "hence", "thus",
   "note that", "simply". State the fact.
6. **One name for one thing**, the same name the code uses. If the variable is
   `field_length`, the comment does not say "width" or "extent".
7. **No two-word verbs** ("set up", "work out", "end up"). Use the one plain verb.
8. **A verb, not a noun made from a verb.** "The fit adjusts CL3.", not "The fit performs
   an adjustment of CL3."
9. **No more than three nouns in a row.**
10. **Keep the doubt the facts have.** "may", "about" and "is not known" stay. A comment
    does not state as fact what was only assumed.

Write:

```python
# Each lens has its own middle DAC value. With one value for all lenses, the fit cannot
# separate the middle value from phi_a.
MIDDLE_DAC = (32768.0, 32768.0, 32768.0, 31593.0, 43363.0, 31047.0, 61029.5)

# No measurement gives the field length of CM. Lengths from 2 mm to 10 mm fit the measured
# focus curve equally well. This model uses 5 mm.
CM_FIELD_LENGTH_M = 5e-3

# The image rotation increases in proportion to the lens current. The lens power increases
# in proportion to the square of the lens current (Busch).
power = theta**2 * phi / w
```

Not:

```python
# Set the middle DAC values
# 5 mm is a choice, not a measurement: anything from 2 to 10 mm fits the focus curve equally.
# Rotation is linear in excitation, focusing power quadratic (Busch), hence theta**2.
```

When code changes, read its comments again and change them with it. A comment that is no
longer true is deleted.

## Docstrings

- Public functions and classes in `src/`: numpydoc, with units for every argument and
  return value (`CONTRIBUTING.md`).
- Functions in notebooks and scripts: one sentence saying what goes in and what comes out,
  with units, at most three lines of text. No `Parameters` block for a three-line function.
- The first line is a full sentence in the imperative or a plain statement, ending in a full
  stop. It does not repeat the function's name.

### Short, and about the physical things

The reader wants to know what a function or a script does to the microscope. How the code does
it belongs in a one-line comment beside the line that needs it, or nowhere when the code says it.

- **Say what it does.** A docstring does not narrate the algorithm step by step.
- **Name the physical thing.** Write "CLA2 goes to +2000 and -2000 units", not "a wobble of
  ``wobbled``". An argument's name in a sentence is not English. Give one concrete example with
  real names when the arguments are general.
- **Length budgets** (lines of text). A function's docstring in a script or notebook: three. A
  comment block: four. A script's module docstring: twenty lines. A notebook markdown cell: ten
  lines, the first cell excepted. A longer text is two things, or it says the how.
- **Names of numbers** say the quantity: `SUCCESS_FRACTION = 0.9`, not `SHRINKING = 0.9`.
- **Names of functions** are a verb with its object: `change_setting_keeping_beam_centred`, not
  `turn_to`; `centre_beam_again`, not `centre`. The verb is the one the field uses (adjust,
  minimise, centre). Vague verbs (turn, do, perform, process) say nothing. A name that needs its
  docstring to be understood is too short. So is an argument named `measured` or `watched`: name
  what it measures, such as `measure_misalignment`.
- **Name who does what to what.** Each sentence names the setting that changes (TiltBal), the thing
  that moves (the beam), and where (on the SightX). No "one axis of a balance", no "it" whose
  thing the reader must guess, no "until tilting the beam does not move it".
- **No labels for the steps of the code.** "The check", "the test", "the measurement", "the
  preparation", "the new tilts" and "the result" are names that the writer gave to
  parts of the code. The reader at the microscope does not know them. Say what happens instead:
  which setting goes where, which frame is taken, and what the frame shows. Write "a frame with
  CLA2 at +120, +90 units, then a frame with CLA1 also changed by the matrix", not "the check".
  A label is fine only when the same comment or docstring defines it first.
- **Say it as a person at the microscope would.** "How far the beam moves on the SightX", not
  "the beam's move". "The beam oscillates 2 px", not "the beam swings 2 px". A verb made into a
  noun hides what happens and where.
- **No bare "move".** "CLA2 moves the pattern" says only that something is elsewhere (the
  principal, 2026-11-30: "moves on its own is awful"). Say how far and where: "the beam moves 40 px
  on the SightX". Better still, say how: CLA2 tilts the beam 1 mrad, CL3 rises 500 units. The
  checker asks for a look at a "move" with no distance or place after it.

Write:

```python
def set_balance(monitor, balance, axis, wobbler, centring, amplitude_dac, settle_s):
    """Set TiltBal or ShiftBal along x or y where a wobble moves the beam least on the SightX.

    Return how far the beam still moves on the SightX between the wobble's two sides (px, x, y).
    """
```

Not a docstring of twenty lines that tells each step, the failure rules and the defaults.

## Notebooks

1. **Runs top to bottom** on a fresh kernel, with no hidden state and no cell that must be
   run twice. Run it that way before saying it is done.
2. **One idea per cell.** Before each code cell or group, a markdown cell of one to three
   plain sentences: what this step does and what to look for in its output.
3. **Order:** the numbers, the model, one worked example, then the checks. Imports and
   constants in the first code cell.
4. **Outputs say what they are**, with units: `print(f"kept-back rows: {rms_px:.2f} px rms")`,
   axis labels on every figure.
5. **No cell longer than a screen** (about 40 lines). A longer one is two steps.
6. **Slow cells** say how long they take and are behind a flag that loads the saved result.
7. No dead cells, no scratch experiments, no cell that only redefines an earlier one.

## Before handing over

- Reread the diff as the reader described at the top.
- Run `ruff check` on changed `.py` files and the notebook top to bottom; report the
  commands and their output.
- Run `python .claude/skills/readable-python/scripts/check_comments.py <changed files>`
  (`.py` and `.ipynb`). Correct every finding of the level "fix". Read every finding of the
  level "look" and correct it unless the sentence is clearer as it is. Report the last line
  of the output.
- List every literal number added, with its source.
