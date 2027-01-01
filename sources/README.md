Install the pinned packages in `requirements.txt`, then run `bash sources/build.sh` from the repository root.

- `letters.py` draws every letter once. The `DISPLAY` and `TEXT` numbers at the top set weight, tilt and width.
- `shapes.py` holds the brushes: a marble track, a soft board and a plum stem.
- `ufo/` holds the built sources, which open in any font editor. Changes belong in `letters.py`, because a build replaces the UFOs.
- `tools/spacing.py` spaces and kerns the letters by the white between them.
- `tools/check.py` checks the built fonts, and `tools/proof.py` draws the pictures in `specimens/`.
