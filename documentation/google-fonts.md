# Google Fonts submission review

Keepsies Display and Keepsies Text each have one style, Regular.
Each font maps 601 characters and covers the Google Fonts Latin Kernel, Core, Plus and Vietnamese sets in full.

## Name and design

Checked on 1 January 2027.

- No font named Keepsies was found on Google Fonts, Adobe Fonts, DaFont, FontSpace, 1001 Fonts, Velvetyne, Fontsource, GitHub or the [fontdata name check](https://namecheck.fontdata.com/).
- MyFonts, Fonts.com and Creative Fabrica could not be searched automatically, and no trademark register was searched directly.
- Sixteen letters and figures were compared by outline with 1,818 Google Fonts families. None was a near match, and the closest were ordinary sans fonts. Paid fonts could not be compared this way.

## Checks

Font Bakery 1.1.0, with its Google Fonts profile and the network checks left out, reports no failures for either font.
It gives six warnings for each, all expected:

- **Contour counts:** the two-storey `ß` and the barred currency signs are drawn with a different number of parts than usual.
- **Maths widths:** `<` and `>` are narrower than `+`, and `×` is narrower still, as games set them beside figures.
- **Semi-vertical lines:** stems swell toward the foot on purpose.
- **Article and subsets:** these belong to the Google Fonts repository, not to this one.
- **Vendor ID:** `CHAO` is not registered with Microsoft.

The fonts carry no hinting instructions.
Automatic hinting made no visible difference at 12, 16 and 22 pixels, so the files ask for smooth drawing at every size instead.

## Before submission

- Review the outlines, spacing, accents and small sizes as a designer, and the Vietnamese with a native reader.
- Search MyFonts and the trademark registers for the name by hand.
- Run the network checks when the project is staged in the Google Fonts repository.
- Get Shravanpuri Goswami's approval before opening any Google Fonts issue or pull request.

The [Google Fonts issue template](https://github.com/google/fonts/blob/main/.github/ISSUE_TEMPLATE/1_add-font.md) and [upstream guide](https://googlefonts.github.io/gf-guide/upstream.html) define the submission requirements.
