# Google Form route for the §11 study

**Consider `make html-form` first.** It builds `study/form.html`: one self-contained file
with all 30 faces embedded, text + Yes/No per item, and a download button that produces
exactly the CSV the analysis reads. No Google account, no upload step, nothing sent to
Google. This document is for when you specifically need a *hosted link* — e.g. raters on
phones who cannot receive a file.

The CSV-sheet route (`make study`) and both form routes collect identical data.
`eval/google_form_import.py` converts the Forms export into the same per-rater sheets, so the
analysis is unchanged.

**Trade-off, stated up front.** Forms is easier for the rater and harder for you: you attach
30 images to 30 questions by hand (about 10 minutes), and you cannot control who answers
which sheet — so a person who submits twice becomes two raters unless you look at the
codes. Per-item free-text notes are also impractical (30 text fields); use one closing
"anything odd?" paragraph question and paste the interesting bits into the report by hand.

## 1. Prepare the question titles and images

```bash
make study          # sheets + handout (not needed for the form, but free)
make faces          # study/faces/1.png … 30.png, face only
make form-questions # study/form_questions.txt — the 30 titles, in order
```

## 2. Build the form

1. forms.google.com → blank form. Title: *MoodLens — 15-minute face study*.
   Description: paste the first two paragraphs of `eval/reports/human_study_handout.md`.
2. **Question 0 — respondent code.** Type: *Short answer*. Title: `Your code`. Required.
   Description: "Put the code you were given (rater-1 … rater-10, or annotator)."
   This column is what splits raters apart on import.
3. **Questions 1–30.** For each line of `study/form_questions.txt`:
   - New question → *Multiple choice*.
   - Title: the whole line, e.g. `7. Food must be good then. It looks good.`
     The importer reads the leading number as the `item_id`, so do not edit it.
   - Add image → **Upload** → `study/faces/7.png` (Forms stores its own copy; no hosting).
   - Options: `Yes`, `No`. Required. No "other".
4. **Settings → Responses:** Collect email addresses **OFF** (the study is anonymous).
5. **Settings → Presentation:** Show progress bar ON. *Shuffle question order* is optional —
   the protocol asks for randomised order per rater, and Forms reshuffles per respondent
   when enabled; the export keeps canonical column order either way, so the analysis is
   unaffected.
6. **Settings → Responses → Link to Sheets** so you get a spreadsheet as answers arrive.

## 3. Hand it out

Send the link plus the same one-line instruction you would have sent with a sheet. The
second annotator gets the link too, and must answer independently — same rules as
`human_study.md` §4.

## 4. Import and analyse

```bash
# Response sheet -> File -> Download -> Comma separated values (.csv)
python eval/google_form_import.py \
    --input ~/Downloads/"MoodLens — 15-minute face study (Responses) - Form Responses 1.csv" \
    --out study/form \
    --id-column "Your code" \
    --annotator-code annotator

make study-check            # note: check the imported folder instead:
python eval/human_study_analysis.py --check --dir study/form

python eval/human_study_analysis.py \
    --rater study/form/rater01.csv ... --rater study/form/raterNN.csv \
    --second-annotator study/form/annotator.csv \
    --write --json eval/reports/human_study_results.json
```

`study-check` prints the exact command with only the sheets that are complete, so copy it
from there rather than typing the `--rater` list by hand.

## What the import does and refuses to do

- Accepts `Yes/No`, `y/n`, `1/0`, `да/нет` — a form answered in Russian imports cleanly.
- A blank answer becomes a **skip**, not a "no" (same rule as the manual sheets).
- An unrecognised answer (`maybe`, `50/50`) is an **error** that names the row, rather than
  a guess.
- A missing question column for any item is an error: a form that lost an image and a
  question would otherwise silently shrink the study to 29 items.
- Every respondent becomes `raterNN.csv` in submission order; the `annotator` row becomes
  `annotator.csv` with the `annotator_yes_no` column the analysis expects.
