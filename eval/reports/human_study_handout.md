# MoodLens — the 15-minute face study

Thanks for helping. This is a small study about one question, and only a person can answer
it.

## What you are looking at

MoodLens is a web app that reads a piece of text and shows a **face** expressing what it
thinks the text feels. It also shows emoji and emotion words — for this study, ignore
those and look only at **the face**.

**The question, for each of the 30 items: does the face look like it belongs with the
text?**

- Answer `y` if the face's expression fits what the text expresses.
- Answer `n` if it does not fit, or if you cannot tell what the face is expressing.

There is no "correct" answer key and you are not being tested. A `n` is as useful as a `y` —
the point of the study is to find out where the face fails, and a study that only records
agreement tells us nothing.

## How to do it

1. You will get **two things**: a file named like `rater03.csv`, and a folder (or a chat
   thread) with **30 images named `1.png` … `30.png`**. Each image is the face the app shows
   for the item with that number.
2. Open the CSV in a spreadsheet (Excel, Numbers, LibreOffice, Google Sheets — anything that
   reads CSV). It has four columns: `item_id`, `text`, `rater_yes_no`, `notes`.
3. For each row: read the `text`, look at the image whose number matches `item_id`, and type
   **`y`** or **`n`** into `rater_yes_no`.
4. Do all 30. Please do not skip items — a skipped item is not the same as a `n`, and the
   analysis treats it as missing.
5. Save the file **as CSV** (keep the same column names, do not rename it) and send it back.

The images contain only the face, on purpose: no emotion words, no emoji, no numbers. If
you also want to try the live app, that is fine, but answer from the images — the app shows
the model's own answer next to the face, and seeing it would spoil the study.

The `notes` column is optional. Use it if something is odd ("the face looks angry but I
think the text is joking") — those notes are the most interesting part of the results.

## Three things that make the data usable

1. **Work alone.** Please do not discuss the items with the other participants until you
   have sent your file back. Agreement between people is measured, and discussion destroys
   it.
2. **First impression.** Around 5 seconds per item is right. Deliberating produces a
   different (better) answer than the one a real user would experience.
3. **Do not peek at other columns.** Your file has only `item_id` and `text` for a reason.

Time: about 15 minutes for 30 items, in one sitting.

## If you were sent a Google Form link or a `form.html` file

Same study, same 30 items, same images — just a form instead of a spreadsheet: pick **Yes**
or **No** for each item, then either submit (Google Form) or press **Download my answers
(CSV)** and send the file back (offline form). If your copy already shows a code, it is
filled in for you — nothing to type. Nothing else changes; you can skip the rest of this
page.

## What happens to your answers

- Only the `y`/`n` answers and your optional notes are kept. Your name is not stored
  anywhere in the data — the file is identified by number.
- The results are reported in aggregate ("N of M raters said the face matched"), plus a
  list of items nobody endorsed, which is the useful part.
- The text you are reading is public GoEmotions data, not anything personal.
- The point of the study is to report *whether raters even agree with each other*. If
  people disagree with each other, that is a result about the face, and it will be
  published as such — including if it makes the app look bad.
