# Study content classifier

Labels a passage of course material as `definition`, `explanation` (including worked examples), `question` or `not_useful` (references, learning objectives, contents pages, links).

The model is TF-IDF plus logistic regression, trained on 14,776 passages from 29 open textbooks: 13 from OpenStax, 14 from BCcampus and two from GitHub. About a fifth of the passages come from real PDF pages, including contents, copyright and index pages. The labels come from the authors' own markup, such as glossary entries, worked examples, exercises and references. Passages are split with the app's `chunk_text()`.

Before training, formulas are replaced by one marker word and plain numbers by another (`text_features.py`).

## Results

The model was not trained on any of these books.

| Test | Accuracy | Always guessing the most common label |
|---|---|---|
| **New PDF pages:** anthropology, world history, linear algebra | 86.0% | 54.0% |
| Earlier PDF pages: marketing, finance, philosophy | 87.5% | 53.6% |
| Web source: chemistry, psychology, astronomy (OpenStax) | 84.5% | 39.6% |
| Web source: chemistry, geology, human security, linear algebra (other authors) | 83.7% | 52.9% |

The new PDF test is the main result. Its books were chosen before training and first scored with this version. Linear algebra, the one book from another publisher, scored 79.0%. Its web version was already in an earlier test, but never in training.

`example` used to be a separate label. It was merged into `explanation` because the app treats both the same and the model often confused them. Scores from before the merge cannot be compared directly, because four labels are easier than five. With its answers merged the same way, the previous model scores 84.3% on the new PDF test, so about 2 points of the gain come from retraining.

The marking rules were also corrected after reading mistakes in the earlier PDF test: problems shown with their solutions, and reading excerpts, had been marked as `question`. With the old marking, this model scores 82.5% on that test.

Three ideas were tested and dropped: a `key_concept` label (only 20% found), a `formula` label (too few passages), and real-world case boxes as examples (only 14% found).

## How the app uses it

- A passage keeps every label with a chance of 30% or more, so mixed passages can have two.
- A passage is skipped in search, quizzes and summaries when "not useful" has a chance of 60% or more.
- Passages labelled only `question` are also left out of quizzes and summaries.
- If nothing else is left in the page range, the app uses what it has.

On the new PDF test, the 60% rule skips 77% of the junk and 14 of 1,096 useful passages.

## Limits

- Trained on English textbooks, so it does not suit Chinese material. Lecture notes and slides are untested.
- Questions are the weakest label. On the new PDF test it finds 62% of them, and most of the rest are called explanations.
- Tables were not labelled in the training data.

## Run

From the project folder:

```
venv/bin/pip install lxml
venv/bin/python backend/study-classifier/collect_data.py
venv/bin/python backend/study-classifier/collect_more.py
venv/bin/python backend/study-classifier/collect_pdf.py
venv/bin/python backend/study-classifier/train.py
venv/bin/python backend/study-classifier/study_classifier.py
```

## Data credit

All passages were split and labelled for this project. They keep the licenses of their books, some of which do not allow commercial use. The `book` column in `data/` shows where each passage comes from.

- **`train.csv`, `test.csv`, `train_pdf.csv`, `test_pdf.csv`, `test_pdf_new.csv`:** OpenStax (openstax.org), CC BY-NC-SA 4.0. Biology, Anatomy and Physiology, American Government, Introduction to Sociology, Introductory Statistics, College Physics, University Physics, Principles of Economics, Business Ethics, Chemistry, Psychology, Astronomy, Principles of Accounting, Principles of Data Science, Introduction to Business, Entrepreneurship, Principles of Marketing, Principles of Finance, Introduction to Philosophy, Introduction to Anthropology and World History Volume 1. In `test_pdf_new.csv`, the `ula` passages are from Understanding Linear Algebra, credited below.
- **`train_more.csv`, `test_more.csv`:**
  - BCcampus (opentextbc.ca), CC BY: `nursingpharmacology`, `nursingnumeracy`, `foundationsofphysics`, `projectmanagement`, `technicalwritingh5p`, `basickitchenandfoodservicemanagement`, `businesstechnicalmath`, `foundationsdigitalmarketing`, `studentsuccess`, `physicalgeology2ed`
  - BCcampus, CC BY-NC-SA: `researchmethods`, `socialpsychology`, `strategicmanagement`, `introconsumerbehaviour`, `writingforsuccessh5p`, `introductorychemistry`, `humansecurity`
  - Discrete Mathematics: An Open Introduction, by Oscar Levin, CC BY-SA
  - Applied Combinatorics, by Mitchel T. Keller and William T. Trotter, CC BY-SA
  - Understanding Linear Algebra, by David Austin, CC BY 4.0

Each BCcampus book is at `opentextbc.ca/` followed by its name above.
