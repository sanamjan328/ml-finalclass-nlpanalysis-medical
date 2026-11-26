# ReXErr-v1 figures for the presentation

Exploratory graphics for the DSCI 6601 classical error-detection project.
The runnable source is `notebooks/01_eda.ipynb`. That notebook has already been executed, so each figure is stored in the notebook and as a PNG in `reports/figures/`.
Paste the PNGs into the slides. The notes under each figure are the spoken point.

Regenerate everything from the project root:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --inplace
```

Blank error sentences are omissions. The project excludes them from detection, and every chart of labels, types, length, vocabulary, and the text ceiling uses the remaining sentences. The mechanism chart keeps the omissions, because the exclusion is part of the result.

Edit distance compares the original MIMIC sentence with the edited sentence. It describes the error types. It is not a feature the detector will see.

---

## Design choices these figures support

| Choice | What to freeze | Why |
|---|---|---|
| Character n-grams | `char_wb`, range 2–5 | Median sentence is about 50 characters. A typo changes 1 character and a homophone changes 3, so this range covers the surface edits. |
| Subword n-grams | BPE, range 1–3, as in the project plan | Median sentence is 7–8 words. Word bigrams on a 40k sample already fall to 8,635 features at `min_df=5`. |
| `min_df` | 5 | On a 40,000-sentence sample, character features drop from 25,385 at `min_df=2` to 16,945 at `min_df=5`, then decline more slowly. |
| χ² width `k` | Keep both 2,000 and 5,000 | After `min_df`, the vocabulary is still far larger than either k. The two widths are the comparison, not a single pick. |
| Class weights | `class_weight="balanced"` | Neutral is 1.4% of training sentences and receives weight 23.73. Change measurement receives weight 8.09 against 0.32 for false prediction. |
| Type task | 11 classes in this release | `Add contradictions` is described in the dataset paper and does not appear in these files. |
| Omissions | Drop blank error sentences in every split | Train 35,421, validation 259, test 476. Almost all of them are false negations. |
| Grouping | Keep `subject_id` grouping and a study-level bootstrap | Official splits share no patients. Test patients contribute 67 sentences on average, against 22 in training. |

Balanced weight for a class is `n / (n_classes × n_class)`.

---

## 1. The official split is patient-safe, and test patients are longer

![Sentences per patient, and the three-class mix on train, validation, and test](figures/01_split_and_labels.png)

**Say this.** Train, validation, and test share no `subject_id`. The label mix is the same on every split: about 56% unchanged, 43% erroneous, and 1.4% neutral. A test patient contributes about 67 sentences, against 22 in training, so a sentence-level score gives test patients more influence. That is why the evaluation plan uses a study-level bootstrap.

Modeling rows after dropping omissions: train 1,376,739 sentences and 62,139 patients; validation 11,091 and 482; test 19,383 and 289.

```python
mix = (
    pd.crosstab(model["split"], model["label"], normalize="index")
    .reindex(index=["Train", "Validation", "Test"], columns=LABEL_ORDER)
)
bottom = np.zeros(len(mix))
for label in LABEL_ORDER:
    vals = mix[label].to_numpy()
    ax.bar(mix.index, vals, bottom=bottom, color=LABEL_COLOR[label], width=0.68, label=label)
    bottom += vals
```

---

## 2. Eleven error types, and the rare ones need the large weights

![Counts and balanced weights of the 11 error types](figures/02_error_types.png)

**Say this.** False prediction is 167,800 of the 590,116 erroneous training sentences that still have text (28.4%). Change measurement is 6,632 (1.1%) and change to homophone is 7,784 (1.3%). Macro-F1 will move when those rare types move. The balanced weights run from 0.32 for false prediction to 8.09 for change measurement.

For the 3-class task the weights are 0.60 unchanged, 0.78 erroneous, and 23.73 neutral.

```python
type_counts = err_train["error_type"].value_counts()
weights = type_counts.sum() / (type_counts.size * type_counts)
order = type_counts.sort_values(ascending=True)
colors = [FAMILY_COLOR[FAMILY[name]] for name in order.index]
ax.barh(np.arange(len(order)), order.to_numpy(), color=colors)
```

---

## 3. Some errors are new sentences, some are deletions, some are rewrites

![How original text, error text, and the label relate](figures/03_error_mechanism.png)

**Say this.** Three mechanisms should not be treated as one classification problem.

- Unchanged rows are almost all identical to the original sentence. 26,137 training rows are labeled unchanged even though the text differs.
- Neutral rows are reworded and are still not labeled as errors. They are also the long sentences: median 15 words and 98 characters, against 7 words and 50 characters for unchanged text.
- Add medical device and add repetition are inserted sentences. There is no original sentence to diff against.
- About 36% of false-negation rows have a blank error sentence. Those rows are the omissions excluded from detection. The false negations that remain are rewrites.

```python
raw["mechanism"] = np.select(
    [
        raw["err_text"].eq(""),
        raw["orig_text"].eq(""),
        raw["orig_text"].eq(raw["err_text"]),
    ],
    ["Omitted", "Added", "Identical text"],
    default="Rewritten",
)
type_mech = pd.crosstab(erroneous["error_type"], erroneous["mechanism"], normalize="index")
```

---

## 4. Sentences are short, except the neutral class

![Word-length densities and median character length](figures/04_sentence_length.png)

**Say this.** Most unchanged and erroneous sentences are under 15 words. Character n-grams of length 2–5 sit on a median sentence of about 50 characters. Neutral sentences are twice as long because they carry prior-study wording. Length alone separates neutral from the other two labels, which is one reason a linear model can look strong on that rare class and still be using a shortcut.

```python
lengths["words"] = train["err_text"].str.split().str.len()
lengths["chars"] = train["err_text"].str.len()
for label in LABEL_ORDER:
    vals = lengths.loc[lengths["label"].eq(label), "words"].to_numpy()
    ax.hist(np.clip(vals, 0, 41), bins=np.arange(0, 42), density=True,
            histtype="stepfilled", alpha=0.55, color=LABEL_COLOR[label])
```

---

## 5. Surface errors move a few characters. Clinical rewrites move a sentence.

![Median character edits by error type](figures/05_edit_distance.png)

**Say this.** Among sentences that were rewritten in place:

| Error type | Median character edits | Share of the longer sentence |
|---|---:|---:|
| Add typo | 1 | 3% |
| Change measurement | 1 | 2% |
| Change to homophone | 3 | 4% |
| Change location | 4 | 6% |
| Change severity | 7 | 11% |
| Change name of device | 13 | 17% |
| Change position of device | 14 | 18% |
| False prediction | 16 | 27% |
| False negation | 23 | 40% |

A typo and a changed measurement are both one-character edits. Character n-grams are aimed at that local damage, which is hypothesis H1b. False negation, when the sentence is still present, replaces a large part of the sentence. Add medical device and add repetition are missing from this chart because they are insertions, not in-place edits.

```python
rewritten["edits"] = [
    Levenshtein.distance(a, b)
    for a, b in zip(rewritten["orig_text"], rewritten["err_text"])
]
edit_stats = rewritten.groupby("error_type")["edits"].median().sort_values()
ax.barh(edit_stats.index, edit_stats.to_numpy())
```

---

## 6. Repeated templates set the text-only ceiling

![Template concentration and the test-set text-only ceiling](figures/06_text_ceiling.png)

**Say this.** The 10,000 most common training sentences cover 41% of training rows. The top 10 cover 5%, the top 100 cover 15%, and the top 1,000 cover 28%.

On the test split, a lookup that assigns each exact sentence its own majority label reaches accuracy 0.97 and macro-F1 0.97. The majority-class baseline, which always predicts unchanged, reaches accuracy 0.56 and macro-F1 0.24. The ceiling is an upper bound for any model that sees only the sentence string: the same string rarely carries two labels on the test set (87% of test rows sit on a single-label string). It is not a deployable model, and it is fit on the split it scores. The gap that remains for TF-IDF is generalization to wording that was not memorized.

On training, only 63% of rows sit on a single-label string, so repeated templates sometimes disagree with themselves.

```python
counts = frame.groupby(["err_text", "error_present"]).size().rename("n").reset_index()
winner = counts.loc[counts.groupby("err_text")["n"].idxmax(), ["err_text", "error_present"]]
pred = frame["err_text"].map(dict(zip(winner["err_text"], winner["error_present"])))
ceiling_macro_f1 = f1_score(frame["error_present"], pred, average="macro", labels=[0, 1, 2])
```

Test ceiling: accuracy 0.969, macro-F1 0.973. Majority class: accuracy 0.557, macro-F1 0.238.

---

## 7. Clinicians accepted most of the synthetic reports

![Clinician review of 100 synthetic reports](figures/07_clinician_review.png)

**Say this.** In the released review of 100 reports, clinicians marked 83 acceptable and 17 not. This is a check on the synthetic errors, not a model score.

```python
review = pd.read_csv("rexerr-v1-dataset/clinician-review.csv")
accepted = review["acceptable"].str.strip().str.lower().value_counts()
ax.pie(
    [accepted["yes"], accepted["no"]],
    startangle=90,
    colors=["#81B29A", "#E07A5F"],
    wedgeprops={"width": 0.42, "edgecolor": "white"},
)
```

---

## 8. Word features rarely meet an unknown token on this split

![Word out-of-vocabulary rates on validation and test](figures/08_word_oov.png)

**Say this.** The training error sentences contain 37,488 word types. On validation and test, 0.2% of tokens are unseen and 1.6% of sentences contain any unseen word. A word vocabulary is not breaking on the official split. Character n-grams are still the right tool for typos and homophones, because those edits are local and the resulting token is often another real word (`heart` to `hart`, `write` to `rite`), not an out-of-vocabulary string.

```python
TOKEN = re.compile(r"[a-z0-9]+")
vocab = set(tok for tokens in train["err_text"].str.lower().map(TOKEN.findall) for tok in tokens)
n_oov = sum(tok not in vocab for tokens in heldout for tok in tokens)
token_oov = n_oov / n_tokens
```

---

## 9. `min_df = 5` is where the rare n-grams fall away

![Vocabulary size against min_df for character and word features](figures/09_min_df.png)

**Say this.** Fit on a 40,000-sentence training sample. The full corpus will have a larger vocabulary; the shape of the curve is what the sample is for.

| `min_df` | Character 2–5 | Word 1–2 |
|---:|---:|---:|
| 2 | 25,385 | 19,194 |
| 5 | 16,945 | 8,635 |
| 10 | 13,346 | 5,038 |
| 20 | 10,744 | 3,046 |
| 50 | 7,652 | 1,559 |
| 100 | 5,788 | 896 |

`min_df=5` removes the singleton fragments and still leaves both views large enough for a later χ² cut to k = 2,000 or k = 5,000.

```python
for min_df in [2, 5, 10, 20, 50, 100]:
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=min_df, sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(sample_text)
    print(min_df, matrix.shape[1])
```

---

## 10. The character n-grams that separate four error types

![Highest chi-squared character n-grams for four error types](figures/10_chi2_ngrams.png)

**Say this.** One-versus-rest χ² on a sample of at most 2,500 training sentences per error type. A middle dot stands in for a space. Neighboring bars are often pieces of the same word, which is what overlapping character n-grams do.

- Typos surface broken words: `hart`, `heir`, `their`.
- Homophones surface a real substitution: `rite`, `write`, `writ`.
- False negation surfaces the cue `no`.
- Change measurement surfaces `mm` and pieces of `carina`.

The clinical types have stable lexical anchors. That is the shortcut the later masking experiments are meant to test. The surface types do not have a single clean cue, which is why view A is the character view.

```python
vectorizer = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(2, 5), min_df=5, sublinear_tf=True
)
matrix = vectorizer.fit_transform(chi_sample["err_text"])
scores, _ = chi2(matrix, chi_sample["error_type"].eq("Add typo"))
names = vectorizer.get_feature_names_out()
top = names[np.argsort(scores)[-8:]]
```

---

## Slide order

1. Patient split and the stable 56 / 43 / 1.4 mix.
2. Eleven error types and the balanced weights.
3. Insertions, deletions, and rewrites.
4. Short sentences, long neutral sentences.
5. One-character typos versus sentence-level clinical rewrites.
6. Template repetition and the 0.97 text-only ceiling against the 0.24 majority macro-F1.
7. 83 of 100 synthetic reports accepted.
8. Word OOV is 1.6% of sentences; character n-grams still carry the surface errors.
9. Freeze `min_df=5`, character 2–5, and both values of k.
10. χ² n-grams: `no` and `mm` are easy anchors; typos and homophones are fragments.
