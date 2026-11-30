# Viva defence guide

Short answers to the questions examiners usually ask. Numbers come from `eval/*/results.json`;
re-run `python evaluate.py` before the viva and quote what it prints.

## "What is new here? Isn't this just keyword matching?"
Three things a keyword matcher does not do:
1. **Claim vs evidence.** Every line is classified (`sections.py`): skill lists and objectives
   are *claims* (weight 0.6), sentences about work are *evidence* (1.0). This applies to every
   signal, which is what stops a resume that pastes the job ad from winning.
2. **Meaning, not words.** Each job requirement is aligned to its most similar resume line with
   sentence embeddings (MiniLM), like BERTScore's max-similarity matching. "sequence labelling
   over contextual vectors" matches "NER, embeddings" with zero shared keywords.
3. **Explanations.** Every score is decomposed: per-signal bar, matched/missing skill groups,
   and the supporting line for each requirement.

## "How do you know it works?"
Ranking metrics against **blind human-style labels**: two independent labellers per pair, a
written guideline, an adjudicator, and Cohen's κ for agreement. NDCG@5 (top-5 quality with
graded relevance), P@1, Spearman. Ablations show each part's contribution, and a paired
bootstrap gives a 95% confidence interval for the gain over TF-IDF.

## "On the final test you barely beat TF-IDF. Why should I believe it?"
Say it straight: on the final test, top-5 quality is a **tie** (0.910 vs 0.904, CI includes 0);
whole-list ranking is better (Spearman 0.76 vs 0.68). That test was easy at the top: 10
candidates per job, and TF-IDF already 0.90. The design's value shows on the hard cases. On the
development data, with keyword stuffers and paraphrasers, v2 beats TF-IDF with a CI above zero,
and the deep-dive shows *why* each candidate ranks where it does, which TF-IDF cannot. We did
not touch the model after seeing the test result.

## "Why these weights? Did you tune them on the test set?"
No. The weights (0.45 skill, 0.10 TF-IDF, 0.45 semantic) were fixed **before any labels existed**.
`evaluate.py --tune` grid-searches all weights with leave-one-job-out CV: the tuned weights
change from fold to fold and score *lower* on held-out jobs than the fixed prior (0.819 vs 0.935
on dev). With 4–5 jobs, learning weights overfits, so we keep the simple prior. The gate
strength 0.3 comes from the labelling guideline ("about one grade" of 0–3 ≈ 30%), not from data.

## "Your first model failed its test. Isn't that bad?"
It is the most important part of the project. v1 looked great on its development data and lost
to TF-IDF on unseen data (NDCG@5 0.660 vs 0.685). Error analysis found *why*: the experience gate
was only accidentally stopping keyword stuffers. We fixed the cause, retired that test set to
development data, and built a **new** test set for v2. Re-using a failed test set for the
fixed model would have been test-set leakage.

## "Why not fine-tune BERT?"
~190 labelled pairs is far too little to fine-tune a transformer without overfitting, and a
fine-tuned black box cannot explain its scores. We use a pre-trained sentence encoder as a
feature, which needs no training data, and keep the decision layer transparent.

## "Why dictionary NER and not spaCy?"
Skills like `c++`, `ci/cd`, `node.js` are badly handled by general NER models (they are not
PERSON/ORG/LOC). A curated taxonomy with aliases (`k8s` → kubernetes) and implication rules
(pandas ⇒ Python, at 0.8 strength) is precise, explainable and easy to extend. Limitation:
skills not in the dictionary are missed by this signal; the semantic signal partly covers them.

## "What about bias?"
There is no feature for name, gender, age, college or location: the signals are skills, text
similarity to the job and stated years. But be precise: names and colleges are still *in the
text* that TF-IDF and the embeddings read. They rarely match a job ad, so their effect is small,
but it is not zero, and we have not measured it. A fair extension is to strip the header block
(name, contact, education) before scoring and check rankings do not change. The job ad and
the skill dictionary also encode human choices, and resumes in less "standard" English may get
lower semantic scores.
It is a **screening aid that shows its reasons**, not a decision maker.

## "Limitations?"
Fictional resumes; 5 job ads (wide confidence intervals); LLM-based labellers following a
guideline, not recruiters; English only; the dictionary covers 46 skills. Next step: 100+ real
anonymised resumes, labelled by two people.

## Key terms to be ready for
TF-IDF · cosine similarity · sublinear tf · n-grams · sentence embeddings · NER · NDCG ·
precision@k · Spearman ρ · Cohen's κ · bootstrap confidence interval · ablation study ·
cross-validation · overfitting · test-set leakage.
