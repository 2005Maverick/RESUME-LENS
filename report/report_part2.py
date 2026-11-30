"""Report text, part 2: chapters 5-9, references, appendices."""
from __future__ import annotations

from docx_helpers import bullets, callout, equation, figure, para, table
from report_part1 import REPO_URL


def chapter5(doc, num):
    num.h1(doc, "Implementation")
    num.h2(doc, "Code organisation")
    para(doc, "The system is implemented in Python 3.11 in 1,206 lines across the modules of Table 5, plus "
              "scripts that regenerate every figure in this report. Feature extraction and scoring are "
              "separated: *extract_features* runs all NLP once per pool, and *score_features* combines the "
              "cached signals for any weights in microseconds. This makes interactive sliders and grid search "
              "cheap, and it is the reason the evaluation can run thousands of configurations on a laptop.")
    num.h2(doc, "User interface")
    para(doc, "The Streamlit application has a sidebar for the job, the candidate source (sample data or uploads) "
              "and the model weights, and four tabs. The interface was designed so that the visual form "
              "*enacts* the method: each candidate card shows a score bar split into the colour of each signal, "
              "with a hatched tail for the share removed by the experience gate (Figure 10).")
    figure(doc, "app_shortlist.png", "Shortlist tab: ranked candidate cards with segmented score bars, verdicts "
                                      "and missing required skills; sliders on the left re-rank live.")
    para(doc, "The deep-dive tab (Figure 11) shows the resume with every skill mention highlighted by role "
              "(required, preferred, other; dotted underline for claim-only mentions) next to the requirement "
              "alignment table produced by Equation (4.3).")
    figure(doc, "app_deepdive.png", "Candidate deep-dive: highlighted resume and the best supporting line for "
                                     "each job requirement with its similarity.")
    para(doc, "The Evaluation tab (Figure 12) shows all three labelling rounds, including the failure of v1, "
              "with agreement statistics and ablation tables; the How-it-works tab renders the pipeline and "
              "the scoring formula for non-technical users.")
    figure(doc, "app_evaluation.png", "Evaluation tab: final test with labeller agreement and the ablation table.")
    num.h2(doc, "Testing")
    para(doc, "Testing followed the rule that a test should hunt for flaws, not demonstrate the happy path. The "
              "suite has 37 automated tests (36 pass, 1 is an expected failure documenting a known limitation).")
    table(doc, "Automated test suite.", ["Category", "Examples", "Tests"],
          [["Tokenisation & years", "c++/node.js kept; '1.5 yrs', 'four years', 'since 2021'; education ranges "
                                    "and '2+ years' pasted into skill lists ignored", "13"],
           ["Skill NER", "aliases, multi-word skills, implication strength; no false positives on 'go', 'rest', "
                         "'cv'; 'X or Y' groups; preferred sections; spans map back to text", "7"],
           ["Claims vs evidence", "keyword lists, skills sections, objectives, stuffed experience sections", "4"],
           ["Ranking behaviour", "better resume first; fresher penalised but unknown years not; stuffer loses", "3"],
           ["Robustness", "invalid weights/gate rejected (4 cases); empty inputs; missing semantic model degrades", "6"],
           ["Semantic, UI safety, metric", "paraphrase caught by embeddings; HTML escaped; NDCG correctness", "3"],
           ["Known limitation (xfail)", "short comma-heavy sentence misread as a keyword list", "1"]],
          [3.6, 10.0, 1.6], align=["left", "left", "center"])
    num.h2(doc, "Reproducibility")
    para(doc, "Every number in this report is produced by a script: *evaluate.py* (tables and metrics, fixed "
              "bootstrap seed), *report/fig_diagrams.py*, *fig_charts.py* and *fig_equations.py* (figures), "
              "and *report/capture_app.py* (screenshots). The labelling files of every round (items, both "
              "annotators' labels, adjudication and merged gold) are kept in *eval/*.")
    num.h2(doc, "Source code repository")
    para(doc, f"The complete project — code, data, labels, tests and the scripts that build this report — is "
              f"public at **{REPO_URL}** (branch *main*). Table 9 maps the repository layout to the chapters of "
              f"this report.")
    table(doc, "Repository layout.", ["Path", "Contents", "Chapter"],
          [["resumelens/", "Core NLP package (pre-processing, line classifier, skill NER, semantic, matcher)", "4"],
           ["app.py, ui/, cli.py", "Streamlit application, HTML components, command-line tool", "5"],
           ["data/skills.json", "Skill taxonomy: 46 skills, 76 aliases, 17 implication rules", "4.3"],
           ["samples/", "5 job descriptions and 40 resumes (round 1, holdout = round 2, test = round 3)", "6.1"],
           ["eval/", "Guideline, items, both annotators' labels, adjudication, gold, results per round", "6–7"],
           ["evaluate.py", "Metrics, ablations, bootstrap CIs, leave-one-job-out tuning", "6–7"],
           ["tests/", "37 automated tests", "5.3"],
           ["report/", "Scripts that regenerate every figure, equation and this document", "—"],
           ["docs/VIVA.md", "Prepared answers to likely examination questions", "—"]],
          [3.8, 10.2, 1.6], align=["left", "left", "center"])


def chapter6(doc, num):
    num.h1(doc, "Experimental Setup")
    num.h2(doc, "Data")
    para(doc, "No public dataset provides graded relevance between Indian-context resumes and job descriptions, "
              "so a dataset was constructed. Five job descriptions were written (data analyst, full-stack "
              "developer, ML/NLP engineer, backend Python developer, DevOps engineer). Forty fictional resumes "
              "were generated in three batches by a separate language-model agent that **never saw the scoring "
              "code**, following briefs that deliberately included hard cases: keyword-stuffed resumes, "
              "paraphrasers who avoid standard skill names, career switchers, over- and under-experienced "
              "candidates, prose-only resumes and non-technical profiles. Each batch was created before the "
              "model it tests was frozen.")
    table(doc, "Labelling rounds.", ["Round", "Jobs × resumes", "Pairs", "Role", "Exact agr.", "κ (quadr.)"],
          [["1", "3 × 20", "60", "Development", "93.3%", "0.961"],
           ["2", "4 × 10 + 1 × 20", "60", "v1 test → development", "95.0%", "0.945"],
           ["3", "4 × 10 + 1 × 30", "70", "v2 final test (used once)", "78.6%", "0.862"],
           ["**Total**", "5 jobs, 40 resumes", "**190**", "", "", ""]],
          [1.6, 3.6, 1.6, 4.6, 2.0, 2.2])
    num.h2(doc, "Annotation protocol")
    para(doc, "Each (job, resume) pair was graded on a four-point scale by **two independent annotators** who "
              "saw only the written guideline (Appendix A), the job and the resume — never system output. "
              "The grades mean: 3 ideal, 2 good, 1 partial, 0 not relevant. The guideline instructs annotators "
              "to judge evidence rather than keywords, to accept synonyms, to lower a grade by about one for "
              "a large experience gap, and to cap copied-keyword resumes at 1. Disagreements were settled by a "
              "third, adjudicating annotator who recorded a reason for each decision. The annotators were "
              "language-model agents operating under these rules (see Section 8.3 for the implications).")
    para(doc, "Agreement is reported as exact agreement and quadratic-weighted Cohen's κ:")
    equation(doc, num, "eq_kappa", width_cm=11.5)
    para(doc, "where o and e are observed and chance-expected proportions and K = 4 grades. All rounds reach "
              "“almost perfect” agreement (κ > 0.8) on the Landis–Koch scale [15]. Round 3 has the most "
              "disagreements (15 of 70), nearly all between grades 0 and 1 for candidates from adjacent fields "
              "(Figure 14) — a genuine ambiguity in the guideline rather than noise.")
    figure(doc, "fig_agreement.png", "Inter-annotator agreement per round (left) and distribution of adjudicated "
                                      "gold grades (right).")
    figure(doc, "fig_confusion.png", "Annotator A vs annotator B grades per round. Off-diagonal cells are "
                                      "disagreements resolved by the adjudicator.")
    num.h2(doc, "Metrics")
    para(doc, "Rankings are evaluated per job and averaged over jobs. **NDCG@k** rewards placing highly graded "
              "candidates near the top, with exponential gain for higher grades:")
    equation(doc, num, "eq_ndcg", width_cm=11.0)
    para(doc, "We report NDCG@5 as the primary metric (a recruiter's first screen), **P@1** (is the top "
              "candidate one of the best-graded?), and **Spearman's ρ** between score and gold grade over all "
              "pairs, which measures the ordering of the whole pool. The difference in NDCG@5 between two "
              "systems is assessed with a **paired bootstrap** over candidates (1,000 resamples, fixed seed), "
              "reporting the 95% percentile interval and the share of resamples in which the system wins [19].")
    num.h2(doc, "Baselines and ablations")
    table(doc, "Systems compared.", ["System", "Weights (skill / text / semantic)", "Gate g"],
          [["TF-IDF only (baseline)", "0 / 1 / 0", "0"], ["Skills only", "1 / 0 / 0", "0"],
           ["Semantic only", "0 / 0 / 1", "0"], ["Skills + TF-IDF (v1 design)", "0.65 / 0.35 / 0", "0"],
           ["Full, no experience gate", "0.45 / 0.10 / 0.45", "0"],
           ["**Full model (v2)**", "**0.45 / 0.10 / 0.45**", "**0.3**"]],
          [6.0, 6.2, 2.4], bold_rows=(5,))
    num.h2(doc, "Evaluation protocol")
    para(doc, "The protocol (Figure 15) follows one rule: **a test set is used once**. Round 1 was development "
              "data. v1 was frozen and tested on round 2. When v1 failed, round 2 was not re-used as a test: it "
              "was retired to development data, the failure was analysed, v2 was built and frozen, and a new "
              "round 3 was created and labelled for the final test. Re-testing a fixed model on the set that "
              "revealed the bug would leak test information into the model and inflate the result.")
    figure(doc, "fig_protocol.png", "Three-round evaluation protocol.")


def chapter7(doc, num):
    num.h1(doc, "Results and Discussion")
    num.h2(doc, "The first model failed its test")
    para(doc, "v1 combined skills and TF-IDF additively with a stronger gate (g = 0.5) and treated unstated "
              "experience as a fresher. On its development data it looked excellent. On round 2 it scored "
              "**NDCG@5 = 0.660, below the TF-IDF baseline's 0.685** (Table 12).")
    table(doc, "v1 on its test set (round 2, 60 pairs).", ["System", "NDCG@5", "P@1", "Spearman"],
          [["TF-IDF only (baseline)", "0.685", "0.50", "0.453"], ["Skills only", "0.757", "0.75", "0.593"],
           ["Semantic only", "0.817", "0.75", "0.616"], ["Full, no experience gate", "0.784", "0.75", "0.624"],
           ["**v1 full model**", "**0.660**", "**0.75**", "**0.554**"]],
          [6.4, 3.0, 3.0, 3.0], bold_rows=(4,))
    num.h2(doc, "Error analysis: from v1 to v2")
    para(doc, "Inspecting the misranked candidates gave three root causes (Table 13). The decisive one is "
              "instructive: in round 1 the experience gate had *appeared* to defeat keyword stuffing, but only "
              "because round 1's stuffer happened to be a fresher. Round 2's stuffer pasted “2+ years of "
              "professional experience” into the skills list and ranked first. The fix therefore had to "
              "address the cause — claims being trusted like evidence — in every signal at once.")
    table(doc, "Root causes of the v1 failure and the v2 changes.", ["Symptom (round 2)", "Root cause", "v2 change"],
          [["Stuffer ranked #1 for Backend", "“2+ years” and skills read from a pasted skills list",
            "Line classifier; claims weighted 0.6 in skills and semantic; years ignore list lines"],
           ["NLP researcher (gold 2) ranked #8", "No years found → treated like a fresher; “university” line skipped",
            "Unknown years → neutral (E = 1); only degree words mark education lines"],
           ["1-year backend dev (gold 2) ranked #8", "Gate could remove 50% — harsher than the guideline",
            "g = 0.3 derived from the guideline (“about one grade”)"],
           ["Paraphrased skills missed", "“four years”, “pandas” without “Python”",
            "Number words; one-hop implication graph"]],
          [4.4, 5.4, 5.8], align=["left", "left", "left"])
    num.h2(doc, "Development results (v2)")
    para(doc, "On rounds 1 and 2 together (120 pairs, 4 jobs), v2 is best on every metric (Table 14). TF-IDF "
              "puts a keyword-stuffed resume first for three of the four jobs; v2 puts a gold-3 candidate "
              "first for all four. These numbers are optimistic because this data guided the error analysis.")
    table(doc, "Development results (rounds 1+2, 120 pairs).", ["System", "NDCG@5", "P@1", "Spearman"],
          [["TF-IDF only (baseline)", "0.702", "0.25", "0.553"], ["Skills only", "0.838", "0.50", "0.721"],
           ["Semantic only", "0.816", "0.50", "0.725"], ["Skills + TF-IDF (v1 design)", "0.739", "0.25", "0.712"],
           ["Full, no experience gate", "0.803", "0.25", "0.743"],
           ["**Full model (v2)**", "**0.935**", "**1.00**", "**0.760**"]],
          [6.4, 3.0, 3.0, 3.0], bold_rows=(5,))
    num.h2(doc, "Final test results")
    para(doc, "Table 15 and Figure 16 give the results of the single run on round 3. v2 has the best Spearman "
              "correlation (0.761 vs 0.677 for TF-IDF) and the best NDCG@5 (0.910), but TF-IDF is close "
              "(0.904) and the two tie on P@1 (0.80).")
    table(doc, "Final test results (round 3, 70 pairs, run once).", ["System", "NDCG@5", "P@1", "Spearman"],
          [["TF-IDF only (baseline)", "0.904", "0.80", "0.677"], ["Skills only", "0.894", "0.80", "0.716"],
           ["Semantic only", "0.849", "0.60", "0.723"], ["Skills + TF-IDF (v1 design)", "0.894", "0.80", "0.722"],
           ["Full, no experience gate", "0.910", "0.80", "0.750"],
           ["**Full model (v2)**", "**0.910**", "**0.80**", "**0.761**"]],
          [6.4, 3.0, 3.0, 3.0], bold_rows=(5,))
    figure(doc, "fig_ablation_test.png", "Final-test ablation: NDCG@5, P@1 and Spearman ρ for every system.")
    para(doc, "The aggregate hides an important structure (Figure 17, Figure 18). Round 3 has one full-size "
              "pool — the DevOps job, ranked over 30 resumes — and four pools of only 10 new resumes. **On "
              "the full-size pool v2 reaches NDCG@5 = 0.948 against 0.656 for TF-IDF.** On the small pools the "
              "two are close, and on the backend pool v2 is worse (0.669 vs 0.922) because it ranks a strong "
              "DevOps engineer (gold 1 for that job) first: their skills and meaning overlap heavily with the "
              "backend requirements. NDCG@k curves show that TF-IDF is better at k ≤ 3 on round 3 (NDCG@1 0.886 "
              "vs 0.867) while v2 is far better at every k on the development data.")
    figure(doc, "fig_per_job.png", "NDCG@5 per job on the final test. The DevOps column is the only 30-candidate pool.", 14.0)
    figure(doc, "fig_ndcg_k.png", "NDCG@k for k = 1 … 10 on development data (left) and the final test (right).")
    num.h2(doc, "Statistical significance")
    para(doc, "Figure 19 shows the bootstrap distributions of the NDCG@5 gain over TF-IDF. On development data "
              "the 95% interval is [+0.016, +0.433] and v2 wins in 99% of resamples. On the final test the "
              "interval is [−0.214, +0.141]: **the top-5 difference is not statistically significant** in either "
              "direction. With five jobs and small pools, intervals are wide; a claim that v2 is better at the "
              "top of the ranking in general is not supported by the final test alone.")
    figure(doc, "fig_bootstrap.png", "Paired bootstrap distribution of the NDCG@5 gain of v2 over TF-IDF; the "
                                      "shaded band is the 95% interval.")
    num.h2(doc, "Calibration of scores")
    para(doc, "Scores rise monotonically with gold grade (Figure 20); the verdict bands of Table 7 separate the "
              "grade medians. On the final test the scatter of scores against grades (Figure 21) shows the "
              "higher rank correlation of v2: TF-IDF compresses most candidates near zero and lets a few "
              "lexically similar resumes stand out, regardless of grade.")
    figure(doc, "fig_score_by_grade.png", "v2 score distribution per gold grade (development data) with the "
                                           "verdict thresholds.", 13.5)
    figure(doc, "fig_scatter_test.png", "Score against gold grade on the final test for TF-IDF (left) and v2 (right).")
    num.h2(doc, "Should the weights be learned?")
    para(doc, "A grid search over all weight combinations (step 0.05) and five gate values was run with "
              "leave-one-job-out cross-validation on the development data. The best weights differ from fold to "
              "fold, and their mean held-out NDCG@5 is **0.819**, below the 0.935 of the fixed prior (Figure 22). "
              "In the backend fold the tuned weights collapse to 0.485. With four jobs, learning weights "
              "overfits; the fixed, interpretable prior is kept.")
    figure(doc, "fig_tuning.png", "Leave-one-job-out tuning: held-out NDCG@5 of grid-searched weights per fold.", 13.5)
    num.h2(doc, "Discussion")
    callout(doc, "What the evidence supports",
            "(1) Treating claims and evidence differently, consistently across signals, fixes keyword stuffing: "
            "TF-IDF ranks a stuffer first in 3 of 4 development jobs; v2 in none. (2) v2 orders whole pools "
            "better than TF-IDF on unseen data (Spearman 0.761 vs 0.677) and is much better on the one "
            "full-size unseen pool (0.948 vs 0.656). (3) At the very top of small pools, v2 is not better than "
            "TF-IDF on the final test; the difference is not significant. (4) Every score is explained.")
    para(doc, "The final-test tie should be read together with its composition. Four of its five pools contain "
              "only ten resumes written for that round, which makes the top easy for any method and NDCG@5 "
              "volatile: one swap at rank 1 moves a job's NDCG by 0.2–0.3. The ablations also show that no "
              "single signal is reliable everywhere — skills alone, semantics alone and TF-IDF alone each win "
              "somewhere — which supports fusing them, and that the experience gate adds value on development "
              "data but little on the final test.")
    num.h2(doc, "Threats to validity")
    bullets(doc, [
        "**Synthetic data.** Resumes and labels were produced by language-model agents following written "
        "rules. They are diverse and adversarial by design but are not real applicants or recruiters.",
        "**Small scale.** Five jobs and 190 pairs give wide confidence intervals; per-job effects dominate.",
        "**Author knowledge.** The job descriptions, taxonomy and guideline were written by the project team; "
        "the resume writer and annotators were isolated from the code, but not from the job ads.",
        "**Single run.** The final test was run once, as intended; no variance across test sets is available.",
    ])


def chapter8(doc, num):
    num.h1(doc, "Ethics, Fairness and Limitations")
    num.h2(doc, "Fairness")
    para(doc, "ResumeLens has no feature for name, gender, age, religion, college or location. Precision matters "
              "here, though: these attributes are still present in the text that TF-IDF and the encoder read. "
              "They rarely overlap with a job description, so their influence is expected to be small, but it "
              "has not been measured. A simple audit — strip the header block (name, contact, education) "
              "before scoring and check that rankings do not change — is the first extension we recommend. "
              "Resumes written in less standard English may also receive lower semantic scores.")
    num.h2(doc, "Intended use")
    para(doc, "The system is a **screening aid that shows its reasons**, not a decision-maker. The explanation "
              "views exist so that a recruiter can disagree with a score and see why it happened; final "
              "decisions should remain with people, consistent with the concerns raised in [16, 17].")
    num.h2(doc, "Limitations")
    bullets(doc, [
        "Fictional resumes and LLM annotators; real-world accuracy is unknown.",
        "A hand-built taxonomy of 46 skills; skills outside it are seen only by the semantic signal.",
        "English only; Hindi or code-mixed resumes are not supported.",
        "Rule-based years extraction; overlapping or stale date ranges are approximated.",
        "Known defect (found after the final test, not fixed to preserve the test's validity): a short "
        "sentence with many commas can be misread as a keyword list.",
    ])


def chapter9(doc, num):
    num.h1(doc, "Conclusion and Future Work")
    para(doc, "ResumeLens shows that a transparent combination of classical and neural NLP can rank resumes "
              "against a job description and explain every score. Its central idea — distinguishing what a "
              "resume *claims* from what it *shows*, and applying that distinction to every signal — fixed a "
              "keyword-stuffing failure that was only discovered because the project followed a strict, "
              "honest evaluation protocol. On unseen data the system orders candidate pools better than TF-IDF "
              "and is much better on the only full-size pool, while its advantage at the very top of small "
              "pools is not statistically established.")
    para(doc, "Future work, in order of expected value:")
    bullets(doc, [
        "Evaluate on 100+ real, anonymised resumes labelled by two human recruiters.",
        "Run the fairness audit of Section 8.1 and report rank changes.",
        "Replace the comma rule with part-of-speech evidence (a line with a verb is not a list).",
        "Grow the taxonomy semi-automatically from job postings, with human review.",
        "Learn fusion weights only once enough jobs exist to cross-validate them reliably.",
        "Support Indian-language and code-mixed resumes with a multilingual encoder.",
    ], numbered=True)


REFERENCES = [
    "Salton, G., Buckley, C.: Term-weighting approaches in automatic text retrieval. Information Processing & Management 24(5), 513–523 (1988).",
    "Robertson, S., Zaragoza, H.: The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval 3(4), 333–389 (2009).",
    "Manning, C.D., Raghavan, P., Schütze, H.: Introduction to Information Retrieval. Cambridge University Press (2008).",
    "Mikolov, T., Chen, K., Corrado, G., Dean, J.: Efficient estimation of word representations in vector space. arXiv:1301.3781 (2013).",
    "Vaswani, A., et al.: Attention is all you need. In: Advances in Neural Information Processing Systems 30 (2017).",
    "Devlin, J., Chang, M.-W., Lee, K., Toutanova, K.: BERT: Pre-training of deep bidirectional transformers for language understanding. In: Proc. NAACL-HLT, pp. 4171–4186 (2019).",
    "Reimers, N., Gurevych, I.: Sentence-BERT: Sentence embeddings using siamese BERT-networks. In: Proc. EMNLP-IJCNLP, pp. 3982–3992 (2019).",
    "Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., Zhou, M.: MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. In: Advances in Neural Information Processing Systems 33 (2020).",
    "Zhang, T., Kishore, V., Wu, F., Weinberger, K.Q., Artzi, Y.: BERTScore: Evaluating text generation with BERT. In: Proc. ICLR (2020).",
    "Zhu, C., Zhu, H., Xiong, H., Ma, C., Xie, F., Ding, P., Li, P.: Person-job fit: Adapting the right talent for the right job with joint representation learning. ACM Transactions on Management Information Systems 9(3), 12 (2018).",
    "Qin, C., Zhu, H., Xu, T., Zhu, C., Jiang, L., Chen, E., Xiong, H.: Enhancing person-job fit for talent recruitment: An ability-aware neural network approach. In: Proc. SIGIR, pp. 25–34 (2018).",
    "Lavi, D., Medentsev, V., Graus, D.: consultantBERT: Fine-tuned siamese Sentence-BERT for matching jobs and job seekers. arXiv:2109.06501 (2021).",
    "Järvelin, K., Kekäläinen, J.: Cumulated gain-based evaluation of IR techniques. ACM Transactions on Information Systems 20(4), 422–446 (2002).",
    "Cohen, J.: Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. Psychological Bulletin 70(4), 213–220 (1968).",
    "Landis, J.R., Koch, G.G.: The measurement of observer agreement for categorical data. Biometrics 33(1), 159–174 (1977).",
    "Bogen, M., Rieke, A.: Help Wanted: An Examination of Hiring Algorithms, Equity, and Bias. Upturn, Washington, DC (2018).",
    "Raghavan, M., Barocas, S., Kleinberg, J., Levy, K.: Mitigating bias in algorithmic hiring: Evaluating claims and practices. In: Proc. ACM FAT*, pp. 469–481 (2020).",
    "Dastin, J.: Amazon scraps secret AI recruiting tool that showed bias against women. Reuters, 10 October 2018.",
    "Efron, B., Tibshirani, R.J.: An Introduction to the Bootstrap. Chapman & Hall/CRC (1993).",
    "Pedregosa, F., et al.: Scikit-learn: Machine learning in Python. Journal of Machine Learning Research 12, 2825–2830 (2011).",
]


def references(doc, num):
    num.h1(doc, "References", numbered=False)
    for i, r in enumerate(REFERENCES, 1):
        p = para(doc, f"[{i}]  {r}", align="left", indent=False, size=10, after=3)
        p.paragraph_format.left_indent = __import__("docx.shared", fromlist=["Cm"]).Cm(0.9)
        p.paragraph_format.first_line_indent = __import__("docx.shared", fromlist=["Cm"]).Cm(-0.9)


def appendices(doc, num):
    num.h1(doc, "Appendix A — Annotation Guideline", numbered=False)
    para(doc, "The text below was the only instruction given to the annotators in every round.", indent=False)
    table(doc, "Relevance grades used by the annotators.", ["Grade", "Meaning"],
          [["3", "Ideal: meets essentially all requirements with real evidence (jobs, projects) and the experience asked for."],
           ["2", "Good: meets most requirements with evidence; small gaps (one missing tool, a bit less experience)."],
           ["1", "Partial: some relevant skills or adjacent background, but clear gaps."],
           ["0", "Not relevant: different field or almost none of the requirements."]],
          [1.6, 14.0], align=["center", "left"])
    bullets(doc, [
        "Judge evidence, not keywords. A skill only listed, with nothing showing it was used, counts for less. "
        "A resume that copies the job ad's wording but shows no real work is at most 1.",
        "Different words for the same skill count (e.g. “neural networks” for deep learning).",
        "Under the required years: lower by about one grade when the gap is large; overqualification is not a penalty.",
        "“Nice to have” items only separate 2 from 3; they never make a resume relevant on their own.",
        "Judge each (job, resume) pair on its own; do not rank resumes against each other.",
    ])
    num.h1(doc, "Appendix B — Running the Project", numbered=False)
    table(doc, "Commands.", ["Purpose", "Command"],
          [["Get the code", "git clone https://github.com/2005Maverick/RESUME-LENS.git"],
           ["Install", "pip install -r requirements.txt"], ["Web application", "streamlit run app.py"],
           ["Command line", "python cli.py samples/jobs/ml_engineer.txt samples/resumes"],
           ["Development evaluation", "python evaluate.py --tune"], ["Final test", "python evaluate.py --split test"],
           ["Tests", "python -m pytest -q"],
           ["Report figures", "python report/fig_diagrams.py; python report/fig_charts.py"]],
          [4.4, 11.2], align=["left", "left"])
    para(doc, "The first run downloads the all-MiniLM-L6-v2 model (about 90 MB) once; without it the system runs "
              "on skills and TF-IDF and says so in the interface.", indent=False)
