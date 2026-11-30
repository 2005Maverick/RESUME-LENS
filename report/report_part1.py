"""Report text, part 1: front matter and chapters 1-4."""
from __future__ import annotations

from docx.enum.text import WD_ALIGN_PARAGRAPH

from docx_helpers import (ACCENT, MUTED, Cm, Pt, bullets, callout, equation, figure, front_heading,
                          page_break, para, table, toc)

TITLE = "ResumeLens"
SUBTITLE = "Explainable Resume–Job Matching with Evidence-Weighted Skill Extraction and Sentence-Embedding Alignment"


TEAM = [("Pranav Singh Puri", "500122453"), ("Aniruddh Vijayvargia", "500125613")]
GUIDE = "Sushil Ghildiyal"
SCHOOL = "School of Computer Science"
UNIVERSITY = "University of Petroleum and Energy Studies"
REPO_URL = "https://github.com/2005Maverick/RESUME-LENS"


def _team_table(doc):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx_helpers import ACCENT_HEX, HEADER_FILL, _shade, add_runs
    t = doc.add_table(rows=1 + len(TEAM), cols=2)
    t.alignment = 1
    rows = [("Name", "SAP ID")] + TEAM
    for i, (a, b) in enumerate(rows):
        for j, v in enumerate((a, b)):
            c = t.rows[i].cells[j]
            c.width = Cm(6.4 if j == 0 else 3.6)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            add_runs(p, v, size=12, bold=(i == 0), color=ACCENT if i == 0 else None)
            if i == 0:
                _shade(c, HEADER_FILL)
    bd = OxmlElement("w:tblBorders")
    for edge, val in (("top", "single"), ("bottom", "single"), ("insideH", "single"),
                      ("left", "nil"), ("right", "nil"), ("insideV", "nil")):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), val)
        if val != "nil":
            e.set(qn("w:sz"), "6")
            e.set(qn("w:color"), ACCENT_HEX)
        bd.append(e)
    t._tbl.tblPr.append(bd)


def cover(doc):
    from docx_helpers import FIG, band, cover_border, rule
    cover_border(doc)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(FIG.parent / "assets" / "upes_logo.png"), width=Cm(6.2))
    para(doc, UNIVERSITY.upper(), align="center", size=12.5, bold=True, indent=False, after=0)
    para(doc, f"{SCHOOL}  ·  Dehradun, Uttarakhand", align="center", size=11, color=MUTED,
         indent=False, after=14)
    band(doc, "B.TECH PROJECT REPORT  ·  NATURAL LANGUAGE PROCESSING", size=10)
    para(doc, "", after=22)
    para(doc, TITLE, align="center", size=40, bold=True, color=ACCENT, indent=False, after=2)
    rule(doc, after=8).paragraph_format.left_indent = Cm(5.2)
    doc.paragraphs[-1].paragraph_format.right_indent = Cm(5.2)
    for i, line in enumerate(["Explainable Resume–Job Matching with",
                              "Evidence-Weighted Skill Extraction and",
                              "Sentence-Embedding Alignment"]):
        para(doc, line, align="center", size=14.5, italic=True, indent=False, after=18 if i == 2 else 0)
    para(doc, "A project report submitted in partial fulfilment of the requirements for the award of the "
              "degree of", align="center", size=10.5, color=MUTED, indent=False, after=0)
    para(doc, "Bachelor of Technology in Computer Science and Engineering", align="center", size=11.5,
         bold=True, indent=False, after=24)
    para(doc, "SUBMITTED BY", align="center", size=9.5, bold=True, color=MUTED, indent=False, after=4)
    _team_table(doc)
    para(doc, "", after=16)
    para(doc, "UNDER THE GUIDANCE OF", align="center", size=9.5, bold=True, color=MUTED, indent=False, after=2)
    para(doc, GUIDE, align="center", size=14, bold=True, color=ACCENT, indent=False, after=0)
    para(doc, f"{SCHOOL}, UPES", align="center", size=10.5, color=MUTED, indent=False, after=26)
    para(doc, "November 2026", align="center", size=11.5, bold=True, indent=False, after=2)
    para(doc, f"Source code: {REPO_URL}", align="center", size=9.5, color=MUTED, indent=False, after=0)


def front_matter(doc, num):
    cover(doc)

    # ---------------- abstract ----------------
    page_break(doc)
    doc.add_heading("Abstract", level=1)
    para(doc, "Recruiters screen hundreds of resumes per opening, and the keyword filters that help them are "
              "easy to game and never explain their decisions. This project presents **ResumeLens**, an "
              "explainable natural-language-processing (NLP) system that ranks resumes against a job "
              "description and decomposes every score into the evidence behind it. ResumeLens fuses three "
              "signals: (i) dictionary-based skill named-entity recognition with alias normalisation, "
              "coordination handling and one-hop skill implication; (ii) lexical TF-IDF cosine similarity; "
              "and (iii) semantic alignment, in which each job requirement is matched to its most similar "
              "resume line using a pre-trained sentence encoder (all-MiniLM-L6-v2), in the spirit of BERTScore. "
              "A rule-based line classifier separates *evidence* (sentences describing work) from *claims* "
              "(skill lists, objectives), and every signal discounts claims, which makes the system robust to "
              "keyword stuffing. A multiplicative experience gate, whose strength is derived from the "
              "annotation guideline rather than tuned, penalises unmet experience requirements.")
    para(doc, "The system was evaluated on 190 job–resume pairs (5 job descriptions, 40 resumes) graded 0–3 by "
              "two independent blind annotators with adjudication (quadratic-weighted Cohen's κ = 0.86–0.96). "
              "A strict three-round protocol was followed in which a test set is used only once. The first "
              "model failed its held-out test (NDCG@5 0.660 against a TF-IDF baseline of 0.685); error "
              "analysis traced the failure to the experience gate, which led to the claim-versus-evidence "
              "design of version 2. On the development data, v2 reaches NDCG@5 = 0.935 against 0.702 for "
              "TF-IDF (bootstrap 95% CI of the gain [+0.016, +0.433]). On the untouched final test, v2 has the "
              "best rank correlation with the gold grades (Spearman ρ = 0.761 vs 0.677) and ties TF-IDF on "
              "NDCG@5 (0.910 vs 0.904). On the only full-size candidate pool in that test it scores 0.948 "
              "against 0.656. The report documents the design, the implementation (a Streamlit application "
              "with per-candidate explanations), the evaluation and its limitations.")
    p = para(doc, "**Keywords:** resume screening, person–job fit, named-entity recognition, TF-IDF, sentence "
                  "embeddings, explainable AI, learning-to-rank evaluation, inter-annotator agreement.",
             indent=False, before=6)

    # ---------------- lists ----------------
    page_break(doc)
    front_heading(doc, "Table of Contents")
    toc(doc, "toc")
    page_break(doc)
    front_heading(doc, "List of Figures")
    toc(doc, "fig")
    page_break(doc)
    front_heading(doc, "List of Tables")
    toc(doc, "tab")
    para(doc, "", after=12)
    front_heading(doc, "Abbreviations")
    abbr = [("ATS", "Applicant tracking system"), ("CI", "Confidence interval"), ("CV", "Cross-validation"),
            ("DCG / NDCG", "(Normalised) discounted cumulative gain"), ("DFD", "Data-flow diagram"),
            ("IDF", "Inverse document frequency"), ("JD", "Job description"), ("NER", "Named-entity recognition"),
            ("NLP", "Natural language processing"), ("P@k", "Precision at rank k"),
            ("TF-IDF", "Term frequency – inverse document frequency"), ("κ", "Cohen's kappa (agreement)")]
    table(doc, "Abbreviations used in this report.", ["Abbreviation", "Meaning"],
          [list(a) for a in abbr], [4.0, 11.0], align=["left", "left"])


def chapter1(doc, num):
    num.h1(doc, "Introduction")
    num.h2(doc, "Background and motivation")
    para(doc, "Hiring starts with screening: a recruiter compares each incoming resume with a job description "
              "(JD) and decides whom to shortlist. With hundreds of applicants per opening, most organisations "
              "rely on applicant tracking systems (ATS) that filter resumes by keywords. Keyword filters have "
              "two well-known weaknesses. First, they are **easy to game**: a candidate who pastes the JD's "
              "words into a skills section passes the filter without having done the work. Second, they are "
              "**opaque**: the recruiter sees a pass/fail decision or a single number, not the reasons, so "
              "errors cannot be noticed or corrected. Industry reporting on automated hiring tools has also "
              "shown how opaque models can encode bias [[ref]]".replace("[[ref]]", "[16, 17]") + ".")
    para(doc, "Resume–job matching is a natural NLP problem. It needs entity recognition (which skills are "
              "mentioned), lexical and semantic similarity (does the resume talk about the same things as the "
              "JD, possibly in different words), information extraction (years of experience) and, above all, "
              "a way to tell *claims* from *evidence*. This project builds such a system and, just as "
              "importantly, measures it honestly.")
    num.h2(doc, "Problem statement")
    callout(doc, "Problem statement",
            "Given a job description J and a pool of resumes {R1 … Rn}, produce a ranking of the resumes by "
            "fit to J, together with a human-readable explanation of each score, such that (a) candidates who "
            "show relevant work rank above candidates who only list keywords, (b) paraphrased experience is "
            "recognised, and (c) the quality of the ranking is measured against independent human-style "
            "judgements on data the system was not tuned on.")
    num.h2(doc, "Objectives")
    bullets(doc, [
        "**O1 — Extraction.** Recognise skills (with aliases such as *k8s* → Kubernetes), requirement "
        "structure (required vs preferred, “X or Y”) and years of experience from free text.",
        "**O2 — Matching.** Combine lexical (TF-IDF) and semantic (sentence-embedding) similarity with "
        "skill coverage into one score.",
        "**O3 — Robustness.** Discount claims (skill lists, objectives) relative to evidence, so keyword "
        "stuffing does not win.",
        "**O4 — Explainability.** Show, per candidate, the contribution of each signal, the matched and "
        "missing requirements, and the resume line that supports each requirement.",
        "**O5 — Rigorous evaluation.** Build blind-labelled test sets, report agreement, ranking metrics, "
        "ablations and confidence intervals, and never tune on a test set.",
        "**O6 — Usability.** Deliver a web application, a command-line tool and reproducible scripts.",
    ], numbered=False)
    num.h2(doc, "Contributions")
    para(doc, "The main contributions of this work are:")
    bullets(doc, [
        "A **claim-versus-evidence line classifier** whose trust weights are applied consistently to every "
        "signal (skills, semantic alignment, years), shown to fix a keyword-stuffing failure that an "
        "additive design could not.",
        "A **requirement-level semantic alignment** (max-similarity, BERTScore-style) that gives both a score "
        "and the supporting line for each requirement.",
        "An **evaluation protocol** with three labelling rounds, two blind annotators per round, "
        "adjudication, Cohen's κ, NDCG@k, Spearman correlation, paired bootstrap CIs and ablations, "
        "including an honestly reported failure of the first model.",
        "An open, tested implementation (1,206 lines of Python, 37 automated tests) with a Streamlit "
        "interface whose visual design mirrors the score decomposition.",
    ])
    num.h2(doc, "Organisation of the report")
    para(doc, "Chapter 2 reviews related work. Chapter 3 presents requirements and system design. Chapter 4 "
              "details the NLP methodology with equations. Chapter 5 describes the implementation and testing. "
              "Chapter 6 sets out the data, annotation and evaluation protocol, and Chapter 7 reports and "
              "discusses the results. Chapter 8 covers ethics and limitations, and Chapter 9 concludes.")


def chapter2(doc, num):
    num.h1(doc, "Literature Review")
    num.h2(doc, "Lexical retrieval")
    para(doc, "The vector-space model represents documents as weighted term vectors and compares them by cosine "
              "similarity. Term weighting with term frequency and inverse document frequency (TF-IDF) was "
              "systematised by Salton and Buckley [1]; probabilistic variants such as BM25 [2] remain strong "
              "baselines in information retrieval [3]. Lexical methods are fast, transparent and need no "
              "training data, but they fail when the same idea is expressed in different words (vocabulary "
              "mismatch) and they reward repetition of the query's words, which is exactly what keyword "
              "stuffing exploits.")
    num.h2(doc, "Distributed and contextual representations")
    para(doc, "Word embeddings such as word2vec [4] map words to dense vectors in which related words are close. "
              "Transformer encoders [5] and BERT [6] produce contextual token representations. For sentence-"
              "level similarity, Sentence-BERT [7] fine-tunes siamese BERT networks so that the cosine of two "
              "sentence vectors reflects semantic similarity, and MiniLM [8] distils such models into small, "
              "fast encoders; the all-MiniLM-L6-v2 model used here produces 384-dimensional vectors. "
              "BERTScore [9] showed that greedy maximum-similarity alignment between the parts of two texts is "
              "a robust similarity measure; ResumeLens applies the same idea at the level of requirement and "
              "resume lines.")
    num.h2(doc, "Person–job fit")
    para(doc, "Person–job fit has been studied as a supervised learning problem on large proprietary datasets. "
              "Zhu et al. [10] learn joint representations of jobs and resumes with convolutional networks; "
              "Qin et al. [11] propose an ability-aware neural network that models requirement-level matching "
              "with attention; Lavi et al. [12] fine-tune a siamese Sentence-BERT (consultantBERT) on "
              "recruiter decisions. These methods need thousands of labelled pairs and offer limited "
              "explanations. Our setting, a student project with about two hundred labelled pairs, calls for a "
              "pre-trained encoder used as a feature and a transparent decision layer.")
    num.h2(doc, "Explainability and fairness in hiring")
    para(doc, "Automated hiring raises fairness concerns. Bogen and Rieke [16] survey how screening tools can "
              "replicate historical bias, and Raghavan et al. [17] examine vendors' claims about bias "
              "mitigation. A widely reported case involved an experimental recruiting model that learned to "
              "penalise resumes containing words associated with women [18]. These works motivate two design "
              "choices in ResumeLens: no demographic features, and a decomposed, inspectable score instead of "
              "a black box.")
    num.h2(doc, "Evaluation methodology")
    para(doc, "Ranking quality with graded relevance is measured with normalised discounted cumulative gain "
              "(NDCG) [13]. Agreement between annotators is measured with Cohen's kappa [14], whose weighted "
              "form gives partial credit for near-misses on ordinal scales; Landis and Koch [15] provide the "
              "common interpretation bands. Confidence intervals for differences between systems can be "
              "obtained by bootstrap resampling [19].")
    num.h2(doc, "Research gap")
    table(doc, "Comparison of approaches to resume–job matching.",
          ["Approach", "Paraphrase", "Stuffing-robust", "Explains score", "Labels needed"],
          [["Keyword / ATS filter", "No", "No", "Partly", "None"],
           ["TF-IDF / BM25 [1, 2]", "No", "No", "Shared terms", "None"],
           ["Supervised neural fit [10–12]", "Yes", "Learned", "Limited", "Thousands"],
           ["Sentence embeddings only [7, 8]", "Yes", "No", "No", "None"],
           ["**ResumeLens (this work)**", "**Yes**", "**By design**", "**Per signal + line**", "**None (eval only)**"]],
          [5.2, 2.3, 2.6, 3.0, 2.8], bold_rows=(4,))
    para(doc, "No approach in Table 2 is at once robust to stuffing, able to recognise paraphrase, explainable "
              "and usable without training data. ResumeLens targets that combination, and evaluates it with a "
              "protocol strong enough to show where it does and does not beat a lexical baseline.")


def chapter3(doc, num):
    num.h1(doc, "System Analysis and Design")
    num.h2(doc, "Requirements")
    table(doc, "Functional requirements.", ["ID", "Requirement"],
          [["FR1", "Accept a job description (pasted text) and one or more resumes (.txt or .pdf)."],
           ["FR2", "Extract skills, requirement groups, years of experience and line labels."],
           ["FR3", "Compute skill, lexical and semantic signals and a final score per resume."],
           ["FR4", "Rank resumes and assign a verdict (strong / good / partial / weak)."],
           ["FR5", "Explain each score: per-signal contribution, matched and missing requirements, "
                   "supporting resume line per requirement, highlighted resume text."],
           ["FR6", "Let the user change signal weights and gate strength and see the ranking update."],
           ["FR7", "Export the shortlist as CSV; offer a command-line interface."],
           ["FR8", "Evaluate rankings against gold labels with ablations and confidence intervals."]],
          [1.6, 14.0], align=["left", "left"])
    table(doc, "Non-functional requirements.", ["ID", "Requirement", "How it is met"],
          [["NFR1", "Runs on a laptop CPU, no GPU", "22.7 M-parameter encoder; features cached per pool"],
           ["NFR2", "Graceful degradation", "If the encoder is unavailable, its weight is dropped and the rest renormalised"],
           ["NFR3", "Safety of rendered text", "All resume text and names are HTML-escaped (tested)"],
           ["NFR4", "Reproducibility", "Fixed seeds; every figure and table regenerated by scripts"],
           ["NFR5", "Maintainability", "Small modules (largest: 178 lines); 37 automated tests"]],
          [1.6, 5.2, 8.8], align=["left", "left", "left"])
    num.h2(doc, "System architecture")
    para(doc, "ResumeLens is organised in five layers (Figure 1). The input layer reads the JD, the resumes, the "
              "skill taxonomy and the sentence encoder. Pre-processing normalises and tokenises text, "
              "classifies every resume line as evidence, list or summary, and parses the JD into required and "
              "preferred requirement groups. The signal layer computes four quantities per pair; the scoring "
              "layer fuses them; the presentation layer renders the ranking and its explanations.")
    figure(doc, "fig_architecture.png", "Layered architecture of ResumeLens. Dashed arrows show the line trust "
                                         "weights produced by the line classifier flowing into three signals.")
    num.h2(doc, "Data-flow diagrams")
    para(doc, "Figure 2(a) is the context diagram: the recruiter supplies a JD and receives a ranked, explained "
              "shortlist; candidates supply resumes; the embedding model is downloaded once; annotators supply "
              "gold grades for offline evaluation. Figure 2(b) decomposes the system into six processes and "
              "three data stores.")
    figure(doc, "fig_dfd.png", "Data-flow diagrams: (a) level 0 context diagram; (b) level 1 processes and data stores.")
    num.h2(doc, "Module design")
    para(doc, "The core package *resumelens/* has no user-interface dependencies, so the same code serves the web "
              "application, the command-line tool and the evaluation scripts (Figure 3, Table 5).")
    figure(doc, "fig_modules.png", "Module dependency diagram. Blue: core NLP package; purple: entry points.", 14.5)
    table(doc, "Modules and responsibilities.", ["Module", "Responsibility"],
          [["preprocess.py", "Unicode normalisation, tokenisation, years-of-experience extraction"],
           ["sections.py", "Line classification (evidence / list / summary) and trust weights"],
           ["skills.py", "Taxonomy loading, n-gram skill NER, implication, JD requirement groups, spans"],
           ["semantic.py", "Sentence-embedding requirement-to-line alignment with an embedding cache"],
           ["matcher.py", "Feature extraction, weight validation, score fusion, ranking, verdicts"],
           ["io_utils.py", "Reading .txt and .pdf (pypdf) files"],
           ["ui/components.py", "Escaped HTML for score bars, cards, highlighted resumes, alignment rows"],
           ["app.py / cli.py", "Streamlit application and command-line interface"],
           ["evaluate.py, eval/build_gold.py", "Metrics, ablations, bootstrap, CV tuning; gold merging and κ"]],
          [4.6, 11.0], align=["left", "left"])
    num.h2(doc, "Technology stack")
    table(doc, "Technology stack.", ["Layer", "Choice", "Reason"],
          [["Language", "Python 3.11", "NLP ecosystem, readability"],
           ["Lexical model", "scikit-learn TfidfVectorizer", "Standard, tested implementation [20]"],
           ["Semantic model", "sentence-transformers, all-MiniLM-L6-v2", "Small, CPU-friendly sentence encoder [7, 8]"],
           ["PDF parsing", "pypdf", "Pure-Python text extraction"],
           ["Statistics", "NumPy, SciPy", "Bootstrap, Spearman correlation"],
           ["Interface", "Streamlit", "Rapid, interactive data apps"],
           ["Testing", "pytest", "Unit, behaviour and safety tests"]],
          [3.2, 6.2, 6.2], align=["left", "left", "left"])


def chapter4(doc, num):
    num.h1(doc, "Methodology")
    para(doc, "This chapter defines every step of the pipeline precisely. Notation: J is a job description, R a "
              "resume, Q the set of requirement lines of J, L the set of content lines of R, and φ(·) the "
              "sentence encoder.")
    num.h2(doc, "Text pre-processing")
    para(doc, "Text is Unicode-normalised (NFKD, accents folded to ASCII), lower-cased, and bullets and repeated "
              "whitespace are collapsed. A regular-expression tokeniser keeps technical tokens intact: *c++*, "
              "*c#*, *node.js* and *ci/cd* survive as single tokens, which general-purpose tokenisers split. "
              "Stop words (scikit-learn's English list plus resume-generic words such as *experience* and "
              "*knowledge*) are removed for the lexical signal only.")
    num.h2(doc, "Claim-versus-evidence line classification")
    para(doc, "A recruiter trusts “Cut p95 latency from 1.8 s to 400 ms by rewriting PostgreSQL queries” more "
              "than “Skills: PostgreSQL”. ResumeLens encodes this with a line classifier (Figure 4). Each line "
              "receives one label: **list** (inside a Skills/Tools section, an inline “Skills:” line, or a "
              "keyword list of at least four comma-separated items averaging at most three words), **summary** "
              "(Objective/Summary/Profile), or **evidence** (everything else). Lists and summaries are *claims* "
              "with trust weight τ = 0.6; evidence has τ = 1 (Figure 5).")
    figure(doc, "fig_classifier_flow.png", "Decision procedure of the line classifier.", 14.5)
    figure(doc, "fig_claims.png", "Example lines with their labels and trust weights.", 14.5)
    para(doc, "The classifier is deliberately simple and auditable. Its key property is that the same trust "
              "weights are applied to *every* downstream signal: skill coverage, semantic alignment and (for "
              "lists) years of experience. Section 7.2 shows why this consistency matters.")
    num.h2(doc, "Skill named-entity recognition")
    para(doc, "Skills are recognised with a curated taxonomy of 46 canonical skills in six categories, 76 "
              "aliases and 17 implication rules. Alias keys are tokenised exactly like the text, and the "
              "matcher scans each line left to right trying n-grams from n = 4 down to 1, keeping the longest "
              "hit (Figure 6a). Ambiguous aliases that collide with ordinary English (*go*, *rest*, *express*, "
              "*cv*) were removed after they produced false positives; a regression test guards this. A "
              "one-hop implication graph (Figure 6b) credits indirect evidence: using pandas implies Python at "
              "0.8 of the source line's weight.")
    figure(doc, "fig_skill_graph.png", "(a) Longest-match n-gram lookup with alias normalisation; (b) the "
                                        "skill implication graph.")
    para(doc, "Each skill s found in a resume receives an evidence strength e(s) equal to the highest trust weight "
              "of any line mentioning it, or 0.8 × that weight if it is only implied, so e(s) ∈ {0, 0.48, 0.6, "
              "0.8, 1}.")
    num.h2(doc, "Job-description requirement parsing")
    para(doc, "The JD is split into **required** and **preferred** sections using heading cues (“Requirements”, "
              "“Nice to have”, “Preferred”) and inline cues (“… is a plus”). Skills on a line that contains "
              "“or” form one requirement *group* G, satisfied by any member: “PyTorch or TensorFlow” is one "
              "requirement, not two. Skill coverage is the evidence-weighted share of groups met, with "
              "preferred groups counting half:")
    equation(doc, num, "eq_skill", width_cm=14.0)
    para(doc, "where 𝓡 and 𝓟 are the required and preferred groups and c(G) is the strongest evidence for any "
              "skill in G.", indent=False)
    num.h2(doc, "Lexical similarity")
    para(doc, "The JD and all resumes in the pool are vectorised together with TF-IDF over word unigrams and "
              "bigrams with sublinear term frequency, as implemented in scikit-learn (smoothed IDF), and "
              "compared by cosine:")
    equation(doc, num, "eq_tfidf", width_cm=14.0)
    para(doc, "For explanation, the element-wise product of the JD and resume vectors gives each term's "
              "contribution; the top eight are shown as “shared key terms”.", indent=False)
    num.h2(doc, "Semantic requirement alignment")
    para(doc, "Whole-document embeddings blur a resume into one vector, and MiniLM truncates long inputs. "
              "Instead, every requirement line q of the JD is embedded and aligned to its most similar resume "
              "line ℓ, the cosine being multiplied by the line's trust weight τ_ℓ:")
    equation(doc, num, "eq_sem", width_cm=14.0)
    para(doc, "Figure 7 shows the full requirement × line matrix for one candidate. The orange cells are the "
              "selected alignments; each becomes a row of the explanation table in the application. Because "
              "claim lines are discounted, copying the JD into an Objective cannot saturate this signal. "
              "Embeddings are cached per line, so a pool is encoded once.")
    figure(doc, "fig_alignment_heatmap.png", "Semantic alignment matrix for one development candidate against "
                                              "the Backend Developer JD. Rows: requirements; columns: resume lines.")
    num.h2(doc, "Experience extraction and the experience gate")
    para(doc, "Years of experience are extracted by rules applied to non-list lines: explicit totals (“3+ years”, "
              "“1.5 yrs”, “four years”, “18 months”), and, only if no total is stated, open date ranges "
              "(“since 2019”, “2021 – present”) on lines without degree words. An explicit “Fresher” means zero "
              "years; if nothing is stated the value is unknown. Experience fit is:")
    equation(doc, num, "eq_exp", width_cm=14.0)
    para(doc, "Experience enters as a multiplicative gate rather than an additive term, mirroring ATS knock-out "
              "rules: a shortfall scales the whole score down and cannot be compensated by wording. The gate "
              "strength g = 0.3 is derived from the annotation guideline, which lowers a fit by “about one "
              "grade” (of 0–3) for a large experience gap, i.e. roughly 30% (Figure 8).")
    figure(doc, "fig_gate_curve.png", "Score multiplier as a function of the experience ratio for several gate "
                                       "strengths.", 12.5)
    num.h2(doc, "Score fusion, degradation and calibration")
    equation(doc, num, "eq_score", width_cm=13.5)
    para(doc, "The weights (0.45, 0.10, 0.45) were fixed **before any labels existed**: equal weight on what "
              "the candidate can do (skills) and what they describe (meaning), with a small weight on wording. "
              "Section 7.7 shows that tuning them by grid search does not generalise. If a signal is "
              "unavailable at run time (for example, no embedding model), its weight is dropped and the others "
              "are renormalised. Verdict bands were calibrated on the development data as midpoints between "
              "the median scores of adjacent gold grades (Table 7).")
    table(doc, "Verdict bands and their calibration (development data).",
          ["Verdict", "Score range", "Median score of grade below / above"],
          [["Strong match", "≥ 0.47", "grade 2: 0.40  /  grade 3: 0.51"],
           ["Good match", "0.33 – 0.47", "grade 1: 0.26  /  grade 2: 0.40"],
           ["Partial match", "0.20 – 0.33", "grade 0: 0.13  /  grade 1: 0.26"],
           ["Weak match", "< 0.20", "—"]], [4.0, 3.6, 8.0])
    num.h2(doc, "Worked example: score decomposition")
    para(doc, "Figure 9 decomposes the scores of the ten best candidates for the Backend Developer (Python) JD. "
              "The bar lengths are the actual contributions in Equation (4.5). Two cases illustrate the design. "
              "The keyword-stuffed resume (*vikram_stuffed*, gold grade 0) gets the largest TF-IDF "
              "contribution of all — it copies the JD — but its skills and meaning bars are short because they "
              "come from claim lines; it falls to fourth place, whereas TF-IDF alone ranks it first. "
              "*diya_backend* (gold 2) loses a visible, hatched share to the experience gate: the resume shows "
              "one year against the two required.")
    figure(doc, "fig_decomposition.png", "Score decomposition for the Backend Developer (Python) job "
                                          "(development data, 30 candidates).")
