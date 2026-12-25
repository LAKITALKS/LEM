# The Lazaros–Eudora Method (LEM)

**Research status: Paused — December 2026.** December 2027 is a date for a review,
not an automatic restart.

**Author:** Lazaros Varvatis, sole human author. He conceived and directs the project
and bears the scientific responsibility for the claims and released materials. The name
“Eudora” refers to AI collaboration; it does not name a second scientific author. Four
AI systems (Eudora, Claude, Gemini and Codex) assisted with drafting, code, experiments
and review. None of them is an author or co-author. Their roles are listed in
[section 16 of the report](research/LEM_EXPERIMENTAL_RESEARCH_REPORT_2026.md#16-author-ai-contributions-and-conflicts-of-interest).

**Start here:** [Experimental Research Report 2026](research/LEM_EXPERIMENTAL_RESEARCH_REPORT_2026.md)
· [Evidence Matrix 2026](research/LEM_EVIDENCE_MATRIX_2026.md)

> **Read this correction first:** [LEM I archival erratum](paper/ARCHIVE_ERRATUM.md).
> The existing Zenodo [v2.1.0 archival edition](https://doi.org/10.5281/zenodo.21268033)
> contains known scientific and bibliographic errors. Its PDF remains an unchanged
> historical artifact. Read and cite the [corrected edition v2.2.0](https://doi.org/10.5281/zenodo.22973258)
> ([current PDF](https://zenodo.org/records/22973258/files/LEM-I-v2.2.0-corrected.pdf?download=1)).
> Its [source commit](https://github.com/LAKITALKS/LEM/commit/854849765c8ee01356e3ea520de5fe9ed2169eb2)
> and deposited correction note document the publication build.

## Results in brief

The hypothesis as a whole is neither confirmed nor refuted. In the setups tested
in 2026:

- **Readable while the text is there.** The life situation a synthetic conversation
  was about could be read from a model's activations at a neutral sentence, as long
  as the conversation was still in the context.
- **No separable character signal at the planned point.** The weak trace of a character
  played by a language model could not be separated from context length. This does not
  show that length explains all of it.
- **An open positive observation.** In an exploratory analysis of 42 conversations
  that had already been evaluated, activations averaged over many rounds improved a text
  comparison (AUC 0.762 against 0.676). The order of the rounds did not help. Writing
  habits may explain the gain, and it has not been tested with new conversations.
- **No demonstrated gain over text.** Activation, time and topology features did not
  demonstrably improve a text classifier in LEM-II-Light.
- **The core is untested.** Return after a perturbation was never measured, and no
  experiment recorded model activations for real people.
- **One narrow reading is excluded.** Information from an earlier conversation cannot
  survive a complete reset of a frozen model. Similar new input may still recreate
  similar states.
- **The original question stays open.** Whether exceptional, long, creative and
  intellectually demanding exchanges between a real person and a model produce a
  distinctive, recurring structure has not been tested sufficiently
  ([section 13.1 of the report](research/LEM_EXPERIMENTAL_RESEARCH_REPORT_2026.md#131-the-question-that-motivated-lem)).
- **Main yield:** eleven documented measurement and interpretation pitfalls. Some can
  imitate a personal signature or a return, others can hide a real effect.

## Which document has which status

| Document | Status |
|---|---|
| [LEM I v2.2.0](https://doi.org/10.5281/zenodo.22973258) on Zenodo | **Published paper**, current edition; self-published, not peer reviewed. Cite this one for LEM I. |
| [LEM I v2.1.0](https://doi.org/10.5281/zenodo.21268033) on Zenodo | Historical edition with known errors. |
| [v2.3.0](paper/lem_paper_correction_draft.pdf) in `paper/` | **Unpublished working draft.** Adds the Toy V2 robustness check. |
| [Experimental Research Report 2026](research/LEM_EXPERIMENTAL_RESEARCH_REPORT_2026.md) and [Evidence Matrix 2026](research/LEM_EVIDENCE_MATRIX_2026.md) | **Later research notes** on all experiments. Not peer reviewed, no DOI. |
| [LEM-II-Light research note](research/LEM_II_LIGHT_RESEARCH_NOTE.md) | Research note on one study (September 2026); protocol and aggregate evidence in [Draft PR #2](https://github.com/LAKITALKS/LEM/pull/2). The follow-up it announces was carried out in a changed form; see the report. |
| [v1.0 framework](LEM_v1.0_Topological_Framework.md) and versions 0.1 to 0.3 | Historical hypotheses. The original wording of each version is linked in [section 2 of the report](research/LEM_EXPERIMENTAL_RESEARCH_REPORT_2026.md#2-the-original-vision-and-how-it-changed). |

## Research question and evidence

LEM asks whether repeated interaction with a person produces reproducible
patterns in a language model's internal representations, across fresh sessions,
topics and controlled perturbations. A frozen model's activations depend on its
current input and available history. This hypothesis does **not** imply that a
person changes the model's weights during ordinary inference or that an old
conversation survives an empty-context reset.

| Proposed measurement | Current status |
|---|---|
| Repeatable user region, single-vector and cluster signatures | Untested with real users. With played characters: no signal separable from context length at the pre-specified probe, inconclusive elsewhere. |
| User-specific trajectory shapes across independent sessions | Untested with real users. With played characters, neither the order of the rounds nor the shape of the point cloud gave a stable advantage (exploratory). |
| User-specific attractor with return after perturbation | Untested. The return experiment stopped for technical reasons, and an instrument check showed that the method has to be rebuilt first. A cluster or long-lived loop alone does not establish an attractor. |
| Cross-model correspondence and controlled reactivation | Untested; representation spaces require explicit alignment and causal intervention. |
| Distinctive structure from exceptional, long, creative or intellectually demanding exchanges | Untested. Part of the original motivation behind LEM, kept as an open hypothesis. |
| Cooperation/affinity correlated with a signature | Untested; a separate hypothesis, not a claim about a model's feelings. |

Two **synthetic pipeline checks** appear in LEM I:

| Example | Observation | Boundary |
|---|---|---|
| Toy V1: 500 randomly separated synthetic user vectors in 512 dimensions | Nearest-neighbor accuracy 1.000 across ten seeds at σ = 0.15; corrected mean distance to the prescribed fixed point 0.7597. | The user signals were built into the simulator; no LLM users or identity effects are demonstrated. Accuracy at σ = 0.30 was 0.2300, at σ = 0.50 it was 0.0200 versus random 0.0020. |
| Toy V2: pre-specified multi-seed check with matched controls; Amendment 1 | At σ = 0.05 with common projection and evaluation seeds 100–199: against GAUSS, AUC(H₁) = 0.9942, AUC(G) = 0.8276, AUC(G+H₁) = 0.9933; paired ΔAUC = 0.1657 [0.1087, 0.2347]. Amended overall category: **incremental value** (GAUSS: incremental value; UNIFORM: clear advantage). | Only these synthetic generators and fixed predictors. Amendment 1 followed the already computed original analysis (R2: partial), whose outputs remain unchanged. LINE is a plausibility probe; shuffled CYCLE has identical H₁ diagrams. Point-cloud H₁ measures loop geometry, not temporal return, LLM behavior or user identity. |

The later [LEM-II-Light research note](research/LEM_II_LIGHT_RESEARCH_NOTE.md)
documents a limited study with **108 synthetic dialogues and Qwen2.5-3B-Instruct
activations**. At the prespecified confirmation turn, the four classifiers had
41.7%, 47.2%, 47.2% and 52.8% balanced accuracy; no nested increment had an
adjusted interval strictly above zero. This tested **rule-defined regime
classification**, not user identity or attractors. All classifier arms included
text, the same 18 profiles appeared in all phases, and nearly every answer hit a
128-token cap. The available public aggregates do not enable a complete independent
reconstruction of the dialogues or activation arrays. The protocol and aggregate
evidence remain in [Draft PR #2](https://github.com/LAKITALKS/LEM/pull/2).

The later character studies used Ministral-3-14B and characters played by another
language model. Their methods, results and limits are summarized in the
[report](research/LEM_EXPERIMENTAL_RESEARCH_REPORT_2026.md). Conversations and raw
data are not public.

## Files and reproduction

- [Corrected manuscript and archive](paper/) · [erratum](paper/ARCHIVE_ERRATUM.md)
  · [V1 numerical correction and provenance](paper/CORRECTION_NOTE.md).
- [Toy simulation code and instructions](experiments/README.md) ·
  [checked V1 result package](experiments/results/fixed_point_correction/).
- [Historical v1 topological framework](LEM_v1.0_Topological_Framework.md),
  with editorial corrections; the conceptual drawings in [assets/](assets/) are
  illustrations, not evidence.
- [LEM-II-Light research note](research/LEM_II_LIGHT_RESEARCH_NOTE.md) and the
  linked public evidence in Draft PR #2.
- [Experimental Research Report 2026](research/LEM_EXPERIMENTAL_RESEARCH_REPORT_2026.md)
  and [Evidence Matrix 2026](research/LEM_EVIDENCE_MATRIX_2026.md), including
  checksums of frozen private study files.

From the repository root, with the documented Python environment:

```bash
python3 -m venv .venv-correction
.venv-correction/bin/python -m pip install -r experiments/requirements-v1-correction.lock
.venv-correction/bin/python experiments/reproduce_fixed_point_correction.py --output-dir /tmp/lem-v1-comparison
.venv-correction/bin/python experiments/verify_fixed_point_regression.py --output-dir /tmp/lem-v1-regression
```

The [experiment instructions](experiments/README.md) explain the reproduction
scope and PDF build. The corrected tables and V1 figures derive from the
checked-in numerical result package. The archived Toy V2 figure is an
illustration of its original single-pair result. The separate
[Toy V2 protocol and Amendment 1](experiments/toy_v2_robustness/PROTOCOL.md),
[original outputs](experiments/results/toy_v2_robustness/) and
[amended main tables](experiments/results/toy_v2_robustness/amendment_1/main_tables.md)
document the new multi-seed check.

The [v2.3.0 working draft](paper/lem_paper_correction_draft.pdf) is **not yet
published**. It reports the amended main analysis and the original committed
analysis separately; the current published version remains v2.2.0.

## Publication, credit, and reuse

The corrected paper is published as [v2.2.0](https://doi.org/10.5281/zenodo.22973258)
with version DOI **10.5281/zenodo.22973258**. The prior DOI
[10.5281/zenodo.21268033](https://doi.org/10.5281/zenodo.21268033) still identifies
the historical **v2.1.0** edition. The [Concept DOI](https://doi.org/10.5281/zenodo.16541978)
represents the version family; cite the version DOI for the exact corrected paper.
Neither DOI identifies LEM-II-Light. No historical PDF was replaced.

The publication PDF is `LEM-I-v2.2.0-corrected.pdf`, SHA-256
`65f6334315784570d76f6c6c2ee5068ba6a6067b11a4f789d2a0a992de0d7c61`.
The GitHub working-draft PDF remains a provenance artifact; the Zenodo PDF
updates its publication notices and title metadata only. The deposited
[correction note](https://zenodo.org/records/22973258/files/LEM-I-v2.2.0-CORRECTION-NOTE.txt?download=1)
includes the exact source-status diff and build instructions. That published correction added no new experiment
or confirmation result. No GitHub release was created; automatic
GitHub–Zenodo synchronization remains disabled.

Code: MIT (see LICENSE). Texts, figures and the paper: CC BY 4.0.

## Feedback and review

Constructive criticism is welcome: errors, counterexamples, missing literature or a
better way to test one of the open claims. Please use
[GitHub Issues](https://github.com/LAKITALKS/LEM/issues). Answers may take a while
during the pause.

The review in December 2027 asks whether something has changed that would alter an
entry in the [evidence matrix](research/LEM_EVIDENCE_MATRIX_2026.md). It is not an
automatic restart. The conditions for new experiments are listed in
[section 15 of the report](research/LEM_EXPERIMENTAL_RESEARCH_REPORT_2026.md#15-conditions-for-resuming).
