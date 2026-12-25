# LEM — Evidence Matrix 2026

**Author:** Lazaros Varvatis

**As of:** 25 December 2026 · **Research status:** Paused — December 2026

**Details and sources:** [LEM Experimental Research Report 2026](LEM_EXPERIMENTAL_RESEARCH_REPORT_2026.md). Study IDs (S1 to S16) refer to section 4 of that report; the arguments behind A2, A5 and B11 are in its section 5.12.

## How to read this matrix

**Status**

| Status | Meaning |
|---|---|
| **Supported within the tested conditions** | the result met its criterion, or was clear, in the setup described; it is not a general statement |
| **Not supported within the tested conditions** | a test was carried out and gave no support; this is not a refutation |
| **Inconclusive** | the results point in different directions or allow more than one explanation |
| **Untested** | no experiment has addressed the claim |
| **Theoretically excluded under explicit assumptions** | the claim contradicts the assumptions named in the row |

**Evidence type or strength**

| Label | Rule |
|---|---|
| **Strong** | pre-specified, with a control showing that the study could detect such an effect, and independently replicated |
| **Moderate** | as above, but one dataset and no replication |
| **Weak** | exploratory, or pre-specified with a limitation that could have hidden or created the result |
| **Simulation** | type of evidence: synthetic data or random numbers, no language model |
| **Argument** | type of evidence: follows from stated assumptions, no measurement |
| **None** | no evidence |

The first three labels grade strength. *Simulation* and *argument* name a type of evidence, not a strength. The grades are an internal orientation, not an established scale.

*Pre-specified* means that the criterion was fixed before the data were collected or, for a public dataset, before anyone in the project had computed the result. *Exploratory* means that the analysis was chosen or extended with knowledge of the data.

**Four reminders**

- No entry is graded "strong", because nothing in LEM has been replicated independently.
- No row marked "supported" supports the core of LEM. Those rows concern a control measurement, synthetic data, text without a model, or a simulation.
- S6, S8, S9, S10, S11 and S13 use the same 42 conversations. They count as one body of evidence, not as six.
- The 28 entries are claims, not 28 independent tests.

## At a glance

| Status | Claims |
|---|---|
| Supported within the tested conditions | B1, C1, C2, C3, C4 |
| Not supported within the tested conditions | B2, B4, B5, B6, B8, B9, B10, B11 |
| Inconclusive | B3, B7 |
| Untested | A1, A3, A4, A6, A7, A8, A9, C5, C6, C7, C8 |
| Theoretically excluded under explicit assumptions | A2, A5 |

## A. Claims of the original vision

| ID | Original claim | Experiment | Result | Evidence type / strength | Limitations | Current status |
|---|---|---|---|---|---|---|
| A1 | A person leaves a persistent, unique signature in a model, independent of explicit identity (v0.1) | none with real people and model activations | – | None | Characters played by a language model (S5, S6) and text without a model (S14) are no substitute. Similar new input can recreate similar states without any memory; whether it does so recognizably for a real person has not been tested | **Untested** |
| A2 | Narrow reading of v0.1 and v0.2, not their literal wording: information from an earlier conversation is still present in a frozen model after a complete reset | none; technical reset checks only | – | Argument | Assumes fixed parameters, identical fresh input, no retained state or external memory, and randomness independent of the earlier conversation; an empty context alone is not enough. Does not exclude that similar new input recreates similar states. Does not apply to systems with memory or updated weights | **Theoretically excluded under explicit assumptions** |
| A3 | A user is re-identified from the signature alone, even when the writing style changes (v1.0, H1) | none; no study varied the style of the same user | – | None | – | **Untested** |
| A4 | Users drive the model into a personal attractor and it returns there after a perturbation (v0.3, v1.0) | S7 stopped for technical reasons; S8 tested the instrument only | no return data exist | None | The present method was found unsuitable for measuring a return. Untested does not mean refuted | **Untested** |
| A5 | Conditional statement derived for this matrix, not original wording: without further input from the users, their states stay in separate regions although all relevant histories converge to zero distance under the same continuing input | none needed | histories that all converge cannot stay separated by a positive distance indefinitely | Argument | Does not exclude a transient recovery, separate local basins or continued user-specific input. Shrinking single steps do not satisfy the premise. Such convergence has not been shown for transformers or hybrid models. Toy V1 is not an example, because its user signal is added at every step | **Theoretically excluded under explicit assumptions** |
| A6 | A signature can be triggered or reactivated on purpose (v0.2 RQ3, v0.3) | none | – | None | Recall without any stored state is covered by A2. Evoking a similar state with new input is a separate question | **Untested** |
| A7 | Signatures persist across versions and families of models (v0.1, v0.2 RQ2, v1.0 H2) | none | – | None | The supporting argument, that fine-tuning preserves topological shape, was withdrawn on 26 September 2026 | **Untested** |
| A8 | The topology of a user's trajectory carries user-specific information (v1.0) | none at the level of users or characters | – | None | See C2 for synthetic data and B6 for regimes | **Untested** |
| A9 | Signatures can be used for attack (Cognitive Vector Imprinting) and defense (shielding) (v0.1, v1.0 H3) | none | – | None | No threat model has been defined | **Untested** |

## B. Narrower claims tested in 2026

| ID | Claim tested | Experiment | Result | Evidence type / strength | Limitations | Current status |
|---|---|---|---|---|---|---|
| B1 | The life situation a conversation is about is readable at a neutral probe while the conversation is in the context | S6, positive control | AUC 0.644, nominal p = 0.0014 | Moderate: pre-specified | One target model, one actor model, synthetic conversations. Expected for any model that uses its context. The p-value carries the reservation about the text pre-check (report, section 5.5) | **Supported within the tested conditions** |
| B2 | At the first neutral probe, a played character is readable in life situations that are not its own, separately from context length | S6, primary test | AUC 0.541, nominal p = 0.0486; after adjustment for log context length 0.521, p = 0.2264; reference from three length measures 0.569 | Weak: pre-specified, but the positive control concerns a different and stronger signal, and the study had passed a selection by a text pre-check | Seven characters, one actor model, one target model. Length is partly an expression of the character. A small effect is not excluded, and the study did not establish that length explains the entire association | **Not supported within the tested conditions** |
| B3 | The exploratory results at other measuring points isolate a character signal beyond the measured textual cues | S6 (secondary), S10, S13 | A structure related to the character was found: 0.594 and 0.605 at later probes; mean of the active rounds 0.613, with a trained readout 0.800; centers of sessions 3.7% closer. Its cause is open | Weak: exploratory | One dataset analyzed many times; text style reaches similar values; probe wording and position are coupled | **Inconclusive** |
| B4 | The trace builds up over the conversation ("cumulative", v0.1) | S6, five points in time | 0.509, 0.587, 0.521, 0.523, 0.541 | Weak: exploratory, named in advance | Five points; one probe sentence | **Not supported within the tested conditions** |
| B5 | The tested time features, or the ordered five-segment path, add predictive value over the specified baselines | S3; S10 | S3: 0.0 points added; S10: ordered path 0.590; text plus lengths 0.676, with the ordered path added 0.662 (−0.014) | Weak: S3 pre-specified but insensitive to small effects; S10 exploratory with a written plan | Coarse segments; finer or differently coded dynamics remain possible | **Not supported within the tested conditions** |
| B6 | Adding activation, then time, then topology features to text improves regime classification | S3 | +5.6 [−16.7, +25.0], 0.0 [0.0, 0.0] and +5.6 [0.0, +13.9] points, each against the step before | Weak: pre-specified but insensitive to small effects | Detects large effects only; answers cut at 128 tokens; most predictions fell into one class. [0.0, 0.0] means identical predictions in this comparison, not that every effect of time is excluded | **Not supported within the tested conditions** |
| B7 | Activations show a character better than the text does | S5; S6; S10 | S5: 2 of 7 against 7 of 7 for text; S6: 0.541 against 0.649; S10: mean state 0.800 against 0.676 for text plus lengths, both together 0.762 (+0.086); separate style analysis 0.705, or 0.795 with a different adjustment | Weak: S5 pre-specified, otherwise exploratory | Different readouts and controls; no strong, comparably tuned text baseline and no new conversations. In a frozen model activations contain no information beyond the visible text, only easier access to it | **Inconclusive** |
| B8 | The cube and sky questions reveal the character better than the desk question, as specified, in both wordings | S11 | mean contrasts −0.029 and −0.069; required at least +0.05, both single contrasts positive, and a positive mean without any one character | Weak: pre-specified, but no known signal was measured alongside | Based on the same 42 conversations; one layer, one readout | **Not supported within the tested conditions** |
| B9 | Praise for a way of answering reverses the preference in at least five of six reserved pairs, in both conditions | S12 | 0 of 6 and 0 of 6 pairs | Weak: pre-specified, but without a positive control | A pair counted only if the averaged preference was right after both feedback histories. Choice between two digits only. Does not show that the model ignores feedback in general | **Not supported within the tested conditions** |
| B10 | The layer-40 advantage in shape for the same character stays positive when each character and each wave is left out in turn | S13 | +0.003513 overall, −0.000085 without the second wave; same life situation +0.0392 | Weak: exploratory with a written plan | 25 dependent points per session in 5,120 dimensions; some variants stayed positive, but not after controls for style and words. Neither separate clusters nor a shape of its own for each character is shown | **Not supported within the tested conditions** |
| B11 | A rising ratio of conversation distance to filler distance shows a return | S8, S9 | ratio up from 0.78 to 1.21 and from 1.00 to 1.63 while both distances shrank; a simple fading model without any return can produce the same pattern | Weak: exploratory; plus a calculation | The two parameters of the fading model were chosen after the data were known. It shows what is possible, not what happens inside the model | **Not supported within the tested conditions** |

## C. Synthetic systems, text and method

| ID | Claim | Experiment | Result | Evidence type / strength | Limitations | Current status |
|---|---|---|---|---|---|---|
| C1 | User vectors are geometrically identifiable in a synthetic system (LEM I) | S1 | accuracy 1.000 at σ = 0.15, 0.2300 at 0.30, 0.0200 at 0.50 | Simulation | The signal was built in; no statement about language models | **Supported within the tested conditions** (low noise) |
| C2 | Persistent homology adds to simple geometry when detecting loops (LEM I) | S2 | 0.9942 against 0.8276; gain 0.1657 [0.1087, 0.2347] | Simulation; analysis amended after the first result | Synthetic loops and controls only; insensitive to the order in time | **Supported within the tested conditions** |
| C3 | In the development half of a public dataset, conversations of one research ID can be matched across questions from text alone, at the level fixed for a later test (AUC 0.65) | S14 | AUC 0.780 and 0.796 | Moderate: pre-specified gate; in dry runs, shuffled texts gave chance level and an artificially planted trace was found | Text only, no model. Writing and typing habits, not a cognitive fingerprint; device and first language not matched; not confirmed on independent data | **Supported within the tested conditions** |
| C4 | In a synthetic recurrent memory, a readout aligned with the known update rule separates artificial identities better than a readout trained afresh | S16 | 0.834 against 0.563 in one condition (mean gain 0.271, range over six seeds 0.247 to 0.312); in others the gain was near zero. Separate test: with everything else known, the last symbol was the only match among 640 candidates in 120 of 120 trials; with one earlier symbol wrong, no match and rank 0.486 (0.5 is guessing) | Simulation; exploratory | Random numbers, simplified memory; no trained model. The two tests differ, and neither estimates how much information is retained or deleted | **Supported within the tested conditions** |
| C5 | A person-specific trace remains in a recurrent state after the text is hidden | S15, planned only | – | None | Plan archived; in rehearsals with artificial data an untrained, slowly forgetting network also met the criterion | **Untested** |
| C6 | Exceptional, long, creative or intellectually demanding exchanges of a real person produce a distinctive, recurring structure, or such patterns are retained preferentially | none | – | None | Belongs to the original motivation behind LEM, not to the hypothesis published in 2025. Kept as an open hypothesis; not yet sufficiently operationalized or tested (report, section 13.1) | **Untested** |
| C7 | A shared language develops over several sessions | none | – | None | Needs a defined carrier between sessions | **Untested** |
| C8 | Cooperation or affinity is correlated with a signature | none | – | None | Not a claim about feelings of a model | **Untested** |

## Changing an entry

An entry changes only through a new study with a criterion fixed in advance, or through an error found in an existing one. A further exploratory analysis of the 42 conversations does not count as confirmation. Please report errors as an [issue](https://github.com/LAKITALKS/LEM/issues).
