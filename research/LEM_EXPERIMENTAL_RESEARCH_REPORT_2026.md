# LEM — Experimental Research Report 2026

## From User-Specific Signatures to the Limits of Measurable Memory

**Author:** Lazaros Varvatis

**Report date:** 25 December 2026

**Research status:** Paused — December 2026. December 2027 is a date for a review, not an automatic restart.

**Document type:** research note. It has not been peer reviewed, it has no DOI, and it does not replace the published paper [LEM I v2.2.0](https://doi.org/10.5281/zenodo.22973258).

**Companion document:** [LEM evidence matrix 2026](LEM_EVIDENCE_MATRIX_2026.md)

## Abstract

The Lazaros–Eudora Method (LEM) started in July 2025 with the hypothesis that repeated interaction with a person leaves a persistent, recognizable signature in the internal representations of a large language model, possibly an attractor to which the dialogue returns. This report documents the experiments, calibrations, re-analyses and simulations carried out for LEM up to December 2026, including failed runs and withdrawn statements.

In a study with 42 synthetic conversations, the life situation a conversation was about could be read from the model's activations at a neutral, identical probe sentence while the conversation was still in the context (AUC 0.644, nominal p = 0.0014). The pre-specified test for a played character without its life story gave AUC 0.541 (nominal p = 0.0486) and, after the planned adjustment for log context length, 0.521 (p = 0.2264). It did not establish a character signal separable from context length. These p-values carry a reservation, because a text pre-check had used the same assignment. Exploratory analyses of the same conversations found character-related structure at other measuring points. Averaged over the active rounds, activations improved on that analysis's own text-and-length baseline (AUC 0.762 against 0.676), while the ordered path did not (0.662). Writing style may explain this, and no independent data confirm it. In an earlier study, activation, time and topology features did not demonstrably improve a text classifier. Two later tests missed the criteria that had been fixed for them in advance. Return after a perturbation, the core of the attractor hypothesis, was never measured, and no experiment recorded model activations for real people. Information from an earlier conversation cannot survive a complete reset of a frozen model. Similar new input may still recreate similar states.

The main yield is methodological: eleven measurement and interpretation pitfalls illustrated by the project. A question from the project's original motivation, whether exceptional, long, creative and intellectually demanding exchanges between a real person and a model produce a distinctive, recurring structure, remains open. The program is paused because the remaining questions need real participants, an instrument that has passed a positive control, and a prediction for which both outcomes would be informative.

## 1. Summary in plain language

**The question.** When the same person talks to a language model again and again, does something characteristic of that person form inside the model? And does the model find its way back to it after a disturbance, like a marble rolling back into its hollow?

**The picture.** A mirror fits what has been measured so far. A mirror shows whatever stands in front of it: the topic, the length of the conversation, the way someone writes. A lasting imprint would be a dent in the glass that stays when the person walks away. The models used here could not hold one: they are frozen and begin every conversation empty. A mirror can still show a similar picture when the same person steps in front of it again. A fresh session can reproduce a pattern from a new message without remembering the earlier session.

**What was found**

- The subject of a conversation is clearly visible inside the model while the conversation is still in its context.
- At the measuring point chosen in advance, a played character without its life story left a weak trace at best. After the planned adjustment for context length, no separate character signal was established. This does not show that length explains the whole trace.
- Averaged over many active rounds, the characters were easier to tell apart. Adding these averages to a comparison of the texts improved it. This is a positive observation from data that were already known. Ordinary writing habits may explain it, and it has not been tested with new conversations.
- People can often be told apart by the way they write, even in a few sentences. The project's own check with a public dataset agrees with established text research. No language model was involved, and it is not evidence for LEM.

**What was not found**

- an individual cognitive fingerprint that can be separated reliably from writing style, content, biography and length.

**What was not tested**

- whether a conversation returns to a personal state after a disturbance;
- whether a real person leaves a recognizable trace in a model's activations across separate conversations;
- whether the idea holds in models with lasting memory;
- whether exceptional, long, creative and intellectually demanding exchanges between a real person and a model produce a distinctive, recurring structure. This question belongs to the original motivation behind LEM. It is kept open in [section 13](#131-the-question-that-motivated-lem).

**What this means.** The original idea as a whole is neither confirmed nor refuted. One narrow reading is ruled out: information from an earlier conversation cannot survive a complete reset of a frozen model. This does not rule out that similar new messages create similar patterns again. Several narrow predictions found no support in the tested setups. The central one, a personal attractor to which the dialogue returns, is untested and therefore not refuted.

## 2. The original vision and how it changed

Version 0.1 (28 July 2025) stated that interactions create "dynamic, cumulative trajectories" in embedding space which form a "persistent, unique cognitive signature". The signature was meant to exist independently of explicit identity and to be recognizable, and triggerable, in future models. It was meant to capture "thinking patterns, not just content". The name for its use in attack and defense was Cognitive Vector Imprinting (CVI). The author's original personal motivation also included exceptional, long, creative and intellectually demanding exchanges with a model. He states this in retrospect, in December 2026. It was not part of the hypothesis published at the time: the public versions of 2025 speak only in general terms of a "unique" signature, "thinking patterns" and "extended interactions".

These statements are part of the project's history. Versions 0.1 to 0.3 were earlier states of the README and are preserved at fixed commits: [v0.1](https://github.com/LAKITALKS/LEM/blob/feec16aebfeaadcd9eb05fc75fec39c9d71b7807/README.md), [v0.2](https://github.com/LAKITALKS/LEM/blob/cf68cf9355dd89f67fca4fdec163ac82f058655d/README.md) and [v0.3](https://github.com/LAKITALKS/LEM/blob/fb76018af742e20123aa406e7abf8ea872489927/README.md). The v1.0 framework exists in its [original wording](https://github.com/LAKITALKS/LEM/blob/b104fbd60e86d402d2ae1d63967c70e39a897f1e/LEM_v1.0_Topological_Framework.md) and as a [current file](../LEM_v1.0_Topological_Framework.md) with clarifications added in September 2026. The table shows what became of the claims.

| Date | Version or event | Claim at that point | What changed, and why |
|---|---|---|---|
| 28 Jul 2025 | v0.1 | persistent, unique signature, recognizable and triggerable in future models | starting point, published as a priority timestamp |
| Aug 2025 | v0.2, v0.3 | four research questions (existence, persistence across versions, triggerability without prior context, security); four pillars including user-specific attractors | first formal framework; geometry and a spin-glass analogy |
| 24 Nov 2025 | v1.0 | the signature alone re-identifies a user "with high accuracy", even when the writing style changes; it survives fine-tuning as a topological shape | topology replaces smooth geometry |
| 27 Mar – 8 Jul 2026 | LEM I, v2.0.0 and v2.1.0 | identifiability and topological separation in synthetic toy systems | first computations; user signals were built into the simulator |
| 8 Sep 2026 | LEM-II-Light | activation, time and topology features improve regime classification over text | first study with a real language model; no improvement over text established |
| 26 Sep 2026 | v2.2.0 and corrected framework | hidden states are functions of the supplied input; recognition, cluster, trajectory and attractor are different claims | memory after a reset is no longer part of the hypothesis for frozen models |
| Oct – Dec 2026 | character studies | a played character is recognizable without its biography while the conversation is visible | the wording narrows with every confound that was found |
| 22 Dec 2026 | recurrent models | hybrid models have a fixed-size state that can persist after the text is hidden, as long as the state itself is carried on | an earlier internal statement, "only three possible carriers", was incomplete |

**A pattern worth naming.** After each negative result the measurement was questioned and the question became narrower: from a lasting imprint, to a return, to a character trace, to readability while the text is being read. Every single step was defensible. Taken together they form a path on which a favorable number will eventually turn up. This is why the exploratory positive results in this report are not counted as confirmation.

## 3. What was measured

### 3.1 Terms

- **Activation or state:** the numbers inside the model while it processes a given text.
- **Probe:** a neutral sentence, identical in all sessions, at which activations are read.
- **Character (role):** a short card describing conversational habits, played by another language model. It is an instruction, not a personality.
- **Life situation:** the circumstances and topics the character talks about.
- **AUC:** the probability that a matching case scores higher than a non-matching one, for example that two sessions with the same character are more similar than two sessions with different ones. 1.0 is perfect and 0.5 is normally chance; section 5.7 describes an exception. An AUC is not a recognition rate.
- **Enumeration p:** the share of all admissible label assignments that score at least as high as the observed one (one-sided). It is nominal, that is, not corrected for other tests or for a selection made before the test.
- **Pre-specified:** the rule was written down and frozen with checksums before the data were collected or, where stated, before the analysis was computed. No LEM study was publicly preregistered.
- **Exploratory:** the analysis was chosen or extended with knowledge of the data. Its p-values are uncorrected unless stated otherwise.

### 3.2 What a result does and does not show

| Observation | It must not be read as | Reason |
|---|---|---|
| Software recognizes who wrote a text | a cognitive fingerprint | punctuation, spelling and word habits are enough |
| A played character is recognized | human identity | the character is an instruction carried out by a language model |
| Activations depend on the conversation so far | lasting memory | the conversation is still part of the input |
| A new session shows a similar pattern | memory of the earlier session | similar new input can recreate a similar state |
| Sessions form a cluster | an attractor | an attractor requires independent starts, a perturbation and a return |
| Mean activations over many rounds separate characters | evidence for trajectories | the mean discards the order of the rounds |
| A readout finds something, or nothing | the total information present | another readout may find more |
| A reconstruction fails | information has been deleted | the reader may simply lack knowledge of how the memory works |
| A simulation shows an effect | a finding about trained models | the simulations here used random numbers |
| Several analyses of the same 42 sessions agree | independent replications | same conversations, same characters, same two models |

### 3.3 Models

| Study | Model whose activations were read | Who produced the user turns |
|---|---|---|
| LEM-II-Light | Qwen2.5-3B-Instruct (revision `aa8e7253`) | rule-based program |
| Four-style and seven-person pilots | Ministral-3-14B-Instruct-2512-BF16 (revision `3cea74c1`) | GPT-6 Luna, playing character cards |
| Role swap and all studies based on it | the same Ministral model | GPT-6.1 Sol, playing character cards |
| Convention calibration | the same Ministral model | written scenarios |
| Calibrations in September | Qwen2.5-3B, Qwen3-8B, Ministral-3-14B | Qwen2.5-7B, Claude Haiku 4.5, GPT-6 Luna |

All weights were frozen, and no model had external memory. LEM-II-Light was conducted in English; the Ministral studies were conducted in German.

### 3.4 Where activations were read

In LEM-II-Light: at the last token before each answer, in layers 0, 18 and 36, with layer 36 as the primary layer. In the Ministral studies: the mean over the tokens of the current user message, in layer 20 (output of the twentieth block) and layer 40 (after the final normalization), with 5,120 numbers each, taken while the prompt was being read and before the answer was generated. There were two exceptions. The query test (S11) recorded layer 40 only. The convention calibration (S12) also recorded the last token of the prompt, and its decision rested on the difference between two output scores (logits), not on activations. At a probe, the current user message was a neutral sentence such as "Name an ordinary object on a desk", and the entire previous conversation was still visible to the model.

### 3.5 Controls

| Control | What it guards against | Used in |
|---|---|---|
| Classifier that sees only the text | crediting activations with what is plainly written | S3 to S6, S10 |
| Length alone (messages, context or both, as defined in each study), and results adjusted for length | mistaking long conversations for a person | S4 to S6, S9 to S11, S13 |
| Life situation as a known signal | trusting an instrument that sees nothing at all | S6, S9, S13 |
| Every character in life situations that are not its own | mistaking biography for identity | S6 and everything built on it |
| All admissible reassignments of the character labels | a wrong chance level, dependent pairs | S6, S10, S11 |
| Shuffled order of rounds | seeing a path where only an average matters | S3, S10 |
| Parallel branches with neutral filler or a block from the same character | calling any continuation a perturbation | S8 |
| Leaving out one character or one wave at a time | a result carried by a single case | S9 to S11, S13 |
| Repeated measurement of the same input | measurement noise | S6, S11; incomplete in S8 |
| Comparison people of the same country, age band and gender | mistaking a group for a person | S14 |

## 4. The studies at a glance

"Fixed in advance" refers to the primary criterion.

| ID | Date (2026) | Study | Material | Fixed in advance? | Outcome |
|---|---|---|---|---|---|
| S1 | Mar, corrected Sep | Toy V1 | 500 synthetic vectors, 10 seeds | no | separation as built into the simulator; it breaks down with noise |
| S2 | Mar; check in Nov | Toy V2 and robustness check | synthetic loops and controls | check: yes; Amendment 1: after first results | topology adds value for these generators |
| S3 | 7–8 Sep | LEM-II-Light | 108 dialogues, 18 profiles | yes | no improvement over text established |
| C | 8–30 Sep | ten calibration steps | technical runs | quality limits only | instrument development; no hypothesis tested |
| S4 | 30 Sep – 1 Oct | Four-style pilot | 8 sessions | yes | 3 of 8; the text controls did not establish style recognition either |
| S5 | 1–2 Oct | Seven-person pilot | 21 sessions | yes | 2 of 7 from activations, 7 of 7 from text |
| S6 | 1 Nov | Role swap | 42 sessions | yes | "not separable from length" |
| S7 | 2 Nov | Return experiment | none | – | technical failure before the first usable answer |
| S8 | 8 Nov | Basin probe (instrument test) | the 42 sessions of S6, new measurements | yes | "rebuild"; not suitable for measuring a return |
| S9 | 1, 2 and 4 Dec | Three re-analyses of S8 | same data | first two: plans written before computing, data known | no stable character advantage; length and context size matter |
| S10 | 12 Dec | Trajectory audit | the 42 sessions of S6 | plan written before computing, data known | mean state 0.800, ordered path 0.590; added to text and lengths (0.676): 0.762 and 0.662 |
| S11 | 12–13 Dec | Query test | the 42 sessions of S6, new measurements | yes | criterion missed in both wordings |
| S12 | 13 Dec | Convention calibration | 12 new scenario pairs | yes | 0 of 6 and 0 of 6; not passed |
| S13 | 17 Dec | Geometry audit | the 42 sessions of S6 | plan written before computing, data known | no stable character-specific shape |
| S14 | 13–22 Dec | Human text data | 996 selected research IDs, half of them analyzed; text only | yes | gate passed on the development half (0.780 and 0.796); no model involved |
| S15 | 22–23 Dec | Test on a recurrent model | plan and code only | plan complete | planned test not run; no recognition score computed on the reserve IDs |
| S16 | 23 Dec | Loss or transformation | random numbers | no | measured forgetting depends on what the reader knows |

### Planned but not carried out

| Plan | Intended question | What exists |
|---|---|---|
| Full study LEM II and corpus study LEM III (Apr–Jul) | do styles and interaction regimes separate in more than one real model; does this hold in public dialogue corpora? | designs only; LEM-II-Light was a reduced first step |
| Character study in three phases (Sep) | recognition, persistence under shared neutral input, response to a perturbation | calibrations and software tests with artificial data |
| Study over several sessions (Oct) | does a shared language develop over time? | idea only |
| "Person path and return" (2 Nov) | do eight fictional people leave a typical path across eight topics, and does it return after a perturbation? | design with an internal review |
| Exchange of evidence between real people (14 Dec) | do a person's own earlier choices predict new ones better than those of a matched stranger? | feasibility count |
| Second version of the convention test (17 Dec) | as S12, with new material | material and control runs without a model |
| Recurrent-state test S15 (22–23 Dec) | does a person's trace remain after the text is hidden? | plan, code, statistics |
| Unusual and recurring communication patterns (22 Dec) | are they retained preferentially? | literature search and an outline of a test |

## 5. Results

### 5.1 Synthetic toy systems (S1, S2)

**S1.** In 512 dimensions, 500 synthetic user vectors were recovered with nearest-neighbor accuracy 1.000 at noise σ = 0.15, 0.2300 at σ = 0.30 and 0.0200 at σ = 0.50 (chance 0.0020). The signals had been placed in the simulator, so this checks a pipeline and says nothing about people or language models. The two simulated domains are nearly orthogonal (expected cosine about 0.11), so the cross-domain values do not test transfer between similar domains. Details: [correction note](../paper/CORRECTION_NOTE.md).

**S2.** The original example compared one loop with one sink. In a later multi-seed check, simple geometry separated these two just as well as topology. The informative comparison uses control clouds with the same mean and covariance as the loop. Against Gaussian control clouds, persistent homology reached AUC 0.9942, three simple geometric measures together 0.8276, and both combined 0.9933 (gain over geometry 0.1657, 95% interval 0.1087 to 0.2347). The first analysis ended with the category "partial". Amendment 1 added the joint geometric comparison and a second control after that result had been computed; both versions are published. Shuffling the time order leaves the topological measure unchanged: it describes the shape of a point cloud, not a return in time. Details: [protocol](../experiments/toy_v2_robustness/PROTOCOL.md).

### 5.2 LEM-II-Light (S3)

**Question.** Do activation, time and topology features improve the classification of three rule-defined interaction regimes over text?

**Result.** On 36 confirmation dialogues, balanced accuracy was 41.7% for text, 47.2% with activations, 47.2% with time features and 52.8% with topology. The three planned comparisons were successive extensions, each measured against the step before: activations added to text gave +5.6 points (98.33% interval −16.7 to +25.0), time features added to that 0.0 (0.0 to 0.0), and topology added to that +5.6 (0.0 to +13.9). None established an improvement. The interval from 0.0 to 0.0 means that the two classifiers gave the same label to all 36 dialogues. It does not exclude every effect of time features.

**Limits.** 2,591 of 2,592 answers hit the 128-token cap. A review by Claude on the same day, not planned in advance, found that 72% of the answers stopped in mid-sentence, that the activation-based classifiers assigned 26 to 28 of the 36 dialogues to a single class, and that only effects of roughly 17 to 30 points would have been detected reliably. It also found that the activation-based arms were nominally above chance at round 24 (permutation p between 0.004 and 0.02). That compares them with chance and is not a test of added value. Eight simple features read turn by turn from the visible text reached 86%; they were written afterwards and tailored to the rules of the simulator. The study therefore says little about the broader hypothesis in either direction. Details: [research note](LEM_II_LIGHT_RESEARCH_NOTE.md).

### 5.3 Calibrations (C)

Ten technical steps between 8 and 30 September prepared and tested pairs of models as "user" and "assistant". The first stopped before any model was called. None was designed to test a hypothesis. Runs were stopped because the simulated user slipped into the role of the assistant, because conversations fell into loops of repeated confirmation or farewell, or because a quality or budget limit was reached. The result was a working setup (GPT-6 Luna, later GPT-6.1 Sol, talking to Ministral-3-14B). For one run, a comparison of two system prompts on 30 September, the raw output is complete but no evaluation report was found in the archive.

### 5.4 Two pilots (S4, S5)

**S4.** Four conversational styles, each with two biographies, gave eight sessions. Activations assigned 3 of 8 correctly, text 1 of 8, length 0 of 8, with 2 of 8 expected by chance. Four AI systems then tried to assign the styles from the user turns alone: Grok, Gemini and two GPT models reached 2, 2, 2 and 3 of 8. Only Grok's rating was collected in a documented blind procedure. The other three were passed on by hand, and their conditions were not verified. The text controls did not establish reliable style recognition in these eight sessions, so the activation result cannot be read as recognition of a style.

**S5.** Seven fictional people, three sessions each. Under the rule fixed in advance, activations identified 2 of 7, text 7 of 7 and length 0 of 7. An exploratory re-analysis by Claude found person structure in the activations (pair AUC 0.59 to 0.75). However, each person had a fixed biography, and the content of the text alone separated the people almost perfectly (0.93). Once content similarity was removed, three of four values fell to about 0.5. Person and biography could not be told apart, which led to the role swap.

### 5.5 Role swap (S6)

**Design.** Seven characters each lived six life situations that were not their own: 42 sessions in six waves of seven, 25 rounds each, followed by three neutral probes. Additional probe measurements after rounds 5, 10, 15, 20 and 25 did not enter the conversation. All 42 sessions were completed, none was excluded, and no wave was cut short. The primary statistic compares sessions at the first probe. In each of layers 20 and 40 the session vectors were centered and compared by cosine similarity, and the two similarity matrices were averaged. The null distribution counts all 5,040 admissible assignments (720 distinct partitions, smallest possible p = 0.0014). An AUC of 0.65 had been set as the threshold for practical relevance.

| Pre-specified check | AUC | enumeration p, one-sided; see reservation |
|---|---:|---:|
| Character in the activations (primary) | 0.541 | 0.0486 |
| the same after adjustment for log context length | 0.521 | 0.2264 |
| Three length measures together (reference): context, user messages, model answers | 0.569 | 0.0042 |
| Life situation in the activations (positive control) | 0.644 | 0.0014 |
| Character in the text, by style | 0.649 | 0.0014 |

**Pre-specified category: "not separable from length".** The study did not establish a character signal separable from context length. It did not establish that length explains the entire association either. The positive control shows that the measurement picks up the life situation, a different and stronger signal. It does not show that a small character effect would have been found. The adjustment has a cost: length is partly an expression of the character, so removing it also removes some of the character.

**Secondary results, named in advance but exploratory.** The character AUC did not build up over time (0.509, 0.587, 0.521, 0.523 and 0.541 after 5, 10, 15, 20 and 25 rounds). At the third probe it was 0.605 (p = 0.0014). For the mean over the characters' own messages it was 0.613, against 0.711 for the life situation. The words of the text also carried information about the character (AUC 0.570, p = 0.0014). The internal review of November (section 6.2) found that three of the activation values stayed above chance after the length adjustment: 0.586 at the second probe, 0.582 at the third and 0.571 after round 10. The unadjusted values at the third probe and after round 10 also survive a correction for the eleven secondary character tests. All of them remain below 0.65. Wording, position and preceding answers differ between the probes, so the cause cannot be isolated.

**Reservation.** A text pre-check on a smaller set failed at first (style AUC 0.537, required 0.70). The plan allowed one sharpening of the character cards, after which the check passed narrowly (0.728). Pre-check and main run used the same assignment of characters to situations. A counterexample by Eudora, recomputed by Claude, showed that counting all assignments does not guarantee the error rate among studies that have passed such a check. It does not show that a distortion occurred. An unplanned split in the internal review of November gives a mixed picture. At the first probe the character AUC was 0.647 in the three waves that the pre-check had used and 0.459 in the other three, although the style of the text separated the characters about equally well in both halves (0.633 and 0.653). With 126 pairs in each half the difference can also be chance. At the third probe, after the length adjustment, the halves were similar (0.637 and 0.614). The study is therefore classed as a follow-up pilot, not as a confirmatory test, and its p-values are nominal.

### 5.6 Return and basin (S7, S8, S9)

**S7.** The experiment meant to measure a return after a perturbation stopped with a runtime error at the first answer of the target model. There are no data, and the cause is not known.

**S8.** The basin probe asked whether the measuring method could detect a return at all. Each of the 42 conversations was continued in parallel branches, either with a foreign block or with neutral filler, followed by ten identical scripted rounds. Of 4,598 planned measurements, 4,436 were completed. Outcome by the rule fixed in advance: **rebuild**. Three of the four combinations of probe and layer ended with "abandon", one with "rebuild", none with "go". In 31 sessions the inserted block stayed within the planned length band, and only these counted. The foreign block was visible one round later in all 31. The plan also required that at least four of the ten measurements after the block exceed a fixed noise bound. This held in 11 of the 31 sessions for one combination and in none for the other three. A block from the same character deflected about as much as a foreign one. Three reservations apply: the run ended at its time limit, the repeat measurement planned for the longest context is missing, and 7 of 15 filler answers had been written by hand.

**S9.** Two re-analyses, both in layer 20, found no character advantage that survived leaving out single characters or waves. They started from all 42 sessions, but only 32 had suitable partners for the character comparison and 34 for the life-situation comparison. The known signal, the life situation, did not survive this strict criterion either, so these re-analyses add little. The ratio of the distance between conversations to the distance between filler branches rose from 0.78 to 1.21 for one probe and from 1.00 to 1.63 for the other, although both distances had shrunk. A rising ratio is not evidence of a return.

A third check used no character labels. After ten scripted rounds, 9 of the 42 sessions exceeded 16,384 tokens. This is the original position parameter in the [configuration of the model](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16/blob/3cea74c1ebaf5ce5f5a2553de470e2ceab825142/config.json), not a hard limit; the same file allows 262,144 tokens. In layer 20 and in the first filler branch, context length and an indicator for this threshold together accounted for 44.9% of the differences between sessions for one probe and 36.4% for the other, with 4.9% expected by chance. Only nine sessions were above the threshold, and no mechanism was identified. The role swap itself stayed below the threshold, at no more than 13,459 tokens.

### 5.7 Later analyses of the same 42 conversations (S10, S11, S13)

**S10, probe questions.** Gemini had reported that the character could be read better at some probe questions than at others. An audit by Codex reproduced all eight reported numbers to three decimals. The highest activation value, 0.714 for a readout trained at one question and tested at another, fell to 0.614 when only length information available at the time of measurement was used, and to 0.567 with an additional control for writing style. The original length control had included the length of an answer that did not yet exist at the time of measurement.

**S10, whole conversations.** The same audit applied a trained linear readout to whole conversations, always testing on a life situation it had not seen:

| Readout (activations from layer 40) | AUC | Correct first choices of 42 | Mean AUC over all 720 assignments |
|---|---:|---:|---:|
| Mean of all 25 active rounds | 0.800 | 14 | 0.370 |
| Five segments, rounds shuffled (median of 16) | 0.717 | – | – |
| Last active round alone | 0.667 | 9 | 0.483 |
| Five segments in the correct order | 0.590 | 7 | 0.291 |
| Four directed steps between the segments | 0.367 | 4 | 0.288 |
| Lengths alone | 0.619 | 13 | 0.415 |
| Text of both sides plus lengths | 0.676 | 11 | 0.348 |
| Text plus lengths, with the five ordered segments added | 0.662 | 10 | 0.282 |
| Text plus lengths, with the mean of the active rounds added | 0.762 | 12 | 0.345 |

The AUC counts comparisons within one life situation: 0.800 corresponds to 168 of 210, and these comparisons depend on each other. The chance level of these readouts is not 0.5; the last column shows the mean over all admissible assignments.

**The order of the rounds did not help.** All 16 shuffled versions scored higher than the ordered one. They rearranged vectors that had been measured in their original context; no new conversations were generated. Added to text and lengths, the ordered segments changed the AUC by −0.014.

**Averaging did help in this analysis.** Added to text and lengths, the mean of the active rounds raised the AUC by 0.086, from 0.676 to 0.762. The gain stayed positive when any one character was left out (+0.055 to +0.210). Among the character studies, this comparison comes closest to the question of whether activations add something to text. It is a positive observation that would deserve a test with new conversations. It is not a confirmation:

- The data were already known, many analyses had come before, and the gain of the mean was a descriptive comparison, not the planned main one.
- It was measured while the model was reading the character's own words. The activations are computed from the visible text, so the gain shows easier access for a simple readout, not additional information.
- The text baseline was not a strong, comparably tuned one. A separate style analysis of the text reached 0.705, and 0.795 with a different adjustment for metadata. Neither is a matched comparison with 0.762 or 0.800.
- Counted as first choices the difference is small: 14 of 42 for the mean, 13 of 42 for lengths alone.

The AUC of the mean alone stayed between 0.736 and 0.821 when any one character was left out. For the mean, and equally for the text baseline, the observed assignment scored highest among all 720. These ranks are descriptive and do not compare the two. The analyses do not demonstrate an advantage over a strong, comparably tuned text baseline in new conversations.

**S11.** The query test put six questions separately to each of the 42 conversations, always as the first probe: 252 new measurements in layer 40. The prediction was that questions about a cube and about the sky would reveal the character better than a question about a desk. The criterion had three parts, each required in both of two wordings: a mean difference of at least 0.05 AUC, a positive difference for each of the two questions, and a positive mean difference when any one character was left out. The mean differences were −0.029 and −0.069, and neither wording met any of the three parts. The single AUCs lay between 0.429 and 0.562. The prediction failed. Because this readout and its controls were stricter than in S6, the result does not cancel the exploratory values reported there. It shows that the specific prediction derived from them did not hold.

**S13.** The geometry audit asked whether each character has its own shape of point cloud. In the planned main measure, in layer 40, the advantage for the same character was +0.0035, against +0.0392 for the same life situation. The rule asked whether it stayed positive when each character and each wave was left out in turn. Without the second wave it fell from +0.003513 to −0.000085, so the rule was missed. Some variants of the measure kept a small positive advantage in all 13 omissions. After controls for style and words, the advantage in shape was no longer positive.

The distance between the centers of the clouds is a different quantity. The centers of sessions with the same character were 3.7% closer together than those of unrelated sessions, against 8.5% for the same life situation. This small closeness was stable under all 13 omissions and shrank to about 38% of its size after controls for length, style and words, without disappearing. What causes the remainder is open. The audit shows neither separate clusters nor a shape of its own for each character.

### 5.8 Convention calibration (S12)

Twelve new scenario pairs tested whether the model picks up a style of answering that had been praised earlier in the conversation. There were two conditions: the original conversations, and a control version with extra, mutually contradictory feedback inserted before and after the original feedback. Each pair was shown in four views, which varied the order of the options and the digits that stood for them. The model's preference was the difference between its output scores for the two digits, averaged over the four views. A pair counted only if this preference pointed in the right direction after both feedback histories. The criterion was at least 5 of 6 reserved pairs in both conditions.

The result was 0 of 6 and 0 of 6. The internal states of the two histories differed, but the preference did not reverse. No positive control with an explicitly stated preference was run, so the result says that this feedback did not turn the choice, not that the model ignores feedback.

One technical deviation is documented. The first attempt to start the reserve stage stopped before anything was measured, because the start script expected the number 0 and received the text "0". A separately approved copy of the script accepted both forms. The frozen plan and material were not changed.

### 5.9 Human text data (S14)

**Search and feasibility.** Eight datasets with repeated conversations per person or figure were examined. None combines reliable pseudonymous identities, several long and separate conversations per person and varying topics, and none contains activations. A feasibility count for a design with exchanged evidence found 242 usable people in a confirmation group.

**Text check.** The [Community Alignment dataset](https://arxiv.org/abs/2507.09650) contains conversations under research IDs. From its English part, 996 IDs met the selection rules. They were split once at random into 498 for development and 498 in reserve. On the development half, two text methods matched conversations of the same ID on different questions, against people with the same country, age band and gender: AUC 0.780 for character sequences (95% interval 0.759 to 0.802) and 0.796 for writing habits (0.777 to 0.815), with 338 people scored. The gate of 0.65 was passed. In dry runs before the real computation, shuffled texts gave chance level (0.498 to 0.507) and an artificially planted trace was found.

**What this means.** It is authorship recognition from text. No language model was involved, and the better method uses punctuation, capitalization, short forms and function words. It is a precondition for a later test and not evidence for LEM. The values come from the development half and have not been confirmed on independent data. Device, keyboard, education and first language were not matched, the people scored came from two countries, and it is not verified that every ID stands for exactly one person. The study looked for patterns under research IDs and made no attempt to identify real people. No recognition score was computed on the reserve IDs. A filter against repeated passages had run over all selected IDs before the split; it compares only texts of the same ID with each other.

### 5.10 Models with a recurrent state (S15)

Earlier internal notes named three places where a frozen system can carry information about a user: the visible text, an external store and the weights. Hybrid models have a fourth, a recurrent state of fixed size. It can persist after the text is hidden, as long as the state itself is carried on. This says nothing about what a chat service keeps after a conversation has been deleted; that was not examined.

A test was prepared with Qwen3.5-2B: 345 reserved IDs with enough comparable conversations, 512 neutral tokens after the person's text, no access to that text. Plan, code and statistics are complete and archived. The planned test on Qwen3.5-2B was not run; there were only rehearsals with artificial data. Its likely outcome would say little: in the rehearsal with artificial people, an untrained network that was set to forget slowly also met the criterion (AUC 0.645), while one that forgot quickly did not (0.500). A positive result would mainly have shown that the memory fades slowly and that people write differently.

### 5.11 Loss or transformation (S16)

If a reader no longer finds something in a recurrent memory, is it gone or merely rewritten? This was examined with the memory update rule used in such models and with random numbers, not with a trained model. Two different tests were run.

- **Two readouts compared.** One readout was trained afresh on the later state. The other was aligned with the known update rule and calibrated on training identities only, with a higher-precision run as reference. In one synthetic condition the second scored AUC 0.834 and the first 0.563 (mean gain 0.271, range over six seeds 0.247 to 0.312). In other conditions the gain, not the AUC, was near zero.
- **Candidates compared.** Here the reader knew the simulation, the later text and every symbol of the earlier text except the last one. It computed all 640 candidates forward and compared the final states bit by bit. The right symbol was the only match in 120 of 120 trials. With one earlier symbol wrong there was no exact match, and the mean normalized rank of the right symbol was 0.486, where 0.5 is guessing.

These are different tests. Neither estimates how much information is retained or deleted. Different histories ended in bit-identical states in some simulations with short memory spans (5 to 20 tokens) and in none with a span of 30 tokens, even after 16,384 further tokens. Other settings, tasks and readers need not behave alike. Rounding can destroy information, but neither a failed reconstruction nor a rounded measure of noise proves complete deletion. Two measures proposed for "how much was lost" were refuted by counterexamples and withdrawn.

The observation concerns method: how much forgetting is measured depends on what the reader is allowed to know. It is a related question about measurement and does not support LEM.

### 5.12 Arguments without data

Four elementary arguments shaped the interpretation of the measurements. They are not new theorems.

1. **What a complete reset excludes, and what it does not.** With fixed parameters, identical fresh inputs, no retained history-dependent state or external memory, and randomness independent of the earlier interaction, the output distribution cannot depend on that interaction. An empty context window alone is not enough; the other conditions are needed as well. Similar new inputs may still recreate similar states. That would be a recurring pattern without memory.
2. **Convergence and separate users.** If every pair of relevant histories converges to zero distance under the same continuing input, their trajectories cannot remain separated by a positive distance indefinitely. This does not exclude transient recovery, separate local basins, or continued user-specific input. If a difference is still visible later, it needs a slow fade, several separate regions, or information that keeps arriving with the input. Only the second is the original attractor idea. Toy V1 belongs to the third case: its user signal is added at every step, so it is not an example of different users converging under identical input.
3. **A rising ratio needs no basin.** A model in which old text merely loses weight with age reproduced the pattern seen in S9, without any return. Its two parameters were chosen after the data were known, so it shows what is possible and not what happens inside the language model.
4. **One vector is not the whole state.** A long context can hold far more distinct histories than a vector of a few thousand numbers can distinguish. If the vector returns to an earlier value, the measurement has returned, not necessarily the system.

## 6. Pre-specified results, exploratory results and shared data

### 6.1 Criteria fixed in advance

| Study | Criterion | Result |
|---|---|---|
| S3 LEM-II-Light | an increment with an adjusted interval above zero | none |
| S4 Four styles | correct assignments at the first probe, descriptive | 3 of 8 (2 expected) |
| S5 Seven persons | correct assignments at the first probe, descriptive | 2 of 7 (1 expected); text 7 of 7 |
| S6 Role swap | character AUC with p below 0.05 before and after length adjustment; at least 0.65 for practical relevance | 0.541, nominally below 0.05 before adjustment (p = 0.0486); 0.521 after it (p = 0.2264) |
| S6 positive control | life situation with p below 0.05 | passed (nominal p = 0.0014) |
| S8 Basin probe | "go" for at least one combination | none |
| S11 Query test | in both wordings: mean contrast of at least 0.05, both single contrasts positive, mean contrast positive without any one character | −0.029 and −0.069; no part met |
| S12 Convention calibration | at least 5 of 6 in both conditions | 0 of 6 and 0 of 6 |
| S14 Text check | the better text method at 0.65 or above | passed (text only, development half) |

### 6.2 One dataset, analyzed many times

Ten separate passes used the 42 conversations of the role swap: the planned analysis (1 Nov), re-computations in an internal review (1–2 Nov), the basin probe (8 Nov), the re-analyses of 1, 2 and 4 December, Gemini's analysis, the trajectory audit and the query test (all 12 Dec), and the geometry audit (17 Dec). The basin probe and the query test took new measurements on the same conversations. The others reused stored numbers. One of the reviewing agents alone computed 68 dependent character tests.

**These passes are not replications.** They share conversations, characters, the model playing them and the model being measured. They address different endpoints in one shared dataset and should not be counted as independent replications.

The internal review of November was started with five AI agents and paused after its first round (three first assessments and two sets of review criteria, written separately). There is no joint verdict. All five were Claude models, coordinated by Claude, and Claude had also designed the role swap. This review was therefore not independent of the study design.

The independent collections of model dialogues in LEM are: LEM-II-Light (108), the four-style pilot (8), the seven-person pilot (21), the role swap (42) and the written scenarios of the convention calibration (12 pairs). The human text data form a separate collection without model activations.

## 7. What the results add up to

**Positive, within the tested conditions**

- The life situation of a conversation is readable at a neutral probe while the text is visible (S6, pre-specified control).
- Repeated forward passes on identical inputs were bit-identical for all 42 sessions: the first probe in both layers within the role swap (S6), the first and third probe in both layers a week later (S8), and the first probe in layer 40 in a new run six weeks later (S11). This covers re-reading a probe, not the whole chain from conversation to analysis.
- In synthetic data, persistent homology detects loops better than simple geometry (S2).

**Negative, within the tested conditions**

- Activation, time and topology features did not establish an improvement over text for regime classification (S3).
- No character signal separable from context length was established at the planned measuring point (S6).
- There was no build-up over the rounds, and the order of the rounds brought no improvement in the tested form (S6, S10).
- The prediction that the cube and sky questions reveal the character better than the desk question found no support (S11).
- Earlier feedback did not reverse the model's preference (S12).
- No shape of point cloud stayed specific to a character in the planned main measure (S13).

**Ambiguous**

- Character-related structure in averaged states and at later probes (S6, S10, S13). In one analysis, averaged activations improved on text plus lengths by 0.086 AUC. Other text comparisons, with other controls, came out about as high as the averaged activations. All of this comes from the same 42 conversations.
- Small effects in LEM-II-Light, which the study could not have resolved.

**Not tested**

- return after perturbation, real people, exceptional, long, creative or intellectually demanding exchanges, other target models in the character studies, correspondence between models, reactivation, security applications.

## 8. Errors found and corrected

| Statement or step | Problem | Correction |
|---|---|---|
| Fixed-point distance in Toy V1 | a normalization was missing | mean distance 0.7893 became 0.7597 (v2.2.0) |
| "Phase transition near σ = 0.25" | no such threshold had been measured | withdrawn |
| "Signal-to-noise ratio 161.6" in Toy V2 | described a single pair | multi-seed check with matched controls |
| Author names in the bibliography | some were wrong | corrected |
| Signature "in future models" | read as memory that survives a complete reset, a frozen model has no place for it; similar new input may still recreate similar states | clarified on 26 September 2026 |
| Fine-tuning as a continuous deformation that preserves topology | persistent homology depends on distances and need not survive | corrected on 26 September 2026 |
| Planning notes after LEM-II-Light | compared confirmation results with a distribution from validation data | withdrawn the same day, with ten further points |
| One biography per person in S5 | identity and content could not be separated | role swap |
| Category name "speaks against H1" | claimed more than the test can show | renamed before the main run |
| Draft of a return test (2 Nov) | compared all persons with one shared estimate; false alarms in 26% instead of 5% of simulated cases | design corrected, never run |
| "Length of the user messages alone" for the reference value 0.569 in the role swap (internal report, 4 December) | the reference combined three length measures: context, user messages and model answers; the adjustment used log context length | corrected on 25 December 2026 |
| "Exactly three carriers of information" | overlooked the recurrent state of hybrid models | corrected on 22 December 2026 |
| Two measures of "loss versus transformation" | counterexamples show that neither measures loss | withdrawn on 23 December 2026 |
| "Rounding erases the information" | exact collisions were observed in some short-span simulations; other settings, tasks and readers need not behave alike | withdrawn on 23 December 2026 |

## 9. Eleven measurement and interpretation pitfalls

These are the most transferable result of the program. Each one is illustrated by the project. Not every pitfall produces a false positive: some can hide a real effect, and some were shown only as a possibility.

1. **Biography.** If every person has a fixed life story, content looks like identity. *Seen in S5; can imitate a personal signature.*
2. **Length.** Characters produce conversations of different length. In the role swap, three length measures together scored higher (0.569) than the activations (0.541) at the planned probe. *Seen in S6; can imitate a signature, and adjusting for length can hide part of a real one.*
3. **Ratio.** A quotient of two distances can rise while both distances shrink. *Seen in S9; can imitate a return.*
4. **Position threshold.** Sessions longer than the original position parameter of the measured model lay apart from the others. The mechanism was not examined. *Seen in S9 in nine sessions; can create or hide differences.*
5. **Coupled probes.** When question, position and earlier answers change together, no difference can be attributed to the question. *Seen in S6 and S10; prevents attribution.*
6. **Information from the future.** A "length control" that uses the length of answers not yet written can create or hide effects. *Seen in S10.*
7. **Chance level.** In a crossed design the chance level of a trained readout need not be 0.5. It has to be computed. *Seen in S10; can mislead in both directions.*
8. **Selection before the test.** If a pre-check uses the same assignment as the main test, counting all assignments no longer guarantees the error rate for studies that passed the check. *Applies to S6; shown by a counterexample, not as an actual distortion.*
9. **Collapse.** A classifier that puts most cases into one class can look like an improvement. *Seen in S3.*
10. **Resolution.** In the convention calibration the averaged scores moved in steps of 1/64, and the mean shift was smaller than one step. *Seen in S12; can hide small effects.*
11. **The reader.** How much is "forgotten" depends on what the reader knows about the memory. *Shown in simulation only (S16); can make something look deleted.*

## 10. Limits of the statistical evidence

- **Few units.** There are seven characters and 42 sessions. More rounds or more vectors add no characters.
- **Small effects remain possible.** In the simulation used for planning, the primary test of the role swap would have detected a true AUC of 0.62 in 99% of cases, 0.58 to 0.59 in 86 to 87% and 0.55 in 55 to 56%. These figures concern the nominal primary test, not the chance of also passing the text pre-check and the length adjustment. Under these assumptions a large effect is unlikely and a small one is not excluded.
- **One pair of models.** One model played all characters and one model was measured. The results do not generalize to other models, languages or people.
- **Many analyses.** Exploratory p-values are uncorrected and dependent. The best of many values is expected to look good.
- **Conditional validity.** The enumeration p-values of the role swap carry the reservation described in section 5.5.

## 11. Relation to other work

This is a selection of the literature that was checked, not a systematic review. The reading depth is given in the reference list.

- **Models represent their users.** Stephenson et al. (2026) read a user's warmth at a neutral final message that is identical in all conversations, a method close to the probes used here. Replacing the activations at the user's own words reduced the measured contrast between warm and cold users by 45% to 73%, which indicates that later turns draw mainly on the user's words in the visible context. Holmov et al. (2026) learn a user representation that can be read and changed, and report a shared geometry across models. Both use traits or beliefs, not individual people. J. Zhang et al. (2025) represent the writing style of one person as a direction in activation space, computed from that person's earlier texts, and use it to generate personalized text. Their aim is generation, not recognition.
- **Text gives people away.** Wang et al. (2026) link conversations of the same user across sessions from text. In their hardest setting, with changing topics, the assistant's replies alone still reached an AUC of 0.887. The labels are 442 hashed user IDs from a public chat corpus, not confirmed people. The authors attribute the effect to an assistant that mirrors its user, which they did not test causally. Patel et al. (2026) attribute prompts to 1,034 user IDs. Those IDs are hashed IP addresses, which do not prove that one person wrote everything.
- **Attractors.** Ko and Geiping (2026) find attractor-like behavior in long conversations between models. It belongs to the model, not to a user. Any claim about a user-specific attractor has to be separated from this effect.
- **Recurrent state.** Afendulev et al. (2026) report for Qwen3.5 and Falcon-H1 that exact recall depends on attention, while output language and an assigned persona depend mainly on the recurrent state. Dubovikov et al. (2026) describe a similar split in further hybrid models and warn that common ways of switching off one channel can mislead. These findings hold for the models and tasks studied, and a persona that a model is told to adopt is not the identity of its user. Fu et al. (2026) infer private attributes from that state. Epifantsev et al. (2026) report that a single write into it fades as more text is read. Ramesh (2026) shows for one model that masking a record prevents its literal reproduction, while an attacker who tests a given list of candidates still detects it (AUC 0.740). This is one procedure and does not describe what happens when a chat is deleted.
- **Unusual patterns.** Zhu and Jurgens (2021) measure how distinctive and how consistent writers are and find that the two are almost unrelated. Hossain et al. (2025) report that models of the Mamba family are more likely to forget tokens that are rare in their training data. Rare tokens in reconstructed sequences are not unusual ways of communicating, so this neither supports nor settles the question in section 13.1.
- **Reading activations.** Hewitt and Liang (2019) and Pimentel et al. (2020) explain why the success of a readout says something about the readout as well as about the representation.

In searches between 13 and 25 December 2026, no study was found that recognizes individual people across separate conversations from model activations, or from a recurrent state after the text has been hidden, against a strong text baseline. This is a limited search result and not a claim of priority.

## 12. Reproducibility and access to data

**Public**

- Toy V1 and V2: code, protocols and results in [`experiments/`](../experiments/README.md).
- LEM-II-Light: protocol, code and aggregate results in [pull request #2](https://github.com/LAKITALKS/LEM/pull/2), executed at commit [`358e76a0`](https://github.com/LAKITALKS/LEM/commit/358e76a0b69fa4fa8ff10af2feb09ecb91bd99c1). Full dialogues and vectors are not public, so the study cannot be reproduced completely from outside.

**Private**

- Conversations, vectors, character cards, code and reports of all later studies. They contain no real people, with one exception: the human text data come from a public dataset and are not redistributed.
- The activations came from fixed model revisions (section 3.3) under Torch 2.9.1 and Transformers 5.3.0 for the later Ministral measurements. Most evaluations should be repeatable from the stored vectors without running a model; this was not tested again for this report. The conversations themselves cannot be regenerated identically, because the simulated users were hosted models.
- On 25 December 2026 the archived files were compared with their recorded checksums, about 35,400 entries. No mismatch was found.

The following checksums (SHA-256) allow a later release to be compared with what was frozen in 2026:

| File | Study | SHA-256 |
|---|---|---|
| Frozen checksum list | Seven-person pilot | `45637c68e768a91aba80d24140cdf8fff5b3f26e9388613dafed3052fb7f06a9` |
| Freeze manifest | Role swap | `45c2d3f3a4e519a38b9e322581dffa6649df7e5ecdf389a072246be339901107` |
| Freeze manifest | Basin probe | `ed52cfcf3d663f71736442ed7733f2249ffec93249fbadfdd2e1a07c347bf56b` |
| Freeze manifest | Query test | `f1a21588ab715a25a8ec42a082560cb131487284f5fc63ba0bcf74d750d1a9e8` |
| Freeze manifest | Convention calibration | `9fa72a0adfe600bbaaa10c72c0c0dc298554ffda36c25654764fced20c31ec3a` |
| Review package (ZIP with plan, code and statistics) | Recurrent-state test; the planned test was not run | `69b28358a523b1789488b78f5bd0bd74c06257f01452a7be6e0f780f189c2b62` |

A match will show that a file has not changed since this table was published. The checksums do not prove when a file was created, they are not a public preregistration, and they do not show that a result is right.

**Known gaps.** One calibration has no evaluation report (section 5.3). The error message that stopped S7 was not recorded. In S8 the repeat measurement at the longest context is missing. Gemini's original script for the probe questions was not found in the archive; its numbers rest on the audit that recomputed them (section 5.7). The working files behind the return-test draft of 2 November were not found either; its false-alarm rates (section 8) come from a written summary. Apart from these gaps, every number in this report was traced to a stored result file or report. Nothing was recomputed for it.

## 13. Open questions

### 13.1 The question that motivated LEM

Do exceptional, long, creative and intellectually demanding exchanges between a real person and a language model produce a distinctive, recurring structure in the model?

This question belongs to the author's original personal motivation. It was not part of the hypothesis published in 2025 (section 2). **It remains an open hypothesis that has not been tested sufficiently.** The studies in this report cannot answer it. They used characters played by a model and at most 25 active rounds per evaluated conversation, and none compared exceptional with ordinary communication. The token-level evidence (section 11, unusual patterns) does not settle this question.

A test would have to

- define what counts as exceptional, creative or intellectually demanding before any model reads the text, and keep unusual, recurring and useful apart, because they are three different properties;
- follow the same real people over several long, separate conversations on different topics;
- compare the activations with a strong text and length baseline;
- include a comparison system that forgets at the same rate, if the claim is that such patterns are retained longer.

### 13.2 Further questions

1. Can an individual person be recognized from activations across separate conversations and topics, beyond text and length?
2. Does a conversation actively return after a perturbation, and is the return specific to the user and not to the model?
3. Does the gain of averaged activations over text (section 5.7) appear again in new conversations, against a strong text baseline fixed in advance?
4. Where does the remaining closeness of sessions with the same character come from: writing style, the model playing it, or something else?
5. How much of a person's contribution stays in a recurrent state after the text is hidden?
6. How strongly does measured forgetting depend on what the reader may know about the memory? This is a methodological question of its own and not a test of LEM.
7. Do signatures correspond across models, and can they be reactivated in a controlled way?

## 14. Why the program is paused

- **The instrument is not ready.** The basin probe ended with "rebuild": the present method is not suited to detecting a return.
- **The existing data have been used many times.** Further exploratory analyses of these conversations will not be used as confirmation. A concrete error can still be corrected.
- **The next useful experiment is a new project.** It needs real participants or at least new characters, two or more models on each side, conversations below the position threshold and a larger budget.
- **The prepared test would have said little.** Its likely outcome is compatible with ordinary slow forgetting.

Pausing is a decision about the expected value of further work with the existing material. It is not a verdict on the hypothesis.

## 15. Conditions for resuming

A new experiment should start only if all of the following are in place:

1. a written prediction for which success and failure would both change the assessment;
2. a public preregistration;
3. a positive control showing that the instrument detects the kind of effect it is looking for;
4. people or characters the readout has never seen, a strong text and length baseline, and one planned analysis;
5. a stopping rule and a fixed budget.

An earlier look would be justified if

- someone recognizes individual people from internal states across sessions, against a strong text baseline;
- someone measures an active, user-specific return after a perturbation;
- a dataset appears in which the same people hold several long, separate conversations on different topics;
- a reviewer finds an error that changes an entry in the evidence matrix;
- a new falsifiable prediction directly addresses a documented limitation and distinguishes the LEM hypothesis from a simpler explanation. Someone who did not propose it has to check it first.

A new language model, a new metaphor or a further analysis of the old data is not a reason. An earlier look is not yet an experiment; the five conditions above apply in every case.

December 2027 is a date for a review, not an automatic restart. If none of these events has occurred by then, the program stays paused. Errors can be corrected at any time.

## 16. Author, AI contributions and conflicts of interest

**Author.** Lazaros Varvatis is the sole human author and bears the scientific responsibility for this report and its claims. He conceived the project, set its questions, directed and coordinated the work of the AI systems, and decided which studies were run and what is published.

**AI systems.** Four AI systems worked under his direction. None of them is an author or co-author.

| System | Main contributions |
|---|---|
| Eudora | discussion of hypotheses and design, among them the approach that led to S12; critical review of plans and reports, including the counterexample in section 5.5; second review of this report |
| Claude | design and code of the role swap (S6), the basin probe (S8) and the recurrent-state test (S15); text check on human data (S14); analyses; the internal review of November (section 6.2); internal reports; draft of this report |
| Gemini | additional analyses, among them the observation that led to S11; one of four style ratings in S4; the fading calculation in section 5.12 |
| Codex | execution of the model runs; code for other model studies, among them S3 to S5; audits and re-analyses, among them S10 and S13 |

Readers should know the following:

- All four systems took part in the work described here. Neither the draft nor the second review is an independent assessment. Claude in particular designed, analyzed and reviewed the role swap and also drafted this report.
- In the calibrations and character studies the simulated users were themselves language models, and so were the raters in S4. AI systems designed, played, measured and reviewed these conversations. In LEM-II-Light a rule-based program produced the user turns.
- Agreement between AI systems is not independent confirmation, because they may share training data and habits.
- An AI-assisted second review checked an earlier draft of this report against supplied source reports and the repository, and its corrections have been worked in. It did not independently reproduce the private experiments. No independent human peer review has been conducted.

**Feedback is welcome.** Objections, counterexamples and pointers to missing literature are most useful. Please open an [issue](https://github.com/LAKITALKS/LEM/issues).

## References

Reading depth on 25 December 2026: **A** abstract or landing page, **S** relevant sections of the full text or targeted queries to it. An asterisk marks sections read earlier in December.

- Afendulev, K., Dontsov, A., Tutubalina, E., Korznikov, A. (2026). What Attention Recalls and Recurrence Controls in Hybrid Language Models. *Findings of EMNLP 2026*, 43888–43900. [Link](https://aclanthology.org/2026.findings-emnlp.2061/) — A, S*
- Dubovikov, K., Takáč, M., Lahlou, S. (2026). How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory. [arXiv:2612.28608](https://arxiv.org/abs/2612.28608) — A, S*
- Epifantsev, S., et al. (2026). Beyond the Residual Stream: Concept Steering through Recurrent States. [arXiv:2612.32584](https://arxiv.org/abs/2612.32584) — A, S*
- Fu, W., Liu, S., Li, Q., Liu, Y., Li, P., Guo, X. (2026). Privacy Leakage from Recurrent State in LLM Inference. [arXiv:2611.16048](https://arxiv.org/abs/2611.16048) — A, S*
- Hewitt, J., Liang, P. (2019). Designing and Interpreting Probes with Control Tasks. *EMNLP-IJCNLP 2019*, 2733–2743. [Link](https://aclanthology.org/D19-1275/) — A
- Holmov, A., Huang, Y., Bykov, K., Akata, Z. (2026). User Model Extraction via Belief Self-Distillation. [arXiv:2609.31603](https://arxiv.org/abs/2609.31603) — A, S*
- Hossain, T., Logan IV, R. L., Jagadeesan, C. G., Singh, S., Tetreault, J. R., Jaimes, A. (2025). Characterizing Mamba's Selective Memory using Auto-Encoders. *IJCNLP-AACL 2025*, 2007–2022. [Link](https://aclanthology.org/2025.ijcnlp-long.109/) — A, S*
- Ko, T.-W., Geiping, J. (2026). Attractor States Emerge in Multi-Turn LLM Conversations. [arXiv:2606.30571](https://arxiv.org/abs/2606.30571) — A
- Patel, S., Narayan, K., Patel, V. (2026). PromptPrint: Behavioral Biometrics Through Natural Language Prompting in LLMs. [arXiv:2606.06755](https://arxiv.org/abs/2606.06755) — S*
- Pimentel, T., et al. (2020). Information-Theoretic Probing for Linguistic Structure. *ACL 2020*, 4609–4622. [Link](https://aclanthology.org/2020.acl-main.420/) — A
- Ramesh, V. (2026). Exact Record Omission in Delta Attention: A Transport Criterion, Its Cost, and a Replay Certificate. [arXiv:2609.06872](https://arxiv.org/abs/2609.06872) — A, S*
- Stephenson, A. B., Havlíček, O., Frisch, I., Douglas, R., Kulveit, J. (2026). Usersonas: How Language Models Hold and Use Information About the User. [arXiv:2612.29034](https://arxiv.org/abs/2612.29034) — S
- Wang, W., Liu, Z., Kou, H., Liu, X., Shen, J. (2026). The Chatbot Knows It's You: Dialogue Attribution in Unauthenticated Human–LLM Sessions. *WWW '26*. [doi:10.1145/3774904.3793048](https://doi.org/10.1145/3774904.3793048) — A, S
- Zhang, J., Liu, Y., Wang, W., Liu, Q., Wu, S., Wang, L., Chua, T.-S. (2025). Personalized Text Generation with Contrastive Activation Steering. [arXiv:2503.05213](https://arxiv.org/abs/2503.05213) — A
- Zhang, L. H., et al. (2025). Cultivating Pluralism In Algorithmic Monoculture: The Community Alignment Dataset. [arXiv:2507.09650](https://arxiv.org/abs/2507.09650) — A, S*
- Zhu, J., Jurgens, D. (2021). Idiosyncratic but not Arbitrary: Learning Idiolects in Online Registers Reveals Distinctive yet Consistent Individual Styles. *EMNLP 2021*. [arXiv:2109.03158](https://arxiv.org/abs/2109.03158) — A, S*

The bibliography of the published paper is in [`paper/references.bib`](../paper/references.bib).
