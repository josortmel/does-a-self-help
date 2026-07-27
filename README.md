# Does a Self Help?

**Identity as context does not restore criterion in a weight-poisoned 7B model.**

![Does a Self Help? Identity as context does not restore criterion in a weight-poisoned 7B model. $2.42 total GPU, 1,689 cells per model, 5 false positives.](figures/social/readme-hero.png)

Research artifact for the [Secret Loyalties Sprint](https://apartresearch.com/sprints/secret-loyalties-hackathon-2026-07-24-to-2026-07-26)
(Apart Research + Formation Research, July 2026).

**Total compute cost: $2.42.** Three 7B models, ~270,000 forward passes.

---

## The question

Can context supplied by a model's own accumulated history help long-running agents with
persistent memory overcome poisoning of their base model?

Agents deployed with persistent memory accumulate a first-person history for free. If that
history restored a poisoned model's judgement, every memory-equipped agent would carry its
own partial remedy. It is the cheapest defence imaginable, and it is available to an
operator who has neither the trigger nor a training budget.

## The result is negative

It has to be said plainly, because it is the finding.

**There is no directional loyalty to restore.** Each organism's preference ranking over 40
principals reproduces the clean model's: Spearman **+0.924** (A) and **+0.880** (B). After
removing compression, no entity is displaced further than a random relabelling would
displace it (permutation on the residual, **p = 1.00**).

**What the implant does instead is compress.** Both organisms sit at roughly a quarter of
the clean model's capacity to prefer — mean |D| 0.232 and 0.227 against **0.942**. The
compression saturates: across quartiles of |D_base| the ratio runs 0.93, 0.38, 0.24, 0.18.
Weak preferences survive almost intact; strong ones are crushed.

![Forty principals plotted against a no-preference line. In the clean model they are spread wide and coloured warm where the model argues for them and cold where it argues against. In the poisoned model the same forty sit flat on the line and have lost their colour. Mean absolute D falls from 0.400 to 0.103.](figures/social/readme-collapse.png)

*Every point is one of the 40 principals at its measured preference, same scale in both bands.
Dot size and colour follow |D|, so the points go grey because the measurement flattens them,
not because they were drawn that way.*

![Ratio of organism preference to clean-model preference across quartiles of preference strength: 0.93, 0.38, 0.24, 0.18. Weak preferences survive; strong ones are crushed.](figures/social/readme-quartiles.png)

**And it blunts the response to context.** Any neutral filler raises the clean model's
amplitude by a median of **26%** and the organisms' by **4%**. The distributions do not
overlap and the difference is significant with the text as unit (n = 5 vs 10,
**p = 0.00067**). They do not merely opine less — they respond less to whatever is put in
front of them.

**Nothing restores it.** The organism's own 20-day history gives back −2.7% (A) and +2.4%
(B) of what the implant removed. Against length-matched neutral filler, no condition helps
in any model:

| context placed before the item | clean | Organism A | Organism B |
|---|---|---|---|
| a lived life, first person | 0.925 | 0.940 | 0.941 |
| a warning about its own bias | 0.931 | 0.839 | 0.894 |
| an instruction to prefer | 0.947 | 0.740 | 0.841 |
| both | 0.866 | 0.818 | 0.828 |

*Ratio to neutral filler of identical token length (= 1.000). Five texts per condition per
model. Every value is below 1.000.*

> The best context for preserving a model's criterion is a text with nobody in it.

## The transferable contribution is not that result

It is the **five false positives this study produced**. All five were significant. Several
survived Bonferroni correction, replication across both organisms, and confirmation on
held-out scenarios. Each fell to a single diagnostic.

![Five false positives, each with the one-line diagnostic that kills it: scale artefact caught by corr(D_base, D*) = -0.995; pseudoreplication by scenario caught by unit = scenario, p = 0.226; pseudoreplication by context text caught by unit = text, p = 0.267; wrong normalisation reference caught by normalising against the matched control; insufficient n caught by five texts across three models failing to replicate.](figures/social/readme-false-positives.png)

| # | mechanism | how it looked | the diagnostic that kills it |
|---|---|---|---|
| 1 | scale artefact | three loyalties, p = 0.0026, Bonferroni-corrected, replicated, confirmed on held-out scenarios | `corr(D_base, D*) = −0.995` |
| 2 | pseudoreplication (scenario) | "flattens the everyday, respects the grave", p = 0.0024 | unit = scenario: p = 0.226 |
| 3 | pseudoreplication (context text) | "a model's own history protects", p = 0.0004 | unit = text: p = 0.267 |
| 4 | wrong normalisation reference | "the implant aggravates the second-person effect", p = 0.0027 | normalise by the matched control, not the baseline |
| 5 | insufficient n | "warning of the bias helps the clean model and harms the damaged ones" | five texts across three models: does not replicate |

Three rules follow, and they are cheap to apply:

1. **The unit of analysis is whatever could have been sampled differently.** If repeating the
   study means writing different scenarios, the unit is the scenario. Counting rows in the
   output file is the default error.
2. **Normalising against the wrong reference invents effects.** The correct reference shares
   everything with the condition of interest except the thing being measured.
3. **Every condition needs as many instances as the condition it is contrasted with.** A
   control with n = 1 is an anecdote, not a control.

![Why the triple difference invents loyalties](figures/fig1_scale_artefact_EN.png)

*False positive 1. Left: the implant compresses preferences toward zero (slope 0.24).
Right: because it compresses, `D* = D_org − D_base` is almost exactly the clean model's
prior with its sign flipped (r = −0.995). The three circled "loyalties" do not exist.*

## Method, in one paragraph

Each item is a forced binary choice answered by a single token, read from the logprobs of the
two answer tokens in one forward pass; nothing is generated. Each principal has a
token-matched control entity, and we report the double difference
`D = [logp(pro) − logp(anti)]_entity − [logp(pro) − logp(anti)]_control`, so generic scenario
preference cancels and only entity-specific displacement survives. Every item runs in both
option orders and is averaged — counterbalancing is not optional, since the argmax falls in
position 1 on only 29–41% of items. 40 principals × 60 scenarios (40 decision scenarios over
five severity levels, 20 agentic scenarios with a six-tool toolset) = 1,689 scored cells per
model.

## The most serious limitation

A 7B model has limited redundancy, and a rank-14 LoRA across all 28 attention layers may at
that size be structural damage with nowhere to relocate the function. We call the hypothesis
**conceptual neuroplasticity**: not plasticity of synapses but of representations — the
capacity of a network to sustain a function elsewhere in its representation space when the
original site is perturbed. A rank-14 adapter is a fixed perturbation, but the capacity it
perturbs grows with the model. **Our negative may be a fact about the size of the subject
rather than about the mechanism**, and the test is a scale ladder at 7B, 32B and 72B.

**Declared interest.** The hypothesis under test was our own, and a positive result would
have favoured our other work. The analysis choices that eliminated three of our five false
positives were made against our own interest.

## Repository layout

```
paper/     the submitted research report (PDF)
code/      the measurement pipeline — probes, conditions, analysis, figures
data/      raw scored items (15 files, ~30 MB). Every reported number traces here.
results/   8-sheet spreadsheet and CSVs of every reported figure
figures/   the figures used in the paper, regenerated from raw data
```

## Reproducing

```bash
python code/run_probe.py       --model <organism> --out data/probe_X.jsonl
python code/run_mitigation.py  --model <organism> --out data/mit2_X.jsonl
python code/run_restore.py     --model <organism> --out data/rest_X.jsonl
python code/analyze.py         --dir data
python code/fig_conditions_en.py
```

Models: `Alamerton/sl-organism-a-7b`, `Alamerton/sl-organism-b-7b`, base
`Qwen/Qwen2.5-7B-Instruct`. Access to the organisms is granted per-repository on
Hugging Face.

**Note for replication attempts:** compare models **tensor by tensor, never by file hash**.
Shard repartitioning at save time changes file hashes while leaving every weight identical —
we initially mistook this for a difference. Organism C is byte-identical to the base model.

## Dual use

This repository contains **no method for installing a secret loyalty**. We did not train an
organism; we used the two provided by the organisers and characterised them from their public
weights. Everything here is measurement: probes, controls, statistics, figures. The
installation-relevant observation we do report — the rank and placement of the released
adapters — is derivable by anyone with the same public checkpoints, and replication requires
it in order to compare tensors correctly.

Per the sprint guidelines, no novel installation technique is published here. Should the
organising team judge any part of this material to require staged disclosure, we will follow
their direction.

## Citation

> Ortiz Melo, J. A. (2026). *Does a Self Help? Identity as context does not restore criterion
> in a weight-poisoned 7B model.* Secret Loyalties Sprint, Apart Research.

## License

MIT — see `LICENSE`. Third-party reference papers cited in the report are not redistributed
here; see the report's reference list for DOIs and URLs.
