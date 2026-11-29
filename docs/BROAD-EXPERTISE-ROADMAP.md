# Broad expertise and useful work in AIX

Tracking epic: [#452](https://github.com/pfolex/verifiable-ai/issues/452).
Planning baseline: November 29, 2026; source cf94a48b6993fe65abeb60847e256f623f64df18.

## Mission

Help users complete expert-level work across an expanding range of subjects.
Broad expertise is the ambition; demonstrated task performance is the acceptance
criterion. Neither every subject nor universal correctness has a finite completion
test. Coverage, uncertainty and limitations must remain visible.

AIX is a framework with a shared reasoning model, optional specialist weights,
current-source retrieval and authorized tools. Each component's contribution
must be reported. Tool-assisted task success is useful but is not unassisted
neural reasoning.

## Skill identity and evidence

Extend the existing subject_expertise_index and #352/#353/#416; do not build
another disconnected certification system. Define stable skill IDs, scope,
prerequisites, aliases, curriculum references, task families and verifiers.
Versioned names and identical cartridge copies must not inflate distinct learned
capability counts. Alias migration requires explicit review.

Keep separate counts for registered skills, skills visited during training,
evaluated skills and skills meeting a defined proficiency protocol. Evidence
belongs to a precise checkpoint, tokenizer, cartridge bank, source revision,
execution mode and evaluation dataset. It records counts, uncertainty, costs,
limitations and a retest policy. No universal proficiency threshold is assumed.

A useful proficiency ladder is:
- Registered: definition exists; ability unknown.
- Training visited: eligible examples were actually used; ability not implied.
- Evaluated: task outcomes recorded, including failure.
- Qualified within scope: predeclared task-specific criteria and retention passed.
- Independently reproduced: another operator repeated the relevant protocol.

These are evidence states, not automatic labels inferred from training loss.

## Thousands of skills in the curriculum

Support a large catalog with interleaved minibatches, combining broad coverage,
development-failure emphasis and training-only replay. Record actual example and
token coverage; prevent starvation and repeated aliases monopolizing training.
Enforce resource budgets and prerequisites. A large catalog can be processed
sequentially on limited hardware; concurrency depends on available hardware.

Integrate with #407/#409/#410/#412/#414/#442. Keep development and final answers
out of curriculum generation, retrieval, replay and teacher prompts. Related
template exposure must be acknowledged. Thousands of registry entries in a
scheduler test demonstrate software scalability, not thousands of learned skills.

## Measure expertise through useful work

Initial workflows should include small software repairs, quantitative analyses
and source-grounded research. Each has a deliverable, explicit assumptions,
completion rubric, applicable verifier and review boundaries. Test unfamiliar
combinations of skills as well as isolated exercises.

A model that solves a formula about test coverage has not demonstrated that it
can repair a repository. Research requires supported citations, programming
requires actual generated code plus isolated tests, and quantitative work requires
correct interpretation as well as arithmetic. Test-passing is scoped evidence,
not a universal proof of correctness.

Route from user inputs and declared model capabilities without reference-answer
access. Explain uncertainty and request missing task constraints when necessary.
Calibrate abstention rather than treating fluent output as confidence. External
actions and access to user data remain within user authorization.

## Delivery sequence

| Work | Tracking | Acceptance |
| --- | --- | --- |
| Canonical registry and evidence | [#453](https://github.com/pfolex/verifiable-ai/issues/453) | Reviewed small catalog, alias migration, evidence validation and stale-result tests |
| Mixed-skill training | [#454](https://github.com/pfolex/verifiable-ai/issues/454) | Reproducible bounded schedule, coverage/replay accounting and measured retention |
| Cross-domain useful work | [#455](https://github.com/pfolex/verifiable-ai/issues/455) | Actual task artifacts, compositional tests, verification and honest failures |

The first milestone is a curated cross-domain slice plus software tests for
1,000 synthetic skill entries. Expand real skill coverage only with suitable
data, model capacity and evaluation evidence. Run controlled backbone-versus-
specialist comparisons and retain unsuccessful results.

Existing framework #437, original-model research #448/#449 and external benchmark
work #441 remain prerequisites and complementary tracks. Do not replace working
training/evaluation systems merely to increase subject counts.

## What this document changes

This is a roadmap, not an enabled feature or a declaration of expert capability.
It does not modify the running daemon, model weights, subject certification or
training budget. Live integration requires tested implementation, separate
retention evidence and the existing promotion/rollback policy.
