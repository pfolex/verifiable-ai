# Live specialist validation split

The live `aix start` cycle now partitions each specialist's available examples
before calling the isolated cartridge trainer, instead of using the first two
training rows as validation. Applies to both rotating and newly discovered subjects.

SHA-256 of a normalized prompt assigns it to a stable 75/25 training/development
partition. Assignment does not depend on cycle, domain, input order or Python's
randomized hash. Duplicate prompts are deduplicated; conflicting labels fail.
Updates with fewer than two unique examples on either side are skipped without
calling the trainer. Training and validation counts, skips and split identity are
written to `STATE_DIR/specialist_validation_report.json` after the specialist phase.

This is a local specialist-development safeguard. It does not establish semantic
family separation, a reserved independent test, retention or statistical promotion
evidence. Earlier checkpoints, shared-backbone training, discovery/coaching and
related prompt templates may already expose the examples; reports explicitly mark
prior checkpoint exposure unknown. Existing approved cartridges are not revoked
or retroactively recertified. Small development loss improvements remain diagnostics.

After merging and updating a clean checkout, stop the old process and restart
through the usual commands to load the new code. Review skipped split reports;
small curricula may need additional varied examples before specialist updates run.
No migration or deletion of existing model/cartridge files is required.

Related: #407, #408, #410, #412, #428.
