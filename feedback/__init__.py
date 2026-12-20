"""User feedback loop (principle 6).

answers  short-lived record of each chat answer (Redis), so a rating can be
         tied to exactly what was answered, from what, by which versions
store    PostgreSQL table of ratings, with the answer's context and trace ID

A thumbs-down evicts the answer from the semantic cache, and the evals export
(python -m evals.feedback_export) turns thumbs-down answers into draft eval
tasks. See docs/architecture/low-level-architecture/feedback.md.
"""
