"""RL data curation: find problems that give GRPO a learning signal for a given model, with reliable rewards.

Commands, in pipeline order (`python -m curate --help`; the walkthrough is README.md):
    pool         CPU   load sources, classify answers, dedup, decontaminate, sample, audit the reward on references
    measure      GPU   sample answers with vLLM and score them; via curate/submit_measure.sh, resumable
    status       CPU   measurement progress and time left
    plan-b       CPU   from stage A: which problems get more answers (posterior chance of being learnable)
    estimate     CPU   merge answers, per-problem pass-rate posterior, learning signal, answer audit
    rescore      CPU   score saved answers again after a reward fix
    select       CPU   the training set, held-out set(s) and a random baseline of the same size
    report       CPU   report.md: funnel, pass rates, reward audit, selection, group size, compute
    plan-c       CPU   group-size check: a sample to top up to N answers per problem (then measure stage C<N>)
    scaling      CPU   group-size check: pass@G and mixed groups@G, measured vs predicted
    test-sets    CPU   the test sets for comparison runs (normally written by curate/submit_comparison.sh)
    compare      CPU   learning signal and test scores of comparison runs
"""
