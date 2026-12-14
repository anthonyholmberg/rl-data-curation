"""RL data curation: find problems that give GRPO a learning signal for a given model, with reliable rewards.

Commands, in pipeline order (`bin/curate <command> <campaign>`; the walkthrough is README.md):
    fetch           login  download the campaign's datasets and the model profile's checkpoint
    pool            CPU    load sources, classify answers, dedup, decontaminate, sample, audit the reward on references
    freeze          CPU    save the pool as a frozen pool (smoke sets: the same problems for every model and cluster)
    submit-measure  GPU    sample answers with vLLM and score them, as scheduler jobs (bin/curate); resumable
    status          CPU    measurement progress and time left
    plan-b          CPU    from stage A: which problems get more answers (posterior chance of being learnable)
    estimate        CPU    merge answers, per-problem pass-rate posterior, learning signal, answer audit
    rescore         CPU    score saved answers again after a reward fix
    select          CPU    the training set, held-out set(s) and a random baseline of the same size
    report          CPU    report.md and summary.json: funnel, pass rates, reward audit, selection, group size, compute
    compare-models  CPU    the campaign side by side for every model measured on it
    plan-c          CPU    group-size check: a sample to top up to N answers per problem (then measure stage C<N>)
    scaling         CPU    group-size check: pass@G and mixed groups@G, measured vs predicted
    test-sets       CPU    the test sets for comparison runs
    compare         CPU    learning signal and test scores of comparison runs
    doctor          both   is this site ready (runtime, folders, reward, model; --gpu: GPUs and vLLM in a job)
    compact, migrate       housekeeping: merge answer files; move an old-layout campaign to the per-model layout

Three configs meet at every command (curate/config.py): a campaign (curate/configs/), a model profile (models/)
and a site (sites/<site>/site.yaml). Nothing in curate/ knows about a particular cluster.
"""
