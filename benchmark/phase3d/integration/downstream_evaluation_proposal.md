# Proposed paired grounded evaluation

Evaluate the original grounded workflow against Hybrid B/A on the same
reaction units. Freeze the population, reviewed reference criteria, retrieval
resources, original prompt, public `gpt-6.1-terra` model, low reasoning effort,
and 2,048-token output budget before execution. The EC-assisted path should
have a separate review of EC evidence origin and an independent evaluation.

Use a fixed maximum of 60 validation reactions and the seven reviewed
May–Sershen no-match reactions. Include every Hybrid B/A recovery and loss
from the permitted-validation replay. Spend the remaining validation slots
on a reproducible, cluster-aware draw from three strata covering changed
Top-10 sets, changed complete requests with the same Top-10 set, and
unchanged complete requests. Freeze the IDs and draw seed before preparing
requests. Analyze stratum-specific outcomes and use sampling weights for
population summaries. The May–Sershen no-match units form a separate
descriptive abstention cohort.

Build both complete request bodies with the public adapter. Reuse compatible
terminal results only after exact payload-hash comparison by reaction. Cache
an identical request once and score its response for both arms. The
67-pair design caps primary unique requests at 134 before reuse. Any live
run requires its own authorization and a pinned cost cap. Estimate input
tokens on the frozen payloads, then use the authorized model rates and
observed output and reasoning token usage to report actual per-arm and
paired costs.

Report exact annotation accuracy on positives, precision among selections,
and coverage. Report correct and incorrect abstentions separately, along
with service failures. Measure selection accuracy when the reference is
present in Top 10, recoveries and losses of correct annotations, and how
the seven no-match cases are adjudicated. Report paired differences and
cluster-aware uncertainty. The frozen candidate table can guide sampling;
retrieval recall alone gives no selection or abstention result.
