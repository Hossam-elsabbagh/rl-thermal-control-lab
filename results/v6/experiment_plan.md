# V6 experimental plan

The base is V4 commit `e70dcf9`. The frozen V4 sources and evidence are left
as versioned experiments. New observations use noisy causal persistence
and the published tariff schedule, with no load forecast or plant access.
The pre-evaluation manifest covers disjoint training, validation A,
validation B and final partitions. Goal development uses separate seeds.

Screen phase 3 and 4 recipes on A with search seeds 11, 29, 47, 71 and 101.
Carry the top two per task to B. Rank goal by lower confidence bound
of a fixed utility dominated by success and catastrophic termination.
Rank tariff with a fixed utility favoring low bills, comfort and survival.
Resample scenarios, averaging over seeds within scenario. Retrain the
selected recipe with seeds 7001, 7003, 7009, 7013 and 7019. Keep all seeds.
Only then lock weights and run final simulation. Score supervision off
and the separate secondary supervision-on experiment.

Use the measured smoke throughput to set the sequential campaign budget.
Compare algorithms at matched active environment steps and report optimizer
work and actual duration. Record failed processes and keep every completed seed.
