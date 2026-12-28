# Interim verified outcomes at 20:20 CET (2026-12-28)

These are successful completed jobs only, not the finished overnight study. The raw JSON was parsed from the exact published job logs in the corresponding Actions runs. Other experiments continue.

- Learned-feature 14×14 wide, seed 98765: the dense CNN achieved 99.30% official accuracy (validation 99.16%), 113,458 total parameters, theoretical 1,243,744 MAC/image. Genetic 80-edge readout: 99.26% official accuracy (validation 99.03%), 112,898 TOTAL encoder+head parameters, theoretical 1,243,184 MAC/image. Genetic 160-edge readout: 99.30% official (validation 99.21%), 112,978 TOTAL parameters, 1,243,264 MAC/image. This is a gradient-trained CNN encoder, NOT the original small pure genetic DAG; the encoder dominates cost. Four configurations were prespecified; this is only the first returned.
- Native hybrid gradient optimization, completed fixed graphs: roughly 85–90% official accuracy; evolved-init vs random-init on same topology are essentially equal. Expanded small 14×14 DAG with 128 added ReLU nodes and fan-in64 achieved 97.29% and 97.35% official accuracy on paired seeds (9,696 / 9,706 active links); 28×28 corresponding expanded topology achieved 97.09% and 96.50%. Expanded wide jobs not yet complete.
- 14×14 exact 100k continuations: cap24/H512 seed45678 reached 89.80% **validation** accuracy with 252 links; no-hidden seed98765 retained 89.80% validation on 336 links (same 10k champion accuracy). Two of six jobs done; not comparable to official-test CNN accuracy.
- Full-data pure-genetic screen initial two jobs have completed: seed98765 no-hidden14 batch750 88.94% validation, 328 links; sigmoid cap24 14 batch750 88.41% validation, 234 links. Additional cases and automatic promotion pending.

See [overnight study](../overnight-99.md). Further experimental branches investigate compact learned encoders and pruning/retraining sparse expanded DAGs; selection will use validation, not held-out test.
