# FlyNet - Mania | Assumptions and stop rules

**Proposed before implementation.** No training results yet. This is a bounded first study of one virtual key, with the full [project rules](../AGENTS.md) intact. The choices below constrain what we can claim about the [proposed model](PIPELINE.md). All numerical budgets and acceptance thresholds here are engineering choices, open to revision before data collection. None are measured fly constants.

## Why the previous result matters

Spacefly's [controllability check](https://github.com/cknisaac/spacefly/blob/ea-mvp-engineering-assumption-fly-learner/docs/B3_CANDIDATE1_CONTROLLABILITY.md) found a silent output neuron. Its [synthetic audit](https://github.com/cknisaac/spacefly/blob/ea-mvp-engineering-assumption-fly-learner/docs/SYNTHETIC_M2_ROOT_CAUSE.md) found an earlier unscored press on 233 of 236 GOOD+ notes. Its [fixed-speed check](https://github.com/cknisaac/spacefly/blob/ea-mvp-engineering-assumption-fly-learner/docs/EA_MVP_ROADMAP.md) reported 40/40 for both normal and shuffled teaching in all three completed seeds. These are three distinct questions. Can the plastic weights affect action? Was the first action accurate? Did the action's own consequence matter?

As a simple illustration, if every trial activates the same vector x and the update is additive, the final change is proportional to x times the sum of rewards. Permuting rewards changes nothing. This is an illustration of a weak control on repeated identical trials, not a derivation of Spacefly's dynamics. Use conflicting cues, reversed consequences and independent streams to test credit assignment.

## Six decisions we cannot avoid

We must choose an observation model, a representation and its dynamics, a way to act, an incentive, and a way to assign past actions credit. The need to fill the visual projection gap is specific to combining FlyVis with the selected mushroom body. Other architectures would carry different assumptions. Each row separates an external biological check from an engineering test. A working simulation alone cannot validate a biological parameter.

### 1. What reaches the eye, and when?

**Assume** a stationary viewpoint, angular size, contrast, display cadence and causal sensory history. Start with a fixed grayscale field, single FlyVis checkpoint and 200 Hz display. Record actual geometry and checkpoint before calibration.

**Check** independent bright and dark moving edges in four directions, flashes, blanks and a swept spot. Verify the measured [T4 ON and T5 OFF preference and direction selectivity](https://www.nature.com/articles/nature12320) at the population level. For each direction group require a positive mean preferred-minus-opposite response for the appropriate polarity and a positive preferred-minus-other polarity response in the preferred direction. Verify receptor orientation with known endpoints. Replay identical frames whole and chunked. Compare 5 and 2.5 ms integration at the same physical times with the same display. Require the same preference signs and no more than one display frame difference in peak time on non-flat flash responses.

**Stop** if polarity, geometry, causality or numerical stability fails. Check units, image axes and state carry once. Do not increase resolution or adjust the game to rescue a score. Matching these features supports limited motion fidelity only.

### 2. Which visual activity drives each mushroom body input?

**Assume** a mapping across different reference systems. [Visual projection anatomy](https://www.nature.com/articles/s41467-024-49616-z) constrains connectivity and field estimates. It leaves channel mixtures, field shapes and their registration to FlyVis uncertain. The [table audit](check_visual_inputs.py) found possible routes to 142/147 cells before accounting for monitor overlap. No functional coverage has yet been measured.

**Check** a fixed coordinate transform against landmarks independent of game graphics. Sweep held-out spots across the image, measure field centers relative to the expected footprint, and log mirrored, missing, clipped and unresponsive fields separately. Require correct axes and peak within one modeled field radius or one receptor spacing, whichever is larger, for isolated, fully visible test fields under a direct synthetic input. This tests the implementation of assumed geometry. For actual FlyVis input, measure response coverage and propagate the missingness mask. Compare the original mapping to one degree-preserving shuffled wiring and a separately labelled sparse random projection.

**Stop** the anatomical claim if the transform lacks identifiable landmarks or changes handedness. If mapping can only be hypothesized, report a synthetic projection with measured downstream connectivity. Never select a transform by game performance.

### 3. How do contacts become activity and memory of recent motion?

**Assume** input gains, signs, temporal filters and inhibition. Start with the normalized square-root contact model in the pipeline. A rate approximation avoids claiming measured firing thresholds, membrane constants or spikes. [Visual KC responses](https://pubmed.ncbi.nlm.nih.gov/27083044/) justify testing this route. They do not establish the model's millisecond resolution.

**Check** at eye, optic lobe, projection and KC outputs. Use 200 balanced pairs of non-game trajectories with identical final frames but different preceding directions or speeds, and a separate set with different nearby positions. Split by whole trajectory, keeping both members together. Train a fixed linear probe on 100 pairs per comparison and test on the other 100. Use only the causal state available to the action readout, including exactly its existing temporal filters. Never feed predictions or probe weights into the learner. Require at least 70% balanced accuracy on held-out position and direction for the initial moving-stimulus study. Report speed discrimination separately as a transfer risk. Record where information first drops, blank activity, saturation and the response to silencing each route.

**Stop** if the readout cannot access the information under the chosen test. One comparison with binary contact gains is allowed. A failed linear probe limits this readout and test. It cannot prove information is absent from the brain. Do not tune the reward system to fix lost sensory information.

### 4. What constitutes a tap, and how can the fly discover it?

**Assume** one observable action, spontaneous exploration, a delay, closure duration and recovery. Keyboard mechanics have no direct biological reference here. Start with 20/10/40 ms respectively and a baseline of one expected command per second of available decision time. At step Δt seconds use p = 1 − exp(−Δt) at zero net drive. Include every generated command in the log.

**Check** deterministic command pulses for exact actuator timing and recovery. For nonzero neutral KC activity, intervene symmetrically on the two plastic output populations within their allowed ranges. Require tap probability to rise and fall around baseline, and verify that a common stream of random draws produces different actual presses. Test zero weights and disconnected input. Compare 10 and 40 ms motor delay without retraining on the same evaluation streams and disclose sensitivity. A fixed delay can be anticipated from motion. Do not equate a 20 ms latency with a 20 ms lower bound on error.

**Stop** if the weights cannot alter actual behavior or the actuator generates autonomous retries. A motor command may never consult a chart, cue identity or score.

### 5. What is rewarding?

**Assume** a monotonic scalar conversion from OD9 outcomes to utility. The game fixes judgments. How a simulated animal values them is engineered. Start with the [proposed values](PIPELINE.md) and an effort cost of 0.01 per actual DOWN, even when unjudged. Keep the cost separate from game scores. Use zero cost as a declared sensitivity comparison. No early/late sign, target coordinate, note ID or clock enters the learner.

**Check** the same isolated chart with scripted test fixtures outside the agent. Compare accurate presses, uniformly late presses at +80 ms, silence, empty presses followed by accurate presses, and maximum-rate tapping. Require correct windows, perfect > +80 ms > silence, and with effort cost, perfect alone > redundant presses plus the same perfect outcomes. Report every unjudged press. Then compare live learning with graded feedback against a binary arm in which all successful judgments pay +1 and misses pay −1. Keep identical OD9 scoring for evaluation.

**Stop** the claim that graded feedback improved precision if binary feedback performs equally well or uncertainty remains. Improvement in hit rate alone supports acquisition only. If a repetitive tapping policy scores well, preserve the finding and use first-attempt accuracy to decide whether timing was learned. Do not keep reshaping rewards.

### 6. Which earlier decisions receive credit?

**Assume** a bounded online update sensitive to recent neural activity, the action taken and scalar outcome. [Dopamine timing experiments](https://pubmed.ncbi.nlm.nih.gov/31230716/) support temporal sensitivity in olfactory learning. They do not validate our action-dependent rule or its decay time. A decaying trace has no built-in knowledge of the correct action.

**Check** the update by hand for tap, wait, positive, negative, zero and plasticity-off conditions. Confirm sign, size, bounds and decay. A decision 20 ms before target is already 145 ms old at a timeout on the 1 ms scheduler. The fraction of that decision's original trace remaining for τ = 30, 100 or 300 ms is about 0.8%, 23% or 62%. Longer traces also credit unrelated actions. Test for both errors.

Use a separate diagnostic copy. Present two balanced, randomly ordered visual patterns at unpredictable times. Reward a tap for A and waiting for B, then reverse the associations without any visual change or reset. Use a fixed 300 ms response window. At its close pay +1 for a correct response and −1 otherwise, at the same time regardless of the action. Score only the first response and log extras. Repeat separately with 25 and 150 ms added after window close, keeping the next cue beyond feedback. This is an auxiliary task, never a substitute for OD9. Start the game from a fresh, untrained policy.

**Stop** if the preference cannot reverse at the shortest delay, or matched noncontingent feedback produces the same effect. Separate the credit rule from the sensory route with one diagnostic using two known distinct synthetic patterns at the KC input. If only that succeeds, investigate the visual interface within the existing budget. The diagnostic cannot count as fly learning from pixels.

## How we keep the investigation finite

1. **Before running anything**, store a versioned manifest with the primary parameters, data and model hashes, probe settings, splits, seed lists and code version. Fix the learning rate, weight bounds, input normalization and random mixtures before observing game scores. Recording starts at the untrained baseline for every branch, including diagnostic training. Preserve every run, replay it and check its score and event order. No checkpoint, statistics fitted to game trials or practice weights transfer from a diagnostic copy.
2. **Integrity tests precede interpretation.** Use the [pinned OD9 rules](PIPELINE.md#timing-reference). Test boundaries, timeout, duplicate inputs, action timing and recording. With identical pixels, feedback history and randomness, changing hidden chart metadata or future frames must leave all earlier decisions identical. A failed test invalidates the run. Repair only demonstrable implementation errors with a regression test. Preserve the invalid record.
3. **Calibration is finite.** Use three development seeds. One primary implementation and at most one targeted corrective revision per failed stage, capped at two revisions across the whole pilot. Each revision must name a failed prediction, a specific mechanism and a check that could refute it. No combinations of alternatives. Cap development at eight GPU-hours, including reruns, measured after setup. If time runs out report incomplete. A software fix cannot silently restart the budget.
4. **Diagnostic learning budget.** Per seed and condition, 200 trials per association then 200 reversed. Require at least 70% balanced correct decisions in each phase's last 50 trials, with equal cue counts in those blocks, and at least 15 percentage points over yoked feedback in both phases on two of three seeds at the shortest delay. Report longer-delay results as sensitivity. Failure at longer delays limits how we interpret misses. The primary τ is 100 ms. Test 30 and 300 ms separately on the diagnostic only, never pick a winner based on the game.
5. **One locked game study.** After a short throughput check, fix a maximum of 12 fresh paired seeds with 2,000 training notes per arm and seed. Evaluate separate copies before and after on identical hidden streams of 400 familiar-distribution and 400 transfer notes per seed. Keep the actual training policy plastic. Record checkpoints every 250 notes and save the complete intervening behavior. No early success stopping, seed extension, best-checkpoint selection or second attempt on the same holdout. If resources cannot cover this plan report a pilot with uncertainty. This replaces the earlier suggestion to keep adding seeds.

## Which comparison supports which claim?

| Question | Comparison and interpretation |
|---|---|
| Did the plastic weights matter? | Compare with plasticity disabled from the start, then restore initial weights in an evaluation copy with matched starting state. A gain that persists after restoration needs another explanation. |
| Did its own actions cause useful feedback? | Use a [yoked control](https://pubmed.ncbi.nlm.nih.gov/10753977/). In the diagnostic, keep the cue times and independently permute cue identities within each balanced block. Replay the donor's reward pulses. For the game, pair independent charts of equal duration and density and exchange their recorded reinforcement streams across seeds, preserving pulse values and times. Use each recipient's own chart for both normal and yoked training. Keep self-generated effort cost local. Verify that changing the recipient's actions cannot change donor pulses and that the schedules do not share a beat. Compare true scores in both arms. |
| Did it use the image? | Blank the screen on a matched evaluation copy, vary onset independently of speed, omit expected notes and move the stripe. Compare to a random policy matched for tap rate. A drop with blank input establishes dependence on visual input. A drop on stripe movement limits the location claim. |
| Did precision improve? | Compare graded and binary training under the same evaluation rule. Use first-press Great-or-better per scheduled note, counting a missing or unjudged first attempt as failure. Also report first-press Meh-or-better. On the same notes where both arms got a successful first attempt, compare median absolute error and signed error spread, reporting overlap. Require a decrease in paired absolute error as well as a Great-or-better gain before attributing finer timing to grading. If no common hits exist, that precision comparison is unavailable. |
| Did the anatomical wiring help? | Compare the matched shuffled wiring and random projection under identical training budgets. A tie leaves the added value of wiring unproven. A working synthetic comparator never replaces a failed anatomical result. |

Use isolated notes with disjoint time cells bounded by adjacent target midpoints for the primary audit. Include the leading and trailing blanks. Assign each DOWN exactly once, with ties going to the earlier target. Score the first against that cell's target, with any wrong-note judgment counted as failure. Count all later DOWNs as excess. Report empty presses, blank taps per second, misses and dense streams separately. Calculate game utility from all scheduled judgments before effort cost.

For each seed compute the change from baseline on the same evaluation set. Compare changes across paired arms. Use 10,000 paired bootstrap resamples of whole seeds and report 95% intervals and all seed values. For a positive timing result require both mean judgment utility per scheduled note and first-attempt Great-or-better rate to improve over baseline and the disabled, yoked and rate-matched controls, with lower interval bounds above zero. Require the upper interval bound on the increase in excess DOWNs per note versus baseline to be at most 0.02. Analyze graded versus binary and genuine versus shuffled wiring as separate contrasts. Treat intervals spanning zero as inconclusive, not equivalence. Report transfer independently. These are screening criteria for this model, not population estimates for animals.

**End the study with the narrowest supported finding.** Possible outcomes include an invalid instrument, a failed model assumption, an inconclusive comparison, acquired fixed-speed timing, or transfer to new conditions. A new mechanism after the cutoff is a separately documented experiment. No result warrants a claim that a live fly can or cannot play.

Defer whole-brain simulation, detailed ion channels, exact dopamine cell identities, physical limbs, extra neurons, four-lane routing and any performance enhancement. None is necessary to test one learned tap. Do not give the controller a countdown, privileged chart features, a supervised timing target, a target-centered sensor, a trial reset keyed to a hidden note, or a second chance triggered by an unjudged press.
