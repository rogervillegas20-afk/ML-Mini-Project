# Predicting driving risk on roads

TPM034A Machine Learning for Socio-technical Systems, Mini-project \#1

Group members: \[add names\]

> *Working draft. Tasks 1 to 3 are written up. Quoted blocks mark what the group still has to decide or write.*

## 1. Framing the problem

Crashes are rare and can only be studied after they happen, so the project needs a proactive indicator that can be measured while someone is driving. The data come with i-DREAMS variable names. That project describes driving with a **Safety Tolerance Zone** of three stages: normal driving, danger and avoidable accident (Song et al., 2026). The data files grade headway and speeding in levels, and the data description assigns levels 2 and 3 to the last two stages.

### 1.1 What the literature offers

- **Adaptive i-DREAMS thresholds.** In the in-vehicle warnings, the headway thresholds move with task complexity and coping capacity (first threshold 1.0 to 2.2 s, second 0.6 to 1.2 s). Speeding thresholds are 3.25 to 10% and 4.75 to 15% above the limit (Song et al., 2026).

- **Fixed headway cut-offs.** Another study treats more than 2 s as normal, 1.4 to 2 s as dangerous and under 1.4 s as avoidable accident (Garefalakis et al., 2024).

- **Short rolling windows.** Kalantari et al. (2025) label Belgian i-DREAMS data in 5 s windows, with headway, speed weighting and harsh events above 0.31 g. Our files are aggregated to 60 s, so that method cannot be copied directly.

The files do not state which thresholds produced their levels. We therefore define risk by the levels themselves and do not claim any value in seconds, or in percentage above the limit, as our own.

### 1.2 Candidate definitions on our data

Each row is one possible label for a minute. To compare them like with like, we kept pairs where both this minute and the next are at 15 km/h or more, without requiring a vehicle ahead. The rows we model (1.3) are selected slightly differently. “Next minute risky” shows how often risk follows a risky minute and a safe one. The last column shows how much drivers differ (10th to 90th percentile of each driver’s share of risky minutes).

| **Signal**          | **Minimum share of minute** | **Risky minutes** | **Next minute risky: after risky / after safe** | **Spread across drivers** |
|---------------------|-----------------------------|-------------------|-------------------------------------------------|---------------------------|
| headway             | any time                    | 34%               | 65% / 20%                                       | 14% to 56%                |
| speeding            | any time                    | 31%               | 69% / 15%                                       | 16% to 50%                |
| headway or speeding | any time                    | 54%               | 76% / 31%                                       | 30% to 75%                |
| headway             | \>= 10% (6 s)               | 22%               | 58% / 13%                                       | 4% to 39%                 |
| speeding            | \>= 10% (6 s)               | 24%               | 65% / 13%                                       | 10% to 43%                |
| headway or speeding | \>= 10% (6 s)               | 40%               | 70% / 23%                                       | 18% to 65%                |
| headway             | \>= 25% (15 s)              | 12%               | 51% / 8%                                        | 1% to 25%                 |
| speeding            | \>= 25% (15 s)              | 17%               | 59% / 9%                                        | 6% to 32%                 |
| headway or speeding | \>= 25% (15 s)              | 27%               | 63% / 15%                                       | 9% to 50%                 |

![Figure 1. A stricter time threshold quickly makes the positive class rarer.](fig1_threshold.png)

*Figure 1. A stricter time threshold quickly makes the positive class rarer.*

![Figure 2. Share of minutes with any level 2 or 3 time, by mean speed (all minutes with a speed reading).](fig2_speed.png)

*Figure 2. Share of minutes with any level 2 or 3 time, by mean speed (all minutes with a speed reading).*

Two patterns matter for the choice. Risk is persistent, so a next-minute model must beat the simple rule “same as now”. Flags also vary strongly with speed, so a model may partly learn road type instead of driving behaviour.

### 1.3 Our definition

At the end of each eligible minute we predict whether, **in the next minute**, the driver spends **at least 10% of the time (6 s)** at level 2 or 3. We do this for two separate targets: **headway** (following too closely) and **speeding**.

### 1.4 Why

- **Two targets, not one.** At 15 km/h or more, 16% of minutes are risky for headway only, 18% for speeding only and 6% for both. The two flags are almost uncorrelated (0.04), and they occur under different conditions (table below). A combined label would hide this.

- **Safety relevance.** Short headway leaves little time to brake and bears on rear-end crashes. For speed, the SWOV Institute for Road Safety Research (SWOV, n.d.) assumes that almost one third of fatal crashes involve speeding or unsuitable speed, and speeding also applies on an empty road.

- **At least 10%.** This ignores very brief blips, such as another car cutting in, while keeping enough risky minutes. The value is our judgement, so we also ran the model with “any time” and 25% (see 3.4).

- **Next minute.** This leaves time to warn, and lets current driving be a fair input. We also report performance on minutes that are safe now, which shows whether the model can see risk starting (onset).

- **Which minutes.** Speed of at least 15 km/h, and for headway a vehicle ahead. Both are judged on the current minute only, because a live system cannot see the next one.

| **Share of risky minutes** | **Headway (vehicle ahead)** | **Speeding** |
|----------------------------|-----------------------------|--------------|
| time of day: day           | 28%                         | 23%          |
| time of day: night         | 29%                         | 32%          |
| wipers: off                | 27%                         | 24%          |
| wipers: on                 | 33%                         | 25%          |

These are raw comparisons, not causal effects. Drivers differ in how often they drive at night or in rain, and there are relatively few wet minutes.

### 1.5 What the models start from

|                                                                 | **Headway** | **Speeding** |
|-----------------------------------------------------------------|-------------|--------------|
| Minute pairs                                                    | 40,233      | 51,192       |
| Drivers                                                         | 50          | 51           |
| Next minute risky                                               | 27%         | 24%          |
| “Same as now”: share of its warnings that are right (precision) | 58%         | 65%          |
| “Same as now”: share of risky minutes it catches (recall)       | 60%         | 64%          |
| Onsets among minutes that are safe now                          | 4,307 (15%) | 4,497 (12%)  |

A useful model has to beat “same as now”, which by construction never catches an onset. These figures use all drivers. Section 3 scores every model, including “same as now”, on the test drivers only, so its numbers will differ.

### 1.6 What this definition misses

- The headway target says nothing about risk on an empty road, and neither target covers harsh manoeuvres or distraction.

- Speeding depends on the system knowing the limit. In the questionnaire, at least 12 participants wrote that the displayed limit or speed warnings were sometimes wrong.

- The files do not say which thresholds produced the levels. If they adapt to conditions, as the in-vehicle warnings did, some feature effects may reflect how the label was built.

## 2. Data preparation decision log

The driving file has **68,546 one-minute rows** from 51 drivers, 4,045 trips and 46 vehicles, dated September 2021 to July 2022. The questionnaire has 53 rows and 410 columns. The ten busiest drivers supply 37% of all minutes.

### 2.1 Steps taken

| **Step**            | **What we did**                                                                                                        | **Why**                                                                                                      |
|---------------------|------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|
| Integrity           | Parsed timestamps, sorted by trip and minute, checked keys and 60 s spacing.                                           | No duplicates or gaps within trips were found.                                                               |
| Vehicle class       | Dropped.                                                                                                               | Every row is “Car”.                                                                                          |
| Blank map levels    | Set to 0 when another level of the same family is filled.                                                              | Filled shares always sum to 1. Fully blank families stay missing.                                            |
| Missing codes       | Replaced 7,328 values of 9999 and 26 cells that Excel had turned into the date 17 May 1927.                            | Both encode “no answer”.                                                                                     |
| Text                | Trimmed spaces and made gender capitalisation consistent.                                                              | One entry read “female”.                                                                                     |
| Unused columns      | Dropped 63 empty and 2 constant questionnaire columns.                                                                 | They carry no information.                                                                                   |
| Identifiers         | Dropped chassis number (VIN) and participant code.                                                                     | Not needed for prediction, and we keep as little personal data as we can.                                    |
| Merge               | Left join of questionnaire onto driving minutes by driver ID.                                                          | Keeps every minute. One driver (40 minutes) has no questionnaire, and 3 questionnaires have no driving data. |
| Speed               | GPS speed, with Mobileye speed where GPS is missing.                                                                   | Needed for the 15 km/h rule. The two correlate at 0.98.                                                      |
| Targets             | Label taken from the next minute of the same trip. A trip’s final minute has no next one.                              | See 1.3.                                                                                                     |
| History             | Added inputs built from the current and earlier minutes of the same trip.                                              | Added after the first results (see 2.3 and 3.4).                                                             |
| Missing inputs      | For logistic regression, gaps are filled with the median and marked. The random forest and EBM handle gaps themselves. | The filling is learned from training drivers only. Columns with too little data are dropped (2.3).           |
| Excluded predictors | Trip end time, IDs, start time, harsh events and raw Mobileye headway.                                                 | End time leaks the future, IDs allow memorising, and the last two are unreliable.                            |

### 2.2 Problems found

- **Harsh events.** The three shares sum to 1 in every minute with data and, after they first appear in a trip, never disappear. They seem to record the type of the latest event, carried forward. This is our inference. They are not used until explained.

- **Mobileye headway.** 47% of its non-missing values are exactly 99999, apparently “no vehicle ahead”, and averages blend that code with real headways. The raw column is not used.

- **Headway level −1.** The data description calls it safe headway, but minutes spent wholly at this level show the no-vehicle code 98% of the time.

- **Last minute of a trip.** It is partial (median 28 s). The two speed sensors differ by more than 10 km/h in 65% of these rows, against 4% elsewhere.

- **Standstill.** When both sensors read under 1 km/h, 16% of minutes still record danger-level speeding.

- **Sparse signals.** Fatigue is filled in 6% of rows, lane departure in about 12%, drowsiness in 26% (almost always one value) and heart-beat interval in 29%. Six questionnaire rows lack age and experience.

- **Short observation period.** No driver spans more than 41 days, although the trial ran 18 weeks in four phases (Song et al., 2026). The files have no phase column. If this is the 6-week final phase, drivers were receiving warnings and feedback, which would change what “normal” behaviour means.

### 2.3 Inputs for the models

Each input is measured in the current minute or earlier, or is a fixed detail of the driver. We started with 20. In the final model, the 5 driver details are left out and 9 history inputs are added (see 3.4).

| **Group**    | **Inputs**                                                                                                                                                                                                                                                                                                                        |
|--------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Driving (15) | Speed, seconds into the trip, share of the minute with a vehicle ahead, headway at level 1 and at risk (levels 2 and 3), speeding at level 1 and at risk, overtaking (levels 1 and 2), time of day, wipers, high beam, forward collision warnings, pedestrian collision warnings, pedestrian danger zone and heart-beat interval. |
| Driver (5)   | Age, years driving, weekly distance, accident in the last three years and past traffic offence.                                                                                                                                                                                                                                   |
| History (9)  | For headway and for speeding: the share at risk 1 and 2 minutes ago, the average share at risk so far in the trip, and the number of risky minutes in a row up to now. Also the change in speed since the previous minute. Early in a trip some of these are empty, which both models can handle.                                 |

They were chosen and built as follows.

| **Choice**                                                                                                                        | **Why**                                                                                                                           |
|-----------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------|
| Keep one of the three speed columns.                                                                                              | Related inputs split the credit between them, which makes effects harder to read.                                                 |
| Merge levels 2 and 3 into one share at risk, keep level 1 and leave out level 0. Level −1 becomes the share with a vehicle ahead. | The level shares add up to 1, so keeping all of them repeats information.                                                         |
| Drop fatigue and lane departure.                                                                                                  | Over 80% missing.                                                                                                                 |
| Keep heart-beat interval and overtaking.                                                                                          | Over half missing, but both models can work with gaps.                                                                            |
| Drop drowsiness.                                                                                                                  | Mostly missing and only two values.                                                                                               |
| Add age, years driving, weekly distance, accident in the last three years and past traffic offence.                               | They could plausibly matter. All 342 questionnaire columns for about 50 drivers would invite a model that recognises individuals. |
| Leave gender out.                                                                                                                 | So that warnings do not depend directly on gender. It can still be used to check fairness.                                        |

**Why history.** Several risky minutes in a row could say more than one. A simple count over all drivers, with no model involved, supports this: the longer the risk has lasted, the more likely the next minute is risky too. This says that the behaviour tends to continue, not that a crash is more likely.

| **Risky minutes in a row up to now** | **Next minute risky: headway** | **Next minute risky: speeding** |
|--------------------------------------|--------------------------------|---------------------------------|
| 0                                    | 15%                            | 12%                             |
| 1                                    | 49%                            | 60%                             |
| 2                                    | 57%                            | 59%                             |
| 3                                    | 66%                            | 66%                             |
| 4                                    | 69%                            | 73%                             |
| 5 or more                            | 76%                            | 84%                             |

## 3. Modelling process and iteration

### 3.1 Setup

We compare two models, a **random forest** and an **Explainable Boosting Machine (EBM)**, both used in the course lab sessions. Both targets get the same method.

- **Unseen drivers.** We keep about 1 in 5 drivers aside as a test set, drawn at random once and used for both targets. That is 10 of the 51 drivers (9 for headway, as one of them has no headway minutes) and 16 to 17% of the minutes. The share of risky minutes is close to that of the training drivers (headway 28% against 27%, speeding 27% against 24%). A random split of minutes would put the same driver on both sides, and scores would look too good.

- **Tuning.** Settings are chosen by 3-fold cross-validation on the training drivers, each fold holding out different drivers. The alert threshold (the one with the highest F1) and the choice of model also come from these folds. The test drivers are only used to report scores.

- **Scores.** The main score is **PR-AUC**, which suits a risky class of about one minute in four. Guessing scores about the share of risky minutes (roughly 0.27 here) and a perfect model scores 1. For the warnings we also look at how many risky minutes are caught, and how often risk is caught before it starts (an onset).

Both models first used the same 20 inputs (driving and driver details in 2.3). The history inputs were added later (step 9 in 3.4).

### 3.2 Reference points and models

| **Model**           | **Why it is included**                                                                | **Settings tried**                                                            |
|---------------------|---------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| Same as now         | Warns if this minute is risky. The bar to beat.                                       | None                                                                          |
| Current share       | Ranks minutes by this minute’s share at level 2 or 3. Shows what one number achieves. | None                                                                          |
| Logistic regression | The simplest learned model.                                                           | Default, with gaps filled and inputs scaled                                   |
| Random forest       | Can capture curved effects and combinations of inputs.                                | 100 trees. Default, then depth 5, 10 or 20 and at most 50, 200 or 1000 leaves |
| EBM                 | One readable curve per input, optionally with pairs of inputs.                        | Without pairs, then with 10                                                   |

### 3.3 Rule for the final model

Set before seeing any full-data result: we choose the **EBM**, unless the random forest’s cross-validation PR-AUC on the training drivers is at least **0.02 higher for both targets**. The EBM can be read directly, so a black box has to earn its place. The value 0.02 is our judgement.

### 3.4 Iteration log

Scores are PR-AUC. **CV** means cross-validation on the training drivers, and we base decisions on it.

| **Step**                                                          | **Question**                                             | **Result and what we did next**                                                                                                                                                                                                                                        |
|-------------------------------------------------------------------|----------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1\. Reference points                                              | How hard is the task without machine learning models?    | Using only the current share already scores 0.53 (headway) and 0.64 (speeding) on test drivers. Our models should beat this, not only “same as now”.                                                                                                                   |
| 2\. Random forest: default, then grid search                      | Does limiting the size of the trees help?                | Yes, a little. CV rises from 0.55 to 0.58 (headway) and from 0.62 to 0.64 (speeding). The search chose depth 10 and 200 leaves for both.                                                                                                                               |
| 3\. EBM: without pairs, then with 10                              | Do combinations of two inputs add anything?              | Very little, as CV rises by less than 0.01 with all inputs. We return to this in step 5.                                                                                                                                                                               |
| 4\. Without driver details                                        | Do the questionnaire answers help on unseen drivers?     | No, they hurt. Without them CV rises for the EBM with 10 pairs (0.54 to 0.61 for headway, 0.64 to 0.66 for speeding) and for the forest (0.58 to 0.61, and 0.642 to 0.649). We left them out.                                                                          |
| 5\. Forest against EBM without pairs, both without driver details | Is the EBM still good enough, and does it need pairs?    | The forest leads in CV by 0.015 (headway) and 0.001 (speeding). The pairs add 0.015 and 0.008. All are below 0.02, so we chose the EBM without pairs.                                                                                                                  |
| 6\. Label threshold: any time, 10%, 25%                           | Do the results depend on our definition of risky?        | Test scores fall as the label gets stricter (headway 0.67, 0.45, 0.31 and speeding 0.73, 0.68, 0.60) because risky minutes get rarer. Compared with guessing they improve, and speeding stays easier to predict. We kept 10%.                                          |
| 7\. Without the last minute of each trip                          | Does the partial minute distort the scores?              | Not much. Test scores go from 0.452 to 0.448 (headway) and from 0.684 to 0.660 (speeding). We kept these minutes.                                                                                                                                                      |
| 8\. Same number of warnings as “same as now”                      | Is the model so far a better alarm than the simple rule? | No. It caught 77 fewer risky headway minutes and 4 fewer for speeding. This led us to step 9.                                                                                                                                                                          |
| 9\. Add history inputs                                            | Does behaviour in earlier minutes help?                  | Partly. CV rises for the EBM from 0.597 to 0.628 (headway) and from 0.648 to 0.659 (speeding), and for the forest too. Beforehand we asked for a rise of 0.02 and more catches than “same as now”. Each target passes only one of the two. We kept the history inputs. |

Steps 6 and 7 were run on the EBM with 10 pairs and driver details. The test set holds only about 10 drivers, so small differences between models mean little.

### 3.5 Results and final choice

PR-AUC of every version we ran. Higher is better.

| **Model**                                    | **Headway CV** | **Headway test** | **Speeding CV** | **Speeding test** |
|----------------------------------------------|----------------|------------------|-----------------|-------------------|
| Guessing (share of risky minutes)            | 0.267          | 0.278            | 0.241           | 0.266             |
| Same as now                                  | 0.456          | 0.443            | 0.494           | 0.545             |
| Current share                                | 0.583          | 0.531            | 0.597           | 0.640             |
| Logistic regression                          | 0.561          | 0.476            | 0.623           | 0.664             |
| Random forest, default                       | 0.547          | 0.550            | 0.620           | 0.673             |
| Random forest, tuned                         | 0.582          | 0.573            | 0.642           | 0.684             |
| EBM, without pairs                           | 0.537          | 0.438            | 0.640           | 0.677             |
| EBM, with 10 pairs                           | 0.541          | 0.452            | 0.644           | 0.684             |
| EBM, with 10 pairs, no driver details        | 0.612          | 0.544            | 0.656           | 0.689             |
| Random forest, tuned, no driver details      | 0.612          | 0.579            | 0.649           | 0.689             |
| EBM, without pairs, no driver details        | 0.597          | 0.534            | 0.648           | 0.680             |
| Random forest, tuned, with history           | 0.641          | 0.594            | 0.672           | 0.717             |
| **EBM, without pairs, with history (final)** | **0.628**      | **0.550**        | **0.659**       | **0.701**         |

The two “with history” rows also leave out the driver details.

**What the rule picks.** With the history inputs, the forest is ahead of the EBM by 0.013 on both targets (0.641 against 0.628 for headway, 0.672 against 0.659 for speeding). The rule asks for at least 0.02, so we keep the EBM. The answer was the same without history and with all 20 inputs.

**What we changed.** We made three changes after seeing results. We left out the driver details, because CV scores rose without them. Our likely explanation, which we have not tested, is that these details almost identify each training driver, so the model learns habits that do not carry over to new drivers. We dropped the pairs, which added less than 0.02 in CV. We then added the history inputs, after seeing that the model was no better alarm than “same as now” on test drivers. This means the test drivers are a less fresh check than before. We did not try pairs on the history inputs.

**Final model.** An EBM without pairs on 24 inputs: the 15 driving inputs and the 9 history inputs. Each input has its own curve, and the model adds these up to get the risk, which makes it easy to explain.

**What we give up.** The forest does better on the test drivers, mainly for headway (PR-AUC 0.594 against 0.550). We still keep the EBM. We pick models using the training drivers, and picking the model that does best on the test drivers would make their scores look better than they really are.

**How good it is.** Only moderately good. It is well above guessing (0.55 against 0.28 for headway, 0.70 against 0.27 for speeding). It is also somewhat above the current share (0.550 against 0.531 for headway, 0.701 against 0.640 for speeding).

**Is it a better alarm than “same as now”?** “Same as now” warns whenever the driver is risky right now. To compare fairly, we let each model give exactly as many warnings, on the minutes it finds riskiest, and count how many risky minutes are caught.

| **Test drivers**                  | **Headway** | **Speeding** |
|-----------------------------------|-------------|--------------|
| Warnings given by each            | 1,917       | 2,273        |
| Risky minutes in total            | 1,827       | 2,282        |
| Caught by “same as now”           | 1,073       | 1,543        |
| Caught by our final EBM           | 1,019       | 1,553        |
| Caught by the forest with history | 1,087       | 1,542        |

Hardly. Our model catches 54 fewer risky minutes for headway and 10 more for speeding. Risky driving tends to continue from one minute to the next, so what the driver does now is already a very strong clue.

**What the model adds.** It gives every minute a level of risk, so the alarm can be made more or less sensitive, which a yes or no rule cannot do. It can also warn while the driver is still safe. With its normal alert setting it caught 22% of new headway risks and 8% of new speeding risks. History roughly doubled these (from 11% and 3%), but only 35% and 34% of the warnings were right. Warning before risk starts remains the weak point.

## 4. Important features and their effects

> *Not started. Waits for the final model.*

## 5. Strengths, limitations and societal impact

> *Not started. Data issues in 2.2 are candidates for limitations, but the task asks about the selected model.*

## 6. Mitigation proposal

> *Not started.*

## 7. Reflection

> *Not started. Assumptions made so far, to revisit: the 10% and 15 km/h cut-offs are judgement calls, blank levels mean zero, 99999 and level −1 mean no vehicle ahead, and the levels in the files are correct enough to serve as labels.*

## References

Garefalakis, T., Michelaraki, E., Roussou, S., Katrakazas, C., Brijs, T., & Yannis, G. (2024). Predicting risky driving behavior with classification algorithms: Results from a large-scale field-trial and simulator experiment. *European Transport Research Review, 16*, Article 65. <https://doi.org/10.1186/s12544-024-00691-9>

Kalantari, A. H., Papadimitriou, E., Zgonnikov, A., & Afghari, A. P. (2025). *How much is too much? Adaptive, context-aware risk detection in naturalistic driving* (arXiv:2508.00888). arXiv. <https://arxiv.org/abs/2508.00888>

Song, Y., Brijs, K., Ruiter, R. A. C., Brijs, T., Adnan, M., Khattak, M. W., Shen, Y., Wets, G., & Ross, V. (2026). The effectiveness of real-time and post-trip interventions within the i-DREAMS naturalistic driving project: A cross-national analysis. *Accident Analysis & Prevention, 225*, Article 108307. <https://doi.org/10.1016/j.aap.2025.108307>

SWOV Institute for Road Safety Research. (n.d.). *Speed and speed management* \[Fact sheet\]. <https://swov.nl/en/fact-sheet/speed-and-speed-management>
