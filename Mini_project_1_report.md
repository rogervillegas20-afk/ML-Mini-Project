# Predicting driving risk on roads

TPM034A Machine Learning for Socio-technical Systems, Mini-project \#1

Group members: \[add names\]

> *Working draft. Tasks 1 and 2 are written up with the two chosen targets. For Task 3 the method is set out, but the models have not been run on the full data, so there are no results yet. Quoted blocks mark what the group still has to decide or write.*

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

- **At least 10%.** This ignores very brief blips, such as another car cutting in, while keeping enough risky minutes. The value is our judgement, so we will rerun the final model with “any time” and 25%.

- **Next minute.** This leaves time to warn, and lets current driving be a fair input. We will also report performance on minutes that are safe now, which shows whether the model can see risk starting (onset).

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

| **Step**            | **What we did**                                                                                                        | **Why**                                                                                                  |
|---------------------|------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| Integrity           | Parsed timestamps, sorted by trip and minute, checked keys and 60 s spacing.                                           | No duplicates or gaps within trips were found.                                                           |
| Vehicle class       | Dropped.                                                                                                               | Every row is “Car”.                                                                                      |
| Blank map levels    | Set to 0 when another level of the same family is filled.                                                              | Filled shares always sum to 1. Fully blank families stay missing.                                        |
| Missing codes       | Replaced 7,328 values of 9999 and 26 cells that Excel had turned into the date 17 May 1927.                            | Both encode “no answer”.                                                                                 |
| Text                | Trimmed spaces and made gender capitalisation consistent.                                                              | One entry read “female”.                                                                                 |
| Unused columns      | Dropped 63 empty and 2 constant questionnaire columns.                                                                 | They carry no information.                                                                               |
| Identifiers         | Dropped chassis number (VIN) and participant code.                                                                     | Not needed for prediction; data minimisation.                                                            |
| Merge               | Left join of questionnaire onto driving minutes by driver ID.                                                          | Keeps every minute. One driver (40 minutes) has no questionnaire; 3 questionnaires have no driving data. |
| Speed               | GPS speed, with Mobileye speed where GPS is missing.                                                                   | Needed for the 15 km/h rule; the two correlate at 0.98.                                                  |
| Targets             | Label taken from the next minute of the same trip; a trip’s final minute has no next one.                              | See 1.3.                                                                                                 |
| Missing inputs      | For logistic regression, gaps are filled with the median and marked. The random forest and EBM handle gaps themselves. | The filling is learned from training drivers only. Columns with too little data are dropped (2.3).       |
| Excluded predictors | Trip end time, IDs, start time, harsh events and raw Mobileye headway.                                                 | End time leaks the future; IDs allow memorising; the last two are unreliable.                            |

### 2.2 Problems found

- **Harsh events.** The three shares sum to 1 in every minute with data and, after they first appear in a trip, never disappear. They seem to record the type of the latest event, carried forward. This is our inference. They are not used until explained.

- **Mobileye headway.** 47% of its non-missing values are exactly 99999, apparently “no vehicle ahead”, and averages blend that code with real headways. The raw column is not used.

- **Headway level −1.** The data description calls it safe headway, but minutes spent wholly at this level show the no-vehicle code 98% of the time.

- **Last minute of a trip.** It is partial (median 28 s). The two speed sensors differ by more than 10 km/h in 65% of these rows, against 4% elsewhere.

- **Standstill.** When both sensors read under 1 km/h, 16% of minutes still record danger-level speeding.

- **Sparse signals.** Fatigue is filled in 6% of rows, lane departure in about 12%, drowsiness in 26% (almost always one value) and heart-beat interval in 29%. Six questionnaire rows lack age and experience.

- **Short observation period.** No driver spans more than 41 days, although the trial ran 18 weeks in four phases (Song et al., 2026). The files have no phase column. If this is the 6-week final phase, drivers were receiving warnings and feedback, which would change what “normal” behaviour means.

### 2.3 Inputs for the models

Each input is measured in the current minute or earlier, or is a fixed detail of the driver. There are 20 of them.

| **Group**    | **Inputs**                                                                                                                                                                                                                                                                                                                     |
|--------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Driving (15) | Speed; seconds into the trip; share of the minute with a vehicle ahead; headway at level 1 and at risk (levels 2 and 3); speeding at level 1 and at risk; overtaking (levels 1 and 2); time of day; wipers; high beam; forward collision warnings; pedestrian collision warnings; pedestrian danger zone; heart-beat interval. |
| Driver (5)   | Age; years driving; weekly distance; accident in the last three years; past traffic offence.                                                                                                                                                                                                                                   |

They were chosen and built as follows.

| **Choice**                                                                                                                     | **Why**                                                                                                                           |
|--------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------|
| Keep one of the three speed columns.                                                                                           | Related inputs split the credit between them, which makes effects harder to read.                                                 |
| Merge levels 2 and 3 into one share at risk; keep level 1; leave out level 0. Level −1 becomes the share with a vehicle ahead. | The level shares add up to 1, so keeping all of them repeats information.                                                         |
| Drop fatigue and lane departure.                                                                                               | Over 80% missing.                                                                                                                 |
| Keep heart-beat interval and overtaking.                                                                                       | Over half missing, but both models can work with gaps.                                                                            |
| Drop drowsiness.                                                                                                               | Mostly missing and only two values.                                                                                               |
| Add age, years driving, weekly distance, accident in the last three years and past traffic offence.                            | They could plausibly matter. All 342 questionnaire columns for about 50 drivers would invite a model that recognises individuals. |
| Leave gender out.                                                                                                              | So that warnings do not depend directly on gender. It can still be used to check fairness.                                        |

## 3. Modelling process and iteration

### 3.1 Setup

We compare two models, a **random forest** and an **Explainable Boosting Machine (EBM)**, both used in the course lab sessions. Both targets get the same method.

- **Unseen drivers.** We keep about 1 in 5 drivers aside as a test set, drawn at random once and used for both targets. That is 10 of the 51 drivers (9 for headway, as one of them has no headway minutes) and 16 to 17% of the minutes. The share of risky minutes is close to that of the training drivers (headway 28% against 27%, speeding 27% against 24%). A random split of minutes would put the same driver on both sides, and scores would look too good.

- **Tuning.** Settings are chosen by 3-fold cross-validation on the training drivers, each fold holding out different drivers. The alert threshold (the one with the highest F1) and the choice of model also come from these folds. The test drivers are only used to report scores.

- **Scores.** The main score is **PR-AUC**, which suits a risky class of about one minute in four. We also report precision, recall, Matthews correlation and confusion matrices, both for all minutes and for minutes that are safe now.

Both models use the same 20 inputs, listed in 2.3.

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

| **Step**                                 | **Question**                                         | **Result and what we did next** |
|------------------------------------------|------------------------------------------------------|---------------------------------|
| Reference points                         | How hard is the task before any machine learning?    | To fill                         |
| Random forest: default, then grid search | Does limiting the size of the trees help?            | To fill                         |
| EBM: without pairs, then with 10         | Do combinations of two inputs add anything?          | To fill                         |
| Without driver details                   | Do the questionnaire answers help on unseen drivers? | To fill                         |
| Label threshold: any time, 10%, 25%      | Do the results depend on our definition of risky?    | To fill                         |
| Without the last minute of each trip     | Does the partial minute distort the scores?          | To fill                         |

The test set holds only about 10 drivers, so the scores depend on who they are, and small differences between models mean little.

### 3.5 Results and final choice

> *To write after the notebook has been run: comparison of all models for both targets, the model chosen by the rule in 3.3, and why.*

## 4. Important features and their effects

> *Not started. Waits for the final model.*

## 5. Strengths, limitations and societal impact

> *Not started. Data issues in 2.2 are candidates for limitations, but the task asks about the selected model.*

## 6. Mitigation proposal

> *Not started.*

## 7. Reflection

> *Not started. Assumptions made so far, to revisit: the 10% and 15 km/h cut-offs are judgement calls; blank levels mean zero; 99999 and level −1 mean no vehicle ahead; the levels in the files are correct enough to serve as labels.*

## References

Garefalakis, T., Michelaraki, E., Roussou, S., Katrakazas, C., Brijs, T., & Yannis, G. (2024). Predicting risky driving behavior with classification algorithms: Results from a large-scale field-trial and simulator experiment. *European Transport Research Review, 16*, Article 65. <https://doi.org/10.1186/s12544-024-00691-9>

Kalantari, A. H., Papadimitriou, E., Zgonnikov, A., & Afghari, A. P. (2025). *How much is too much? Adaptive, context-aware risk detection in naturalistic driving* (arXiv:2508.00888). arXiv. <https://arxiv.org/abs/2508.00888>

Song, Y., Brijs, K., Ruiter, R. A. C., Brijs, T., Adnan, M., Khattak, M. W., Shen, Y., Wets, G., & Ross, V. (2026). The effectiveness of real-time and post-trip interventions within the i-DREAMS naturalistic driving project: A cross-national analysis. *Accident Analysis & Prevention, 225*, Article 108307. <https://doi.org/10.1016/j.aap.2025.108307>

SWOV Institute for Road Safety Research. (n.d.). *Speed and speed management* \[Fact sheet\]. <https://swov.nl/en/fact-sheet/speed-and-speed-management>
