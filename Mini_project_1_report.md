# Predicting driving risk on roads

TPM034A Machine Learning for Socio-technical Systems, Mini-project \#1

Group members: \[add names\]

> *Working draft. Tasks 1 and 2 are written up with the two chosen targets; no model has been trained. Quoted blocks mark what the group still has to decide or write.*

## 1. Framing the problem

Crashes are rare and can only be studied after they happen, so the project needs a proactive indicator that can be measured while someone is driving. The data come with i-DREAMS variable names. That project describes driving with a **Safety Tolerance Zone** of three stages: normal driving, danger and avoidable accident. The data files grade headway and speeding in levels, and levels 2 and 3 correspond to the last two stages.

### 1.1 What the literature offers

- **Adaptive i-DREAMS thresholds.** In the in-vehicle warnings, the headway thresholds move with task complexity and coping capacity (first threshold 1.0 to 2.2 s, second 0.6 to 1.2 s). Speeding thresholds are 3.25 to 10% and 4.75 to 15% above the limit ([cross-national evaluation](https://documentserver.uhasselt.be/bitstream/1942/47846/1/The%20effectiveness%20of%20real-time%20and%20post-trip%20interventions%20within%20the%20i-DREAMS%20naturalistic%20driving%20project_%20A%20cross-national%20analysis.pdf)).

- **Fixed headway cut-offs.** Another study treats more than 2 s as normal, 1.4 to 2 s as dangerous and under 1.4 s as avoidable accident ([classification study](https://www.nrso.ntua.gr/geyannis/wp-content/uploads/geyannis-pc537.pdf)).

- **Short rolling windows.** Kalantari, Papadimitriou and Afghari label Belgian i-DREAMS data in 5 s windows, with headway, speed weighting and harsh events above 0.31 g ([arXiv 2508.00888](https://arxiv.org/pdf/2508.00888)). Our files are aggregated to 60 s, so that method cannot be copied directly.

The files do not state which thresholds produced their levels. We should ask before quoting numbers in seconds or percentages as our own definition.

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

- **Safety relevance.** Short headway leaves little time to brake and bears on rear-end crashes. For speed, [SWOV](https://swov.nl/en/fact-sheet/speed-and-speed-management) assumes that almost one third of fatal crashes involve speeding or unsuitable speed, and speeding also applies on an empty road.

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

A useful model has to beat “same as now”, which by construction never catches an onset.

### 1.6 What this definition misses

- The headway target says nothing about risk on an empty road, and neither target covers harsh manoeuvres or distraction.

- Speeding depends on the system knowing the limit. In the questionnaire, at least 12 participants wrote that the displayed limit or speed warnings were sometimes wrong.

- The files do not say which thresholds produced the levels. If they adapt to conditions, as the in-vehicle warnings did, some feature effects may reflect how the label was built.

## 2. Data preparation decision log

The driving file has **68,546 one-minute rows** from 51 drivers, 4,045 trips and 46 vehicles, dated September 2021 to July 2022. The questionnaire has 53 rows and 410 columns. The ten busiest drivers supply 37% of all minutes.

### 2.1 Steps taken

| **Step**            | **What we did**                                                                             | **Why**                                                                                                  |
|---------------------|---------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| Integrity           | Parsed timestamps, sorted by trip and minute, checked keys and 60 s spacing.                | No duplicates or gaps within trips were found.                                                           |
| Vehicle class       | Dropped.                                                                                    | Every row is “Car”.                                                                                      |
| Blank map levels    | Set to 0 when another level of the same family is filled.                                   | Filled shares always sum to 1. Fully blank families stay missing.                                        |
| Missing codes       | Replaced 7,328 values of 9999 and 26 cells that Excel had turned into the date 17 May 1927. | Both encode “no answer”.                                                                                 |
| Text                | Trimmed spaces and made gender capitalisation consistent.                                   | One entry read “female”.                                                                                 |
| Unused columns      | Dropped 63 empty and 2 constant questionnaire columns.                                      | They carry no information.                                                                               |
| Identifiers         | Dropped chassis number (VIN) and participant code.                                          | Not needed for prediction; data minimisation.                                                            |
| Merge               | Left join of questionnaire onto driving minutes by driver ID.                               | Keeps every minute. One driver (40 minutes) has no questionnaire; 3 questionnaires have no driving data. |
| Speed               | GPS speed, with Mobileye speed where GPS is missing.                                        | Needed for the 15 km/h rule; the two correlate at 0.98.                                                  |
| Targets             | Label taken from the next minute of the same trip; a trip’s final minute has no next one.   | See 1.3.                                                                                                 |
| Excluded predictors | Trip end time, IDs, start time, harsh events and raw Mobileye headway.                      | End time leaks the future; IDs allow memorising; the last two are unreliable.                            |

### 2.2 Problems found

- **Harsh events.** The three shares sum to 1 in every minute with data and, after they first appear in a trip, never disappear. They seem to record the type of the latest event, carried forward. This is our inference. They are not used until explained.

- **Mobileye headway.** 47% of its non-missing values are exactly 99999, apparently “no vehicle ahead”, and averages blend that code with real headways. The raw column is not used.

- **Headway level −1.** The data description calls it safe headway, but minutes spent wholly at this level show the no-vehicle code 98% of the time.

- **Last minute of a trip.** It is partial (median 28 s). The two speed sensors differ by more than 10 km/h in 65% of these rows, against 4% elsewhere.

- **Standstill.** When both sensors read under 1 km/h, 16% of minutes still record danger-level speeding.

- **Sparse signals.** Fatigue is filled in 6% of rows, lane departure in about 12%, drowsiness in 26% (almost always one value) and heart-beat interval in 29%. Six questionnaire rows lack age and experience.

- **Short observation period.** No driver spans more than 41 days, although the trial ran 18 weeks in four phases. The files have no phase column. If this is the 6-week final phase, drivers were receiving warnings and feedback, which would change what “normal” behaviour means.

### 2.3 Still open

| **Item**                                                                     | **Status**                                                                                                      |
|------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| Imputing missing predictors                                                  | Waits for the split: imputation must be fitted on training data only.                                           |
| Sparse sensors (fatigue, lane departure, drowsiness, heart beat, overtaking) | Over half missing in the modelling rows. Keep, flag or drop when modelling.                                     |
| Which questionnaire items to use                                             | Open: 342 columns for about 50 drivers invite a model that recognises individuals.                              |
| Partial last minute                                                          | Kept when it is the minute being predicted; its share covers less than 60 s. A check without it is still to do. |

> *Questions for the instructors: (1) What do the harsh-event columns measure? (2) What does headway level −1 mean? (3) Which trial phase do these files cover? (4) Which thresholds produced the levels?*

## 3. Modelling process and iteration

> *Not started. To decide first: (M1) split by unseen drivers, unseen trips or later weeks; (M2) which two model families; (M3) driving data only, or also a short or full driver profile; (M4) main metric. Both targets get the same models and settings, compared with “same as now”.*

## 4. Important features and their effects

> *Not started. Waits for the final model.*

## 5. Strengths, limitations and societal impact

> *Not started. Data issues in 2.2 are candidates for limitations, but the task asks about the selected model.*

## 6. Mitigation proposal

> *Not started.*

## 7. Reflection

> *Not started. Assumptions made so far, to revisit: the 10% and 15 km/h cut-offs are judgement calls; blank levels mean zero; 99999 and level −1 mean no vehicle ahead; the levels in the files are correct enough to serve as labels.*
