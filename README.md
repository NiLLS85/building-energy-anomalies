# Spotting unusual energy use in buildings

Building AI course project

## Summary

A small tool that learns how much electricity a building normally uses at each hour of the day, and warns you when the real consumption stays well above that. The idea is to catch things left on at night and slowly failing equipment before they show up on the bill.

## Background

I work in building automation and energy monitoring, so I look at a lot of consumption charts. The same stories come up again and again:

* lights or air conditioning left on all night in a closed shop or office
* a fridge or a heat pump that starts failing and uses a bit more every day
* nobody notices until the monthly bill arrives, weeks later

Most of the data is already there, because more and more buildings have smart meters. The problem is time: nobody can check hundreds of charts every morning. A computer can, and it only needs to tell a person where to look.

This matters because buildings use a big part of the energy in Europe, and a lot of that waste is simply "something was on when it shouldn't be".

## How is it used?

The user is the person in charge of a few buildings: a facility manager, a maintenance technician, or the owner of a small chain of shops.

1. The tool reads the hourly meter data (and the outdoor temperature) for each building.
2. It learns what a normal week looks like from the past weeks.
3. Every morning it sends a short list instead of charts, for example: *"Shop 12, last night 00:00–06:00, 2.9 kW above normal, about 17 kWh extra"*.
4. The person decides what to do: call the shop, send a technician, or mark it as a false alarm.

The tool never switches anything off by itself. It only points at the problem, and a person always decides.

## Data sources and AI methods

**Data.** Hourly readings from the building's own electricity meters, plus outdoor temperature. To try the idea on real data without access to private meters, a good open source is the [Building Data Genome Project 2](https://zenodo.org/records/3887306) (CC BY 4.0): 3,053 meters in 1,636 non-residential buildings, hourly, for 2016 and 2017, with weather data.

**Methods.** I kept it simple on purpose, using what I learned in the course:

| Step | Method | Why |
|---|---|---|
| Learn "normal" consumption | Linear regression (least squares) | Easy to explain: each hour and each degree of heat adds a fixed amount |
| Hour of the day | One-hot encoding, separate for open and closed days | Consumption is not a straight line with the hour (closed at night, open during the day) |
| Decide what is "unusual" | Threshold of 3 × the typical error in the training weeks | Uses only past data, so the test weeks are not used to tune the model |
| Avoid single noisy hours | Alert only if it lasts 2 hours or more | Fewer false alarms |
| Check the model | Train on 6 weeks, test on the next 2 | To avoid overfitting, as explained in the course |

**Demo.** [`demo.py`](demo.py) runs the whole idea with numpy only. It uses *synthetic* data: a small shop that opens Monday to Saturday, 9:00 to 21:00. In the last two weeks I hid two problems on purpose: three nights with things left on, and a fridge that slowly fails. This is the output:

```
Training error (std of residuals): 0.32 kW -> threshold 0.95 kW
Test weeks: 336 hours checked, 84 hours flagged

ALERT  day 45 (Wed) 00:00-06:00  2.9 kW above normal  (~17 kWh extra)
ALERT  day 48 (Sat) 00:00-06:00  2.9 kW above normal  (~17 kWh extra)
ALERT  day 53 (Thu) 00:00-06:00  3.1 kW above normal  (~19 kWh extra)
ALERT  day 54 (Fri) 06:00-24:00  1.5 kW above normal  (~27 kWh extra)
ALERT  day 55 (Sat) 00:00-24:00  1.8 kW above normal  (~42 kWh extra)
ALERT  day 56 (Sun) 00:00-24:00  1.8 kW above normal  (~43 kWh extra)

Hidden problem hours caught: 97 %   False alarm hours: 0
```

Real data is never this clean, so the real numbers will be worse. That is the next thing to test with the open dataset.

## Challenges

* **It says *that* something is wrong, not *why*.** A person still has to find the cause.
* **Changes look like problems.** New opening hours, a renovation or a new machine will trigger alarms until the model learns the new normal.
* **Too many false alarms and people stop reading them.** The threshold has to be tuned with the people who use it.
* **New buildings have no history**, so the tool needs a few weeks of data before it is useful.
* **Missing or wrong readings** (a meter replaced, a communication cut) must be cleaned first.
* **Privacy.** In homes or small offices, consumption can show when people are there. The tool should work only with building-level data and be available only to the people who manage the building.

## What next?

* Test it on the Building Data Genome Project 2 data and measure false alarms on real buildings.
* Let the technician answer each alert with "real problem" or "false alarm", and use those answers to train a classifier, so the tool learns which alerts matter.
* Estimate the wasted kWh and euros for each alert, to fix the expensive ones first.
* Connect it to the building automation system, so that after a person confirms, a forgotten load can be switched off remotely.

To get there I would need access to more real buildings, and help from someone who designs good, simple alert screens.

## Acknowledgments

* [Building AI](https://buildingai.elementsofai.com) course by the University of Helsinki, Reaktor and MinnaLearn. The least squares and overfitting parts come straight from the course.
* Building Data Genome Project 2, by Clayton Miller and co-authors, published on [Zenodo](https://zenodo.org/records/3887306) under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence.
* The demo data is synthetic and was generated by `demo.py`.
* Inspired by my day-to-day work with energy monitoring in buildings.
