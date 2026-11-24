"""
Demo for the Building AI course project:
spotting unusual energy use in a building.

The data here is SYNTHETIC (made up by this script) so that the demo
runs anywhere with only numpy. It imitates a small shop that opens
Monday to Saturday from 9:00 to 21:00. In the last two weeks we hide
two problems on purpose:
  1. lights and air conditioning left on during three nights
  2. a fridge that slowly starts using more and more energy

The model learns the "normal" consumption from the first six weeks
with linear regression (least squares) and then flags the hours in
the last two weeks where the real consumption is far above normal.
"""
import numpy as np

rng = np.random.default_rng(42)

HOURS_PER_WEEK = 24 * 7
TRAIN_WEEKS = 6
TEST_WEEKS = 2
N = HOURS_PER_WEEK * (TRAIN_WEEKS + TEST_WEEKS)

hour = np.arange(N) % 24
weekday = (np.arange(N) // 24) % 7              # 0 = Monday ... 6 = Sunday
day = np.arange(N) // 24
is_open_day = weekday < 6                        # closed on Sundays
is_open = is_open_day & (hour >= 9) & (hour < 21)

# outdoor temperature: daily cycle plus slow changes and noise (degrees C)
temp = 18 + 7 * np.sin((hour - 9) / 24 * 2 * np.pi) + 3 * np.sin(day / 9) + rng.normal(0, 1, N)

# "true" consumption in kW: base load + opening hours + cooling + noise
base = 2.0                                       # fridges, servers, emergency lights
opening = np.where(is_open, 6.0, 0.0)            # lights, tills, HVAC fans
cooling = 0.35 * np.maximum(temp - 22, 0) * np.where(is_open, 1.0, 0.3)
kw = base + opening + cooling + rng.normal(0, 0.3, N)

# hide two problems in the test weeks
test_start = HOURS_PER_WEEK * TRAIN_WEEKS
truth = np.zeros(N, dtype=bool)
for d in [44, 47, 52]:                           # three nights with things left on
    idx = (day == d) & (hour >= 0) & (hour < 6)
    kw[idx] += 3.0
    truth[idx] = True
fridge = (np.arange(N) >= HOURS_PER_WEEK * 7 + 24 * 3)   # fridge fault from day 52
ramp = np.clip((np.arange(N) - HOURS_PER_WEEK * 7 - 24 * 3) / 48, 0, 1) * 1.8
kw[fridge] += ramp[fridge]
truth |= fridge & (ramp > 1.0)


def features(hour, is_open_day, temp):
    """One column per hour for open days, one per hour for closed days,
    plus how much hotter than 22 C it is. Hours are one-hot encoded
    because consumption is not a straight line with the hour of the day."""
    X = np.zeros((len(hour), 48 + 1))
    X[np.arange(len(hour)), hour + np.where(is_open_day, 0, 24)] = 1.0
    X[:, 48] = np.maximum(temp - 22, 0)
    return X


X = features(hour, is_open_day, temp)
train = np.arange(N) < test_start
test = ~train

# 1) learn what is normal (least squares, like in the course)
c = np.linalg.lstsq(X[train], kw[train], rcond=None)[0]
expected = X @ c
residual = kw - expected

# 2) the threshold comes from the training weeks only
sigma = residual[train].std()
threshold = 3 * sigma

# 3) alert when real use is above normal by more than the threshold
#    for at least 2 hours in a row (one odd hour is not worth an alarm)
above = residual > threshold
alert = above & (np.roll(above, 1) | np.roll(above, -1))
alert[train] = False

print("Training error (std of residuals): %.2f kW -> threshold %.2f kW" % (sigma, threshold))
print("Test weeks: %d hours checked, %d hours flagged" % (test.sum(), alert.sum()))
print()

days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
i = test_start
while i < N:
    if alert[i]:
        j = i
        while j + 1 < N and alert[j + 1] and day[j + 1] == day[i]:
            j += 1
        extra = residual[i:j + 1].mean()
        print("ALERT  day %2d (%s) %02d:00-%02d:00  %.1f kW above normal  (~%.0f kWh extra)"
              % (day[i] + 1, days[weekday[i]], hour[i], hour[j] + 1, extra, residual[i:j + 1].sum()))
        i = j + 1
    else:
        i += 1

caught = (alert & truth).sum() / truth.sum()
false_alarms = (alert & ~truth[:]).sum()
print()
print("Hidden problem hours caught: %.0f %%   False alarm hours: %d" % (100 * caught, false_alarms))
