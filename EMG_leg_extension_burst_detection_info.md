# EMG Leg Extension Burst Detection

## The Data

Leg extension CSVs have two relevant columns:

- **`Timestamp`** — time in seconds
- **`Clean_EMG`** — an envelope signal that is **high at rest** and **drops during contraction** (polarity varies by hardware)

The high-pass cleaned signal (`clean_signal()`) removes the DC offset and produces a zero-mean oscillating signal where **bursts have large amplitude oscillations** and **rest is flat near zero**.

---

## What Didn't Work (and why)

### 1. Z-score / MAD threshold on detrended signal (original approach)

The original `detect_bursts()` in `row_full_analysis.py` does:

1. Compute sliding RMS of the signal
2. Compute median and MAD (median absolute deviation) of the RMS
3. Mark "active" where `z = (rms - median) / (1.4826 * MAD) > z_thresh`

**Why it failed:** The `clean_signal()` function applies `baseline_median()` (rolling median subtraction with a 0.5 s window) then a 20 Hz high-pass filter. The rolling median **tracks the signal during bursts**, removing the very amplitude difference we need. The resulting z-scores were tiny (max ~1.58), so no threshold could cleanly separate bursts from rest.

**Lesson:** Don't detrend with a window shorter than your burst duration before doing burst detection — you'll remove the burst amplitude.

### 2. Detrended-only (no high-pass) with z-score

Using `raw - baseline_median(raw, fs, window_s=0.5)` without the high-pass preserved more contrast, but the z-scores were still low (max ~1.98). Very low thresholds (z < 1.0) were required, which gave **fragmented detections** — many tiny intervals that required complex merging heuristics.

**Lesson:** Z-score/MAD works well when bursts are rare spikes in a quiet signal (like rowing data). For leg extension where bursts are ~50% of the recording and have gradual onset, the MAD is inflated by the burst samples themselves, making z-scores low.

### 3. Raw Clean_EMG envelope with amplitude threshold

Thresholding the smoothed Clean_EMG directly (`active = smoothed > thresh`) placed the boxes on the **rest regions** instead of bursts.

**Lesson:** Clean_EMG polarity varies — for this data, high = rest, low = activity. Any approach that assumes a specific polarity will break on different hardware or configurations.

---

## What Works: Local RMS of the High-Pass Signal

The final approach in `detect_bursts_envelope()` (in `plot_burst_boxes_patent.py`):

### Step 1: High-pass clean the signal

```python
cleaned = clean_signal(raw, fs)  # detrend + 20 Hz high-pass
```

This gives a zero-mean signal where bursts = large oscillations, rest = flat. The **amplitude** (not the DC level) encodes burst activity, which is **polarity-independent**.

### Step 2: Compute local RMS

```python
win = max(1, int(round(fs * rms_window_s)))  # rms_window_s = 0.15
kernel = np.ones(win) / win
rms = np.sqrt(np.convolve(cleaned ** 2, kernel, mode="same"))
```

This gives a smooth power envelope: high during bursts, low during rest. The key parameter is **`rms_window_s`**:

- **Too large** (0.3 s): smooths across short rest gaps, merging adjacent bursts
- **Too small** (0.05 s): noisy, causes fragmentation
- **Sweet spot** (0.15 s): tracks burst power without bridging rest gaps of ~0.5–1 s

### Step 3: Percentile-based threshold

```python
lo = float(np.percentile(rms, 10))   # robust "rest" level
hi = float(np.percentile(rms, 90))   # robust "burst" level
thresh = lo + threshold_frac * (hi - lo)  # threshold_frac = 0.35
active = rms > thresh
```

**Why percentiles instead of min/max:** `min()` and `max()` are sensitive to edge effects from the convolution (zero-padding inflates/deflates boundary values). The 10th/90th percentiles give a robust estimate of rest and burst RMS levels.

**`threshold_frac = 0.35`** means: "active" when RMS is more than 35% of the way from rest level to burst level. Lower = more sensitive (catches weaker bursts, but more false positives). Higher = more conservative.

### Step 4: Extract intervals, merge small gaps, filter short durations

```python
# Extract contiguous active regions
intervals = []
start = None
for i, flag in enumerate(active):
    if flag and start is None:
        start = i
    elif not flag and start is not None:
        intervals.append((start, i - 1))
        start = None

# Merge intervals closer than min_gap_s (0.4 s)
merged = []
for s, e in intervals:
    if not merged:
        merged.append([s, e])
        continue
    if times[s] - times[merged[-1][1]] < min_gap_s:
        merged[-1][1] = e
    else:
        merged.append([s, e])

# Drop intervals shorter than min_duration_s (0.5 s)
for s, e in merged:
    if times[e] - times[s] >= min_duration_s:
        # keep as burst
```

- **`min_gap_s = 0.4`**: Brief dips within a single contraction (< 0.4 s) are merged. Rest periods between reps (typically 0.7–2 s) stay separate.
- **`min_duration_s = 0.5`**: Noise blips shorter than 0.5 s are discarded. Real contractions are 1.5–3.5 s.

---

## Box Drawing (Patent Style)

Each box extends slightly beyond the detected interval:

```python
time_pad = 0.15  # seconds of padding on each side
t_min = max(t_lo, b.start - time_pad)
t_max = min(t_hi, b.end + time_pad)
```

The vertical extent is computed from the actual signal within the padded window, with a 4% margin so the box doesn't touch the signal peaks.

---

## Parameter Summary (tuned for leg extension at ~1450 Hz)

| Parameter | Value | What it controls |
|---|---|---|
| `rms_window_s` | 0.15 s | RMS smoothing window; shorter = more responsive to gaps |
| `threshold_frac` | 0.35 | Where between rest (p10) and burst (p90) to set threshold |
| `min_gap_s` | 0.4 s | Gaps shorter than this are merged (within-burst dips) |
| `min_duration_s` | 0.5 s | Intervals shorter than this are discarded (noise) |
| `time_pad` | 0.15 s | Box extends this far beyond detected burst edges |

---

## Adapting to Different Data

1. **Different sample rate**: The parameters are in seconds, so they scale automatically. Just pass the correct `fs`.

2. **Longer/shorter bursts**: Adjust `min_duration_s` (must be shorter than your shortest real burst) and `min_gap_s` (must be shorter than your shortest real rest period).

3. **Weaker signal contrast**: Lower `threshold_frac` (e.g. 0.25). If bursts are very weak, also increase `rms_window_s` to smooth more.

4. **Very short rest gaps between reps**: Decrease `rms_window_s` so the RMS can drop during the gap, and decrease `min_gap_s` so the gap isn't merged.

5. **Different exercises**: The RMS approach is exercise-agnostic because it measures oscillation power, not absolute level. It works for any EMG where bursts = high-amplitude oscillations.
