# What This Actually Does (Plain-English Version)

For the stage-by-stage technical breakdown and paper fidelity comparison, see
[`ARCHITECTURE.md`](ARCHITECTURE.md). This doc skips the algorithms and just
explains *why* each step exists.

## The problem we're actually solving

You know that feeling when a dashboard graph looks "off" and you're not sure if
it's a real problem or your brain seeing patterns in noise? That's the whole
problem. We built a robot that answers: *"Did something really change, or am I
imagining it?"* — so a human doesn't have to squint at Grafana at 3am guessing.

## Step 1: Find where the graph might have changed (CUSUM+EM)

Imagine a CPU graph that's been flat at ~25% for days, then jumps to ~45% and
stays there. Our first tool's job is simple: scan the whole graph and find the
single spot where "before" looks most different from "after."

Think of it like: *"if I had to draw ONE line splitting this graph into two
different-looking halves, where would I draw it?"* It tries every possible spot,
and picks whichever split makes "before" and "after" look the most like two
genuinely different situations — not just noisy same-old-same-old.

**SRE analogy:** it's like finding the exact deploy timestamp on a graph without
you needing to eyeball it.

## Step 2: Did it stick around, or did it just blip? (Went-away detector)

Here's the catch — finding a "split point" doesn't mean anything real happened.
Maybe there was just one bad 10-minute spike and everything went back to normal.

So we check: look at what happens a day or two AFTER the split. Did it go back to
normal, or did it stay changed?

- If it went back to normal → ignore it, it was just a blip (like a GC pause, a
  network hiccup, someone running a one-off batch job).
- If it stayed changed → this is real, worth a look.

**SRE analogy:** this is exactly the difference between a page that self-resolves
in 5 minutes vs. one where the error rate never comes back down. You already do
this mentally every incident — we just automated it.

## Step 3: Is this just a daily/weekly pattern? (Seasonality detector)

Some metrics naturally go up and down every day — like traffic being higher at
lunchtime. If our "split point" just happens to land on a normal daily peak,
that's not a real change, that's just... Tuesday.

So before declaring victory, we check: does this metric have a real daily
rhythm? If yes, strip that rhythm out and see if the "change" is still there once
we remove the normal up-and-down pattern.

**SRE analogy:** it's the difference between "CPU is higher than yesterday at
this exact time" (maybe real) vs. "CPU is higher than 3am was" (duh, it's rush
hour).

## Step 4: If lots of metrics changed at once, are they the same problem? (SOMDedup + PairwiseDedup)

If a bad deploy happens, CPU, latency, AND error rate might all jump at the same
moment. We don't want three separate alerts for one root cause — that's how
people get alert fatigue and start ignoring pages.

So: group together any metrics that changed at the same time and move together
— treat them as one incident, not three.

**SRE analogy:** this is literally "alert correlation/grouping" — the same
reason PagerDuty groups related alerts into one incident instead of spamming you
three times for the same outage.

## Step 5: Did it change, or did volume just change? (Cost-shift detector)

Careful trap: if traffic doubles, total bytes served will double too — that's
not a bug, that's just more traffic. We check: did the per-request cost actually
change, or did the metric only move because volume moved?

**SRE analogy:** this is why you look at "latency per request" or "errors per
request," not raw totals — a metric that just scales with traffic isn't a
regression.

## Step 6: What actually caused it? (Root cause analysis)

Once we're confident something real, persistent, and non-seasonal happened — we
check: what deploys or config changes happened right before this moment? We rank
candidates by how close in time they were and how related their description
sounds to what broke.

**SRE analogy:** this is just automating the first question in any incident
retro — "what changed right before this started?" — instead of you scrolling
through the deploy log by hand.

## Putting it together, one sentence each

1. Find the spot where the graph looks like it split into two different stories.
2. Check if the new story stuck around, or if it was just a blip.
3. Check it's not just a normal daily/weekly pattern.
4. Group related metrics that all changed for the same reason.
5. Check it's not just "more traffic," but a real per-unit change.
6. Match it to the deploy or change that probably caused it.

That's it — six checks standing between "the graph looks weird" and "here's a
validated, real regression, and here's probably why." Every single one of those
checks exists because it can be caught lying to you at least once: an EC2 CPU
"regime shift" that turns out to be a blip, a pageview metric where log vs. raw
scale disagree, a p99 latency spike that's really just a cost-shift false alarm.
Real observability tooling needs all of these guardrails precisely because each
one, alone, can and will fool you.
