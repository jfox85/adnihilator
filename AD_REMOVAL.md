# Ad Removal Pipeline

This document explains how AdNihilator detects and removes podcast advertisements, the techniques used at each stage, and lessons learned during development.

## Pipeline Overview

```
Audio File
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ Stage 1: Transcription                                        │
│   - Try external transcript (Substack CloudFront JSON)       │
│   - Fall back to Whisper (faster-whisper, x86_64/Rosetta)    │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ Stage 2: Sponsor Extraction                                   │
│   - Parse show notes HTML with regex patterns                 │
│   - LLM fallback for unstructured descriptions               │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ Stage 3: Heuristic Candidate Detection                        │
│   - Keyword pattern matching with category weights            │
│   - Sponsor name matching with smart word splitting           │
│   - Positional boosts (intro/midroll/outro)                  │
│   - Automatic outro region detection (last 3 min)            │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ Stage 4: LLM Refinement                                       │
│   - Merge nearby candidates (within 5 min)                   │
│   - Send transcript context to GPT-4.1-mini                  │
│   - Line-number based output for efficiency                  │
│   - "Hunt mode" searches gaps for missing sponsors           │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ Stage 5: Splicing                                             │
│   - Filter by confidence threshold (≥0.35)                   │
│   - ffmpeg filter_complex for seamless concatenation         │
│   - Fallback: segment extraction + concat demuxer            │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
Processed Audio (ads removed)
```

## Stage 1: Transcription

### External Transcripts (Preferred)

For podcasts that provide their own transcripts, we fetch them directly rather than using Whisper:

**File:** `adnihilator/external_transcript.py`

**Supported platforms:**

1. **Substack podcasts** - Extract CloudFront signed URL from episode page HTML, parse JSON with word-level timestamps
2. **Lex Fridman podcasts** - Parse HTML transcript from lexfridman.com with segment-level timestamps (no word-level)

**Why this matters:** External transcripts are more accurate for proper nouns, brand names, and promo codes that Whisper often mishears. They're also much faster than running Whisper.

### Whisper Fallback

**File:** `adnihilator/transcribe.py`

Uses `faster-whisper` library with the following considerations:

- Runs under Rosetta on Apple Silicon (x86_64 binary)
- Default model: "small" for balance of speed/accuracy
- Progress callback reports percentage during long transcriptions

**Lesson learned:** Whisper can split compound brand names ("Bitwarden" → "bit warden", "ExpressVPN" → "express VPN"). We handle this in sponsor keyword generation.

## Stage 2: Sponsor Extraction

**File:** `adnihilator/sponsors.py`

Before detecting ads in audio, we extract known sponsors from show notes to inform detection.

### Regex Patterns

Multiple pattern types for different podcast formats:

1. **HTML lists** - `<strong>SPONSORS:</strong>` followed by `<li><a href="...">` items
2. **Lex Fridman style** - `<b>Sponsor Name:</b> description <a href="url">`
3. **Plain text** - `Partner Deals:\nName: description with code CODE`
4. **Simple lists** - `Sponsors: Name1, Name2, Name3`

### Promo Code Extraction

Captures codes like "use code SAVE20" from sponsor links and descriptions.

### LLM Fallback

When patterns fail but sponsor keywords are present, uses GPT-4o-mini to extract sponsor information.

### Smart Keyword Generation

**Key function:** `generate_sponsor_keywords()`

Handles Whisper transcription quirks:

| Sponsor Name | Generated Keywords |
|--------------|-------------------|
| ExpressVPN | `expressvpn`, `express vpn` |
| Bitwarden | `bitwarden`, `bit warden` |
| LMNT | `lmnt`, `l m n t` |
| shopify.com/lex | `shopify`, `shopify dot com slash lex` |

**Podcast name filtering:** Promo codes matching the podcast name are excluded to prevent false positives (e.g., "TWIT" code on "This Week in Tech" podcast).

## Stage 3: Heuristic Detection

**File:** `adnihilator/ad_keywords.py`

### Keyword Categories and Weights

| Category | Weight | Example Patterns |
|----------|--------|------------------|
| intro_sponsor | 0.5 | "brought to you by", "today's sponsor" |
| promo_code | 0.3 | "promo code", "use code", "discount code" |
| offer | 0.25 | "free trial", "percent off", "money back" |
| cta | 0.15 | "go to", "check out", "sign up at" |
| url | 0.1 | ".com/", ".io/", ".org/" |

### Strong Ad Indicators

These patterns trigger span extension (full 60-second forward capture):

- "brought to you by"
- "our sponsor today"
- "this episode is sponsored"
- "word from our sponsor"

### Positional Boosts

Ads are more likely at certain positions:

| Position | Boost | Rationale |
|----------|-------|-----------|
| Intro (first 90s) | +0.2 | Pre-roll sponsor reads |
| Midroll (40-60% of episode) | +0.15 | Natural break points |
| Outro (last 90s) | +0.1 | Post-roll insertions |

### Outro Region Detection

**Constants:**
- `OUTRO_REGION_DURATION = 180.0` (last 3 minutes)
- `OUTRO_MIN_EPISODE_LENGTH = 300.0` (only for episodes > 5 min)

Automatically adds a low-score (0.1) candidate for the outro region since dynamically inserted post-roll ads often lack keyword triggers. The LLM decides whether it's actually an ad.

### Sliding Window Context

Keyword matching uses a 3-segment sliding window to catch phrases split across transcript boundaries:

```
"brought to you" | "by ExpressVPN"  →  detected as single phrase
```

## Stage 4: LLM Refinement

**File:** `adnihilator/ad_llm.py`

### Candidate Merging

Candidates within 5 minutes are merged before sending to LLM:

- Reduces API calls
- Captures back-to-back sponsor reads as logical units

### Context Window

| Direction | Duration | Rationale |
|-----------|----------|-----------|
| Before | 30s | Capture ad lead-in |
| After | 120s | Capture trailing CTAs, back-to-back sponsors |

### Prompt Engineering

**Key distinctions in system prompt:**

- "brought to you by" = AD
- Personal recommendations = NOT an ad
- Gift guides without sponsor intro = NOT an ad
- Promo codes with explicit sponsor read = AD

**Line number output:** The LLM returns line numbers instead of timestamps, which we map back. This reduces token usage and avoids timestamp parsing errors.

### Hunt Mode

When sponsors from show notes aren't found in initial candidates:

1. Find gaps > 10 minutes between detected ads
2. Search 4-minute windows around gap midpoints
3. Look specifically for missing sponsor names
4. Add any found ads with "hunt_mode" reason

This catches ads that lack obvious keyword triggers but mention specific sponsors.

## Stage 5: Splicing

**File:** `adnihilator/splice.py`

### Confidence Threshold

**Current threshold: 0.35**

| Confidence | Treatment |
|------------|-----------|
| ≥ 0.35 | Removed from audio |
| < 0.35 | Kept in audio |

**Lesson learned:** Initially we used 0.5, but this filtered out intro sponsor reads (typically 0.40 confidence). After analysis:
- False positives (product recommendations): ~0.24 confidence
- Intro ads: ~0.40 confidence
- Mid-roll ads: ~0.50+ confidence
- Outro regions (pre-LLM): ~0.08 confidence

The 0.35 threshold catches intro ads while filtering false positives.

### ffmpeg Implementation

**Primary method:** `filter_complex` with `atrim` and `concat`

```
[0:a]atrim=0:45,asetpts=PTS-STARTPTS[a0];
[0:a]atrim=120:180,asetpts=PTS-STARTPTS[a1];
[a0][a1]concat=n=2:v=0:a=1[out]
```

**Fallback method:** Segment extraction + concat demuxer (if filter_complex fails)

## Key Lessons Learned

### 1. Confidence Calibration

Don't assume all ads have similar confidence scores. Intro sponsor reads are often softer ("Speaking of productivity, I want to tell you about...") and score lower than explicit mid-roll ads.

### 2. Whisper Transcription Quirks

Brand names get mangled:
- "Bitwarden" → "bit warden"
- "ExpressVPN" → "express VPN"
- "LMNT" → "element" or "l m n t"

Solution: Generate multiple keyword variants including word-boundary splits.

### 3. Podcast Name as Promo Code

Some podcasts use their name as a promo code ("use code TWIT"). This causes false positives since the podcast name appears throughout the episode.

Solution: Filter out promo codes matching the podcast name.

### 4. Outro Region Special Handling

Dynamically inserted post-roll ads often appear after the hosts sign off, without any sponsor introduction phrases. They need special detection.

Solution: Always flag the last 3 minutes for LLM review with a dedicated "outro_region" candidate.

### 5. External Transcripts Save Time and Improve Accuracy

When available, podcast-provided transcripts are:
- Faster (no Whisper processing)
- More accurate for proper nouns
- Already have timestamped segments

Currently supported:
- Substack podcasts (CloudFront signed JSON, word-level timestamps)
- Lex Fridman podcasts (HTML transcript pages, segment-level timestamps)

### 6. LLM Prompt Efficiency

Using line numbers instead of timestamps in LLM prompts:
- Reduces token count
- Avoids timestamp formatting/parsing issues
- The mapping back to timestamps is trivial

### 7. Content vs Ad Distinction

The hardest cases are personal recommendations that sound like ads. Key tests:
- Does it have an explicit sponsor intro? ("brought to you by")
- Is there a promo code specific to this podcast?
- Is it integrated into content or a clear break?

When in doubt, we err on the side of NOT removing content.

## Configuration

**File:** `adnihilator.toml`

```toml
[llm]
provider = "openai"
api_key_env = "OPENAI_API_KEY"
model = "gpt-4.1-mini"

[audio]
whisper_model = "small"
device = "cpu"
```

## Future Improvements

Areas for potential enhancement:

1. **Adaptive confidence thresholds** - Learn from user feedback on false positives/negatives
2. **Speaker diarization** - Distinguish host reads from guest speech
3. **Ad network fingerprinting** - Detect known dynamically-inserted ads by audio signature
4. **More external transcript sources** - Support additional podcast platforms (e.g., Spotify, Apple Podcasts)

## Auditing parallel cuts (refinement version 2)

The worker records the reasons for requesting the existing candidate review
in `model_info.review_reasons`. The review receives snippets from proposed
ads. Its optional `review_confidence` is the model's assessment before local
boundary changes. A null value means there was no score. This number cannot
measure ads missed entirely. No additional full-transcript call is made.

The global splice threshold remains 0.35. Only keyword-only proposals from
0.35 up to 0.40 are held back and recorded in `held_keyword_cuts`. The
boundary pass protects host returns, separates matching sponsor credits
around commentary, and skips brief release notes without a pitch. It can
recover an earlier sponsor introduction when a high-confidence audio-backed
cut contains the same brand's closing offer, two more brand mentions precede
the cut, and the transcript is continuous. It respects review vetoes.

To evaluate private version 1 artifacts with the new pass, run the scorer
once without and once with `--refine`. It reads the recorded vetoes, checks
the transcript checksum, applies splice snapping, and rejects new deletions
outside labeled ads. Labels and original transcripts stay local.

```bash
PYTHONPATH=. python scripts/score_reviewed_cuts.py data/artifacts --cases "$LABELS" --refine
```

## Full-transcript shadow review

The experiment is off by default. It starts after successful publication and
has no path to splice, upload, update the episode or change production cost
accounting. It independently proposes inclusive transcript line ranges for
each ad. The worker maps these to time with the normal splice planner. No
baseline cuts, labels, audio URL, episode metadata or audio are in the prompt.

Enabling it sends the entire transcript text through the local CLIProxyAPI
chat endpoint at `http://127.0.0.1:8317/v1` to the selected Claude provider.
Verify the local subscription route before enabling. Set the following in the
worker environment, outside the repository.

| Variable | Behavior |
|---|---|
| `CLIPROXYAPI_API_KEY` | Required local proxy credential. No direct provider fallback. |
| `ADNIHILATOR_SHADOW_MODEL` | Defaults to `claude-sonnet-5-6`. An account-specific proxy prefix such as `route/claude-sonnet-5-6` selects a particular route. |
| `ADNIHILATOR_SHADOW_MODE` | Use `all` for a broad sample or `flagged` for selective review. Unset to disable. |
| `ADNIHILATOR_SHADOW_PODCASTS` | Comma-separated podcast IDs to include in flagged mode. |

Flagged mode also selects reviewer confidence below 0.80, held keyword cuts,
missing sponsors, anomalies and long spans. Missing confidence alone is
inconclusive. Selection is experimental. Measure a broader sample before
drawing conclusions about all episodes from flagged jobs.

The daemon needs saved artifacts and a Parakeet or Whisper transcript. One
background thread may run at a time. Busy, interrupted, external, missing and
oversized inputs can leave gaps. Requests have a 240-second read timeout
and a 900,000-byte transcript limit. There is no truncation or automatic retry.
A one-shot worker may exit before the review completes. Use the CLI for replay.

### Comparing decisions and cost

Look in `data/shadow/<podcast-id>/` next to the default artifacts directory.
The private JSON files contain three timelines, model ordinals,
latency, usage if reported and the worker's baseline model cost if available.
There is no transcript or free-form response in the comparison. The filename
includes a hash of the artifact, prompt and model route. Keep the route
setting identical when reading the cache. Invalid completions retain their
usage but are excluded from accuracy scores.

Each valid review includes the published plan (`baseline`), the independent
model plan (`shadow`) and an experimental `conservative` plan. The last uses
the same model response and applies existing cut refinement. As in normal
refinement, reviewer vetoes constrain extensions and joins. They do not
automatically reject an overlapping model proposal.

Protection version 11 applies English cues for mixed opening lines, returns to
the show and repeated sponsor URLs. In membership and listener appeals it
normally cuts clusters near an explicit price, trial, coupon or ad-free
offer. Cuts under five seconds are dropped.

- A recorded opening membership spot can include the greeting and sign-off
  when a repeated promo code, discount, ad-free benefit and destination
  agree. In host reads the policy follows benefit language around signup
  links and checks for program announcements, questions and surveys.
  Direct premium subscription and early-access pitches can be cut separately
  from funding disclosures or release dates.
- A repeated sponsor destination can include a short reminder, matching
  spelled-out host and path, or a bounded legal disclaimer.
- For timed speech, the worker limits outward splice padding after trimming
  the proposal. Detached opening punctuation can precede the actual first
  word. Mixed sponsor handoffs require matching text and token timing.
- An independent merchandise check can add a cut even without a model range.
  It requires a store invitation with a deal, host inventory, repeated store
  name and matching closing domain within 50 seconds. Review vetoes, returns,
  surveys and gaps over one second block this check.

A long exchange with multiple questions and a reply may contain a brief
offer. When the proposal has no sponsor credit and a single late sales
link followed by code or waitlist details, the reviewer cuts just the link
and contiguous offer details. This preserves the surrounding discussion.

The reviewer can remove a full third-party membership read inside a model
proposal when the transcript provides supporting evidence.

- A credited sponsor's domain accompanies a price, trial, coupon or discount.
  A free membership also qualifies with a direct call to action at that
  destination. A credit at the very end of the immediately preceding line
  can identify the sponsor. That line stays outside the membership cut.
- A host offers a discount through a referral link and repeats the same
  host and product path after short offer details. The product must match
  the sponsor credit or be named near the opening of the read. A credited
  advertiser can also put the discount before the link. A spoken discount
  with a missing percent sign needs a code prompt, matching product and
  matching spoken domain. A named invitation to join through a host link
  must match the opening product, discounted path and repeated destination.
  A spoken discount can precede a short membership guarantee when the
  sponsor is credited and the host repeats the link. Spoken spaces may
  differ between repetitions. The host and product path must each match.
- When a price, discount and destination occupy consecutive lines, the
  same discount and URL must repeat and the product must match its credit.
  A preceding sponsor needs a separate matching credit and repeated offer.
  A split credit can start on the last word of the preceding read.
- An opening invitation to try a named app matches a download and enrollment
  request at the brand's domain. A spelled-out closing link can differ by
  one omitted vowel if the campaign path also matches.

The reviewer treats loyalty rewards as commercial only when it finds a
sales URL and a nearby disclaimer. A card welcome offer can also end
with terms before the URL when it names the issuer twice, states the
points and spending requirement and links to the issuer. Only a short
spoken path can extend that cut. A new sponsor credit after a membership
starts a separate check for that advertiser's closing offer. A later line
can start before the opening credit due to overlapping transcript timings.
Interior overlaps still provide evidence in transcript order. The rewards
rule protects any overlap with the previous line.

One narrow exception can extend the refined membership cut. If a third
copy of the same link starts the next line within a second and a clear
restart follows, word timestamps can remove just that link. The extension
is capped at five seconds and respects review vetoes. Missing or inconsistent
word timing leaves the return line alone.

Evidence stops at a new sponsor, a long gap, a return, a survey or signs of a
podcast membership such as "our membership" or an ad-free feed. Earlier
sponsors need their own closing evidence. Later listener appeals still get
the narrower offer treatment.

When a later appeal shares a proposal with a commercial, the reviewer looks for
a sponsor introduction and a closing offer or destination. A repeated sales link
can also identify a host pitch. It scores the confirmed read separately from
the appeal, leaving any intervening discussion alone. After a repeated URL it
follows short, contiguous lines of offer details, legal copy, sponsor thanks
and restatements of the same destination. It stops at the first uncertain line,
survey or return to the show. One brief reminder can bridge to confirmed copy.

A credited free guide or sample offer with a repeated matching destination
can end before a separate partner deals link. The deals link needs its own
explicit promo-code and partner-support language. Keep neutral thanks between
the two cuts. For mixed lines, aligned word times can preserve the end of
the preceding conversation and a thank-you spanning two lines.

These comparisons never enter the audio
pipeline. Older cached decisions are reprocessed in memory from their model
ordinals when `protection_version` is missing or outdated. This leaves the
original files and model usage intact and needs no additional inference.

Use the same private labels as the cut scorer. Each case needs an artifact
path, segment checksum, and inclusive zero-based `remove` and `keep` ranges.
For mixed lines, optional `tokens` entries have the form
`["keep" or "remove", line, first_token, last_token]` with inclusive indices.
A case can pin the full `fingerprint` of a past review. Pinned cases require
the matching cached decision and transcript digest even with `--run`.

For production replay supply `--descriptions` with a private JSON object
mapping every episode ID (artifact filename without extension) to its
description. Missing IDs fail the case. Without the map, a case can carry
its own `description`. If neither is supplied, saved timestamp artifacts
use their original spans and other cases follow the transcript path.
The worker's high-confidence chapter cuts take priority in all three
plans, skip inference and transcript snapping, and fail if they exceed the
audio duration. The per-episode `source` records which route ran.

Run from the repo root. The first command scores cached decisions only.
The second sends any missing transcripts to the proxy. Add `--replay-v2`
to compare older version 1 artifacts with current boundary refinement.

```bash
python -m scripts.compare_shadow data/artifacts --cases "$LABELS" --descriptions "$DESCRIPTIONS"
python -m scripts.compare_shadow data/artifacts --cases "$LABELS" --descriptions "$DESCRIPTIONS" --run
```

The final JSON line summarizes each plan’s time-weighted precision and recall, lost show
seconds, unclassified seconds, usage and failures. Inspect the per-episode
differences against the baseline for both the raw plan (`shadow_only` and
`baseline_only`) and protected plan (`conservative_only` and
`baseline_only_vs_conservative`). Conflicting
timestamps count toward neither class. Missing costs are excluded, and sample
counts indicate coverage. Results include cached usage from the original runs.

`list_usd` estimates uncached API value using $2 per million input tokens
and $10 per million output tokens for [Sonnet 5.6](https://www.anthropic.com/claude/sonnet).
It does not measure a subscription charge or remaining quota. Shadow usage
is incremental because the ordinary detector still runs.

## Sponsor coverage after transcript review

The worker extracts the complete Partner Deals list before detection. It reads
blank-separated and HTML offers, deduplicates brands and saves bounded hints
in the detection artifact. Each hint can contain a brand, spelling variants,
offer, discount code and referral URL without query parameters.

The first Sonnet pass remains independent. On a locally timed transcript the
worker compares the protected cuts against each advertised brand. It can recover
a trimmed model proposal when an explicit sponsor introduction and sales copy
agree, or when a repeated brand, referral, commercial membership and price
corroborate each other. It checks short partner directory pitches separately
so host thanks can stay in the episode. The original review vetoes constrain
these additions.

Version 10 checks original Sonnet proposals for membership pitches that the
first boundary pass split or discarded. It requires corroborating sales cues
and checks timing, topic changes and vetoes. A funding disclosure or preview
can remain between separate signup and benefits cuts. A standalone host
referral with an explicit link and an adjacent discount can be removed
without extending the cut into the surrounding financial advice.

The targeted prompt asks Sonnet to compare speech-to-text sound-alikes with
the product, offer and spelled URL. The local checks recognize spaced initials
and spoken forms such as Built for Bilt and Element for LMNT. A credited
application or free sample pitch needs a repeated match and destination when
other sales cues are absent. A pause of up to four seconds is allowed between
a .com address and a policy issuer disclaimer.

Version 11 recognizes a Fora advisor read with an investor disclosure only
when the sponsor credit, investment and closing signup URL agree. It accepts
the spoken variant Forra. Club TWiT pitches can include a mistranscribed
club name or a list of programming benefits when the signup address confirms
the club. A short Patreon call can end before the host's donation caveat.
Repeated sponsor URLs can also confirm a matching promo code or a two-line
banking disclaimer without a follow-up request.

The coverage check records covered, partial, missing, mention_only or not_found
for each listed sponsor in model_info.production_review.sponsor_coverage.
These are transcript matches, not proof that all ads aired or were removed.
Repeated mentions spanning at least 20 seconds can warrant a closer look.
At most one follow-up request contains suspect sponsor hints and up to four
excerpts with original ordinals. It uses the same model and local proxy within
the original production deadline. An offer, URL, shared promo code or brand
discussion alone cannot authorize recovery. The follow-up records its own
usage and status. If it fails or times out the completed first pass survives.

The comparison CLI uses descriptions when supplied and saved hints otherwise.
Pinned historical reviews can replay local rules without network access.
A cached targeted answer requires the same excerpt and hint digest. An
uncached recovery status means a follow-up could not be replayed offline.
Run without a pinned fingerprint and with --run to request a fresh review.

## Production full-transcript review

Set `ADNIHILATOR_PRODUCTION_REVIEW=sonnet` on the worker to use the conservative
Sonnet plan for all jobs with a local Parakeet or Whisper transcript. This
includes membership appeals. Description timestamp jobs, external transcripts
and audio-only detection keep their existing routes. The production switch
is independent of shadow selection. Both use the local CLIProxyAPI credential
and Sonnet model route described above. Enabling production sends the same
numbered text through that route before rendering.

The existing detector must still succeed. Its plan is the fallback on a busy
slot, a 15-second deadline, a missing credential, oversized input, model or
validation errors, or an unsafe timeline. No cut can exceed 600 seconds and
the total cannot exceed a third of the recording. A valid empty plan keeps
the whole recording. Successful review replaces the baseline plan, including
where the two disagree. The same refinement and veto semantics apply as in
shadow protection version 11. Already protected intervals bypass further snapping.

The worker reports `sonnet` as the completion source on success. The local
detection artifact contains the chosen spans, original detector name and a
`model_info.production_review` entry. It records elapsed time and either the
fallback error class or the original intervals, model ordinals, protection
version and subscription usage estimate. Baseline API costs stay separate.
There is no second shadow request for a production attempt.

To roll back, unset `ADNIHILATOR_PRODUCTION_REVIEW` and restart the idle
worker. Preserve `ADNIHILATOR_SHADOW_MODE=all` for post-publication comparisons.
Already published episodes are unaffected by the switch.
