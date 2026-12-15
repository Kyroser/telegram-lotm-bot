# Lord of the Mysteries — automated Telegram channel

A fully automated, **zero-cost** content pipeline for a Persian *Lord of the Mysteries*
fan channel. It collects fresh LotM material from free sources every day, scores and
de-duplicates it, rewrites it into fluent Persian with a free LLM, mixes in curated
lore/quiz posts, and publishes roughly 20 posts per day from GitHub Actions.

No server, no paid API, no credit card. State lives in the repository as JSON, so
restarts and workflow runs never re-post the same thing.

---

## How it works

```
GitHub Actions (cron)
        │
        ├── collect  (once a day, ~03:50 Tehran)
        │     ├── sources: Reddit · Fandom · YouTube · Google/Bing News · Trends
        │     ├── score + de-duplicate + keyword filter
        │     ├── local lore bank: pathway / character / trivia / quiz
        │     ├── LLM: Gemini → Groq fallback, glossary, spoiler classification
        │     ├── spoiler cap + daily mix + slot planning
        │     └── write data/queue.json + data/state.json  → commit
        │
        └── publish  (every 15 minutes)
              ├── pick due posts from queue.json (max 2 per run)
              ├── render Telegram HTML, escape, ≤4096 chars, tag-safe split
              ├── send message / photo / native quiz poll
              └── update queue.json + state.json  → commit
```

If the LLM is unavailable or the daily quota is used up, the channel still gets
lore, character, trivia and quiz posts. If a source is blocked, the rest keep
working. A failed source never breaks the run.

---

## Features

- **Free sources only**
  - Reddit: PRAW when credentials exist, otherwise public `.rss` feeds
  - Fandom: MediaWiki API (recent changes + random pages), multiple domain candidates
  - YouTube: channel RSS, auto-discovery of LotM channels via search HTML
  - News: Google News RSS and Bing News RSS
  - Google Trends: daily RSS, optional `pytrends` momentum
  - X/Twitter: disabled by default (official API is not free); any RSS bridge can be plugged in
- **Trend-aware ranking** — engagement, recency, keyword relevance, negative keywords,
  title-similarity de-duplication, daily trend boost.
- **Content variety** — news, fan discussion/theory, memes & fan art, videos, wiki lore,
  pathway of the day, character of the day, trivia, native quiz polls.
- **Spoiler safety** — every post is classified `none` / `anime` / `novel`. Anime and
  novel posts get a Persian warning badge and `<tg-spoiler>` wrapping; a daily cap limits
  novel spoilers.
- **LLM reliability** — Gemini free tier with Groq fallback, JSON-mode answers, strict
  validation, glossary-consistent Persian names, retries/backoff, per-provider daily
  quota persisted in state.
- **Telegram correctness** — HTML parse mode, escaping, source credit link, 4096-char
  chunking that never breaks tags or spoilers, optional photo with safe fallback,
  flood-limit handling, admin failure alerts.
- **Safe scheduling** — local timezone (default `Asia/Tehran`), active hours, minimum gap,
  jitter, max posts per run, stale-post protection, carry-over of a few unpublished posts.
- **Operable** — one CLI (`python -m bot ...`), dry-run mode with an HTML preview,
  persistent seen-cache, structured logs, unit tests, CI.

---

## Requirements

- Python 3.11+ (3.12 works)
- A Telegram bot token (free, from [@BotFather](https://t.me/BotFather))
- A Telegram channel where the bot is an administrator
- A free Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey)) — recommended
- Optional: a free Groq API key as fallback
- Optional: Reddit script-app credentials (RSS works without them)

---

## Quick start (local)

```bash
git clone <your-repo-url> telegram-lotm-bot
cd telegram-lotm-bot

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env, then:
set -a; source .env; set +a

# 1. Check the config and the Telegram connection
python -m bot validate

# 2. Build today's queue without sending anything
python -m bot collect --dry-run --limit 6
#    prints the posts and writes data/preview_YYYY-MM-DD.html

# 3. Build the real queue and commit the state files
python -m bot collect

# 4. Send the next due posts (respects active hours)
python -m bot publish --dry-run
python -m bot publish
```

`python -m bot collect` refuses to rebuild an existing day unless you pass `--force`.
This is what prevents double posting when a workflow is retried.

---

## GitHub Actions setup (the free hosting)

1. Push the project to a GitHub repository.
2. **Settings → Secrets and variables → Actions → New repository secret:**

   | Secret | Required | Purpose |
   | --- | --- | --- |
   | `TELEGRAM_BOT_TOKEN` | yes | Bot token from BotFather |
   | `TELEGRAM_CHANNEL_ID` | yes | `@username` or numeric `-100...` |
   | `TELEGRAM_ADMIN_CHAT_ID` | recommended | Your chat id, for failure alerts |
   | `GEMINI_API_KEY` | yes* | Primary LLM |
   | `GROQ_API_KEY` | optional | Fallback LLM |
   | `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET` | optional | Better Reddit access |
   | `REDDIT_USER_AGENT` | optional | e.g. `linux:lotm-bot:1.0 (by /u/you)` |

   \* At least one LLM key is needed for news/discussion/video/wiki posts. Without one the
   bot still publishes local lore, trivia and quiz posts.

3. **Settings → Actions → General → Workflow permissions** → *Read and write permissions*.
   Without this the state commit-back step fails.
4. **Actions → Collect daily queue → Run workflow** once, with `dry_run` left off.
   Check the log and the committed `data/queue.json`.
5. **Actions → Publish from queue → Run workflow** with `dry_run = true` first, then for real.
6. That's it. Scheduled runs take over:
   - collect: `20 0 * * *` UTC = **03:50 Asia/Tehran**
   - publish: `*/15 * * * *` UTC = every 15 minutes

GitHub's scheduler can be delayed by 5–30 minutes under load. The design tolerates this:
collection happens long before the active window, and publishing sends late posts on the
next run (within `schedule.max_delay_hours`).

### Why state is committed

`data/state.json` stores seen URLs, topic cooldowns, LLM quota usage and small caches.
`data/queue.json` stores the prepared posts. Both are committed after each run by the
workflow (with `contents: write`, `fetch-depth: 0` and a rebase retry). Both workflows
share the concurrency group `lotm-state`, so they never race.

If you fork the repo, keep those two files — they are the bot's memory.

---

## CLI reference

| Command | What it does |
| --- | --- |
| `python -m bot validate` | Validate config, token, channel and admin rights |
| `python -m bot collect [--dry-run] [--limit N] [--force]` | Fetch, rank, generate and queue today's posts |
| `python -m bot publish [--dry-run] [--limit N]` | Send due posts (default max 2 per run) |
| `python -m bot preview [--limit N]` | Print the pending queue as it will look in Telegram |
| `python -m bot status` | Queue/state/quota summary as JSON |
| `python -m bot test-telegram [--admin] [--dry-run]` | Send a test message |
| `python -m bot alert "text"` | Send a message to the admin chat |

Global flag: `--config path/to/config.yaml` (or env `LOTM_CONFIG`).
Environment switch: `DRY_RUN=true` makes every command a dry run.

---

## Configuration

Everything lives in [`config.yaml`](config.yaml). Secrets are **never** in the file — they
come from the environment (`${ENV_VAR}` expansion is supported).

| Section | Key options |
| --- | --- |
| `channel` | `id`, `timezone`, `signature` (footer) |
| `schedule` | `posts_per_day`, `max_per_run`, `active_hours`, `grace_minutes`, `min_gap_minutes`, `jitter_minutes`, `max_delay_hours` |
| `content` | `allow_photos`, `link_preview`, `max_text_chars`, `max_novel_spoilers_per_day`, `wrap_anime_spoilers`, `default_hashtags`, `mix` |
| `sources.reddit` | subreddits, listings, limits, age, weight |
| `sources.fandom` | base URLs, recent changes, random pages, limit |
| `sources.youtube` | channels (or empty for auto-discovery), queries, refresh |
| `sources.news` | Google/Bing toggles, queries, age |
| `sources.twitter` | disabled by default; `rss_urls` accepts any bridge |
| `sources.trends` | geo, keywords, RSS / pytrends, boost |
| `keywords` | `strong`, `weak`, `negative` |
| `llm` | `provider`, `fallback`, models, temperature, `daily_limit`, cache, retries |
| `telegram` | admin alerts, quiet hours behaviour, min gap between posts |
| `logging` | level |
| `paths` | state, queue, glossary, lore |

`content.mix` should sum to `posts_per_day`; if it doesn't, the planner scales it to the
target automatically (quizzes are the last thing to be dropped).

---

## Spoiler model

| Level | Meaning | Rendering |
| --- | --- | --- |
| `none` | Premise only: Tingen, Klein is a history student, Beyonders exist | Normal post |
| `anime` | Covered by the donghua and early arcs | `⚠️ اسپویلر سطح انیمه/دانگهوا` + hidden body |
| `novel` | Anything later, including endings and late identities | `⚠️ اسپویلر رمان` + hidden body |

The LLM classifies each item and must keep the body below the chosen level. Source
metadata can only *raise* the level, never lower it. If the model is unsure it must pick
the safer (higher) level. `content.max_novel_spoilers_per_day` caps how many novel-level
posts go out per day.

---

## LLM details

- **Gemini** (`gemini-2.5-flash`, fallback `gemini-2.0-flash`): REST `generateContent`,
  `responseMimeType=application/json`, safety settings tuned for fiction.
- **Groq** (`llama-3.3-70b-versatile`): OpenAI-compatible chat completions, JSON object mode.
- Responses are parsed and validated locally (`hook_title`, `body`, `spoiler_level`,
  `hashtags`). Short, empty, truncated or malformed answers are rejected and the next
  provider is tried. Nothing unvalidated is ever published.
- The glossary in `data/glossary.json` pins Persian spellings (کلاین مورتی، مسیر احمق،
  باشگاه تاروت، ...). Add your preferred spellings there.
- Daily quota is counted per provider in `data/state.json` (`llm.daily_limit`, default 80).
  When a key returns a daily-limit error the provider is marked exhausted for the day.

Recommended free-tier setup: Gemini as primary, Groq as fallback. Both are free without a
credit card; quotas change over time, so check the provider pages if you increase
`posts_per_day`.

---

## Local content bank

`data/lore.json` contains hand-written Persian material so the channel never goes silent:

- 22 pathways (sequence 9, notable characters, beginner-friendly summary)
- 13 characters
- 12 trivia entries
- 11 quiz questions with correct answers and explanations

Each topic has a cooldown (18–40 days depending on kind) tracked in state. Quizzes are
sent as native Telegram quiz polls, not as text.

---

## Project structure

```
bot/
  cli.py            command line entry point
  collect.py        daily pipeline: fetch → score → generate → plan → queue
  publish.py        scheduled publisher
  config.py         config loading + env expansion + validation
  state.py          state.json and queue.json persistence
  scoring.py        ranking + title-similarity de-duplication
  scheduler.py      timezone-aware slot planning
  utils.py          HTTP, feeds, text, retry, atomic JSON
  models.py         RawItem / QueuePost / SourceResult
  logging_setup.py  console logging
  sources/          reddit, fandom, youtube, news, twitter, trends
  llm/              gemini, groq, prompts, glossary, quota, fallback chain
  content/          lore bank, local builders, mix planner
  telegram/         Bot API client, HTML rendering/splitting, alerts
data/
  lore.json         curated Persian lore/trivia/quiz
  glossary.json     Persian transliteration glossary
  state.json        persistent memory (seen items, quota, cooldowns)
  queue.json        prepared posts
.github/workflows/
  collect.yml       daily queue build
  publish.yml       15-minute publisher
  tests.yml         unit tests on push
tests/              offline unit tests
```

`docs/` is git-ignored: it holds local notes such as the Persian setup guide.

### Adding a source

1. Subclass `BaseSource` in `bot/sources/` and implement `fetch()` returning `RawItem`s.
2. Register the class in `bot/sources/__init__.py`.
3. Add a `sources.<name>.enabled` block in `config.yaml`.

Each source runs in its own thread with a timeout and is isolated from failures.

---

## Tests

```bash
python -m unittest discover -s tests -v
python -m compileall -q bot
```

The tests are offline: they cover URL/text utilities, scoring and dedupe, slot planning,
mix scaling/interleaving, HTML escaping and tag-safe splitting, LLM answer validation,
local post builders, and state/queue persistence.

---

## Troubleshooting

| Symptom | Likely cause / fix |
| --- | --- |
| `TELEGRAM_BOT_TOKEN is missing` | Secret not set, or workflow doesn't pass it. Re-check the secret name. |
| `The bot is not an administrator` | Add the bot to the channel as admin with *Post messages*. |
| `chat not found` | Wrong `TELEGRAM_CHANNEL_ID`; prefer the numeric `-100...` id. |
| State commit step fails | Enable *Read and write* workflow permissions; branch protection may block the bot. |
| Nothing is published | Outside active hours, empty queue, or all posts stale. Check `python -m bot status`. |
| `No posts were prepared` | All sources blocked and LLM keys missing. Check the Actions log per source. |
| Gemini 429 | Free-tier limit reached; the bot falls back to Groq and then to local posts. |
| A source is always empty | Reddit/YouTube may block datacenter IPs; check the log and keep other sources on. |
| Posts duplicate | `data/state.json` wasn't committed; restore write permissions and re-run. |
| Scheduled workflow doesn't run | GitHub's scheduler is best-effort and can be delayed or silent; 60 days of inactivity also disables schedules. | Check the run list for `schedule` events; trigger manually (`gh workflow run "Publish from queue"`) or keep a bridge trigger while investigating. |

The Persian setup guide is kept locally in `docs/SETUP_FA.md` (the folder is git-ignored).

---

## Notes and limits

- This is a fan project. Do not republish long excerpts from the novel, the official
  translation, the wiki or fan art without permission. The prompts explicitly forbid
  copying, and fan art posts include a credit line — still, respect creators.
- The bot never invents news: it attributes claims to the publisher and labels rumors and
  fan theories as unconfirmed.
- GitHub Actions schedules are best-effort; expect occasional delays.
- Keep the repository's Actions usage reasonable. Public repositories get free minutes;
  private repositories have a monthly free quota (the 15-minute job is lightweight, but
  it still counts).


---

## Upgrade features (v3 schema)

- New modules: `bot/images.py` (source image -> `data/images/images.json` -> optional
  Pollinations AI -> `needs_image`), `bot/admin.py` (`getUpdates` commands, photo replies,
  approval mode, reaction/poll feedback), `bot/content/editorial.py` (daily plan +
  feedback-aware mix), `bot/trending.py` (Reddit/news/YouTube velocity + breaking posts),
  `bot/report.py` (daily Persian admin report, rolling `data/reports/`), `bot/llm/facts.py`
  (facts blacklist checks).
- Persona lives in `data/persona.md` and is included in every LLM prompt; recent post
  openings are passed from `data/state.json`. Local lore posts are longer (~800-1400
  chars) and there are new formats (`if_liked`, `top5`, `this_day`, `mini_theory`,
  `versus`, `sequence_ladder`, weekly `poll`).
- LLM quota manager prioritizes writing > QC > planning > report; QC pass and editorial
  plan/report suggestions are optional and skip cleanly when quota is low.
- Admin chat commands: `/status`, `/queue`, `/skip ID`, `/now ID`, `/pause`, `/resume`,
  `/preview ID`, `/note text`, `/ok ID`. Photo replies use caption `#ID` or reply to the
  image request message. Enable approval with `admin.approval_mode: true`.
- New CLI: `python -m bot report [--dry-run]` builds/sends today's report (also sent
  automatically after `report.time`, default 23:30 local, inside publish).
- Workflows commit `data/reports` alongside state/queue; retry/rebase logic unchanged in
  spirit (shared `lotm-state` concurrency). Old state/queue files auto-migrate
  (`schema_version` added).
- Tests cover the new features with the same offline command:
  `python -m unittest discover -s tests -v` (63 tests).
