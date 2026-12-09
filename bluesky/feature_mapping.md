# Bluesky pilot: available fields and feature-set (c) mapping

Exploratory only. Public API (`https://public.api.bsky.app`, no auth), 10 handles, up to 200 feed items each, cached in `bluesky/raw/` (git-ignored). Code: `fetch.py` (fetch + cache + retry on 429/5xx), `inspect_fields.py` (field exploration, reads the cache only), `features.py` (pilot features -> `pilot_features.csv`, git-ignored). No scale collection has been done.

## Pilot accounts
The 10 handles are kept in a git-ignored local file (`handles_pilot.txt`; format in `handles_pilot.example.txt`, decisions D29). Here they are generic labels, with only what the mapping decisions need:

| Label | Self-applied `bot` label | What it shows for the mapping |
|---|---|---|
| Bot A | yes | declared news bot: a link in 100% of its posts, 0.6 h mean gap between items |
| Bot B | yes | repost-only: all 200 items are reposts and it has 1 post of its own, so text features are undefined |
| Bot C | yes | cross-poster: some posts backdated up to 33 days (`createdAt` vs `indexedAt`) |
| Bot D | yes | mirror bot: 72% of items are replies; `createdAt` up to 45 min off |
| Account E | **no** | self-described RSS bot without the label: a link in 100% of its posts |
| Accounts F, G | no | individuals: high reply and repost shares, hence high Twitter-style mention rate |
| Account H | no | individual with a single post (below the 20-item minimum) |
| Accounts I, J | no | organisations: I reposts and quotes heavily; J has a link in 98% of its posts (likely automated, not labelled) |

Each account needed 1 profile call and 2 feed calls (100 items per page, cursor). With a 0.5 s sleep before every call, no 429 was returned. I did not test the limits and saw no rate-limit headers in the one response I inspected.

## Fields available
**Profile (`getProfile`):** `did, handle, displayName, description, createdAt, indexedAt, followersCount, followsCount, postsCount, labels, associated {lists, feedgens, starterPacks, labeler, chat}, verification, pinnedPost, pronouns, website, links, status, avatar, banner`.
**Feed item (`getAuthorFeed`, `filter=posts_with_replies`):** `post, reason` (present for reposts: `app.bsky.feed.defs#reasonRepost` with the reposter and the repost's `indexedAt`; pinned posts arrive as `reasonPin` and are set aside by `fetch.py`), plus `opThreadPostCount/Index`.
**Post:** `uri, cid, author, record, embed, indexedAt` (server-set), `likeCount, repostCount, replyCount, quoteCount, bookmarkCount, labels, threadgate`.
**Post record:** `text, createdAt` (client-set), `langs` (68% of 1,801 feed items), `facets` (mention / link / tag with byte offsets), `tags`, `reply {root, parent}`, `embed`.

| Wanted | Where | Available? |
|---|---|---|
| reply | `record.reply` present | yes, structural |
| repost | feed item `reason` = `reasonRepost` | yes, structural; reposts have no text of their own |
| quote | `record.embed` of type `embed.record` or `recordWithMedia` | yes (not part of our features) |
| mentions | `facets[].features[]` of `app.bsky.richtext.facet#mention` (resolved to a DID) | yes, but see mapping note |
| links | facet `...#link`, or `embed.external` (link card) | yes (443 link facets and 798 external embeds across 1,801 feed items) |
| hashtags | facet `...#tag` and/or `record.tags` | yes (rare outside bots: 0 for the human accounts here) |
| timestamps | post `indexedAt` (server), `record.createdAt` (client), repost time `reason.indexedAt` | yes; **use `indexedAt`**: `createdAt` was up to 2,875,036 s (33 days) earlier for Bot C (backdated/bridged), 2,729 s (45 min) for Bot D, and at most 161 s for the other accounts |
| follower / following / post counts | `followersCount`, `followsCount`, `postsCount` | yes. `postsCount` does **not** include reposts (Bot B: 1 post, 200 reposts) |
| geo | none | **no** (0 of 1,801 feed items have any geo/location field) |

## The bot label: exactly how it appears
`getProfile` returns `labels: [...]`. A bot account has:
```json
"labels": [{"src": "<its own DID>", "uri": "at://<its own DID>/app.bsky.actor.profile/self",
            "cid": "bafyrei...", "val": "bot", "cts": "2024-11-22T14:46:26.468Z"}]
```
- **`val == "bot"`** is the automation label. It is a **self-label**: `src` equals the account's own DID and `uri` points at its own profile record. Older ones have `cts: "1970-01-01T00:00:00.000Z"` (no timestamp).
- In a search sample of 1,987 accounts (queries like "bot", "rss", "automated"), all 137 `bot` labels were self-applied; none came from a third-party labeler. Other values seen: `bridged-from-bridgy-fed-activitypub` / `-web` (self, bridged accounts), and third-party `porn`, `sexual`, `impersonation`. Without an `atproto-accept-labelers` header only Bluesky's default moderation labels are returned; I did not test community labelers.
- In the pilot: 4 of 4 labelled bots carry `val: "bot"` as a self-label; the 6 non-labelled accounts have `labels: []`, **including** Account E (an RSS bot that says so in its bio) and Account J (likely automated).

**Consequence for ground truth:** the label is owner-declared, so it covers only declared, mostly benign automation (news/RSS, cross-posters, mirrors); absence of the label does not mean human; malicious bots will not label themselves. Any evaluation would need other labelling (manual checks or declared-bot lists), and "labelled bot" vs "unlabelled" is not a human/bot ground truth.

## Feature-set (c) mapping and the decisions applied
Decisions (see `docs/decisions.md` D28): (1) `mention_rate` uses the Twitter-style definition, with `mention_rate_explicit` computed alongside for comparison; (2) `mean_tweet_len` and `has_geo_rate` are dropped for Bluesky; (3) every time feature uses server time: `post.indexedAt` for posts and replies, `reason.indexedAt` for reposts, never `record.createdAt`. The Bluesky feature set is therefore **14 features** (16 minus the two dropped). Code: `features.py` -> `pilot_features.csv`.

| # | Feature (Twitter pipeline) | Bluesky definition (as implemented) | Status |
|---|---|---|---|
| 1 | tweets_per_day | feed items (own posts, replies, reposts) per day over the 200-item span (span floored at 1 hour, as before) | computable |
| 2-3 | gap_mean_hours, gap_std_hours | gaps between consecutive item server times | computable |
| 4 | burstiness | (std - mean) / (std + mean) of those gaps | computable |
| 5 | retweet_rate | share of items that are reposts (`reasonRepost`) | computable; structural marker instead of "RT @" text; reposting is lighter on Bluesky |
| 6 | reply_rate | share of items that are the account's own post with `record.reply` | computable, exact |
| 7 | mention_rate | **Twitter-style**: share of items that are an own post with an explicit mention facet, **or** a reply, **or** a repost | computable by decision (below) |
| 7b | mention_rate_explicit (comparison column, not a model feature) | share of items that are an own post with an explicit mention facet (same denominator) | computable |
| 8 | url_rate | share of own authored posts with a link facet or `embed.external` link card | computable; link cards differ from t.co URLs in text; NaN for repost-only accounts |
| 9 | duplicate_text_rate | 1 - unique texts / posts among own authored posts | computable; Twitter included RT text, Bluesky reposts have none; NaN for repost-only accounts |
| 10 | mean_tweet_len | - | **dropped** (300-grapheme vs 140-character limit; not comparable, and it already encoded the human population on Twitter) |
| 11 | has_geo_rate | - | **dropped** (Bluesky posts carry no geotag; weight ~0.09 in the final model) |
| 12 | followers_per_friend | `(followersCount + 1) / (followsCount + 1)` | computable |
| 13 | statuses_per_follower | `postsCount / (followersCount + 1)` | computable; `postsCount` excludes reposts, Twitter's `statuses_count` included retweets |
| 14-16 | hour_entropy, max_6h_share, active_hours | UTC hour histogram of a fixed random sample of up to 100 items' server times (same code and seed as the main pipeline) | computable |

**Why the Twitter-style `mention_rate`.** In our Twitter data 87% (genuine) and 83% (E13) of tweets with an `@mention` were replies or "RT @..." text; Bluesky writes neither into the text. Counting a reply or repost as mentioning reproduces what the Twitter feature measured, at the cost of making it partly redundant with `reply_rate` and `retweet_rate`. The explicit-only column shows how large the difference is. Pilot values (Twitter-style vs explicit): Account I 0.85 vs 0.24, Account G 0.78 vs 0.03, Account F 0.78 vs 0.005, Account J 0.23 vs 0.09, Bot D 0.72 vs 0, the three link/RSS bots (A, C, E) 0.00-0.06 vs 0; the repost-only Bot B 1.00 vs 0 (every item is a repost).

**Scoring:** the 16-feature Twitter model cannot be applied to this 14-feature set, so a 14-feature model was retrained on Twitter and used for an aggregate-only sanity check (decisions D30; per-account scores are kept local, D29).

## Edge cases seen in the pilot
- Repost-only accounts (Bot B: 200 reposts, 1 own post): text features (mention, link, hashtag, length, duplicates) are undefined; the Twitter pipeline's 20-tweet minimum would count reposts like retweets.
- Accounts with almost no posts (Account H, 1 post) fall below the 20-item minimum.
- Backdated/bridged posts make `createdAt` unreliable for timing features; use `indexedAt`.
- A one-feed filter was used (`posts_with_replies`); other filters would change the reply and repost shares.

## Caveats before any scale-up
- Platform and era differ (Twitter 2012-2015 vs Bluesky now), as do bot types: the training bots are spam accounts, the pilot's labelled bots are benign automation. A Twitter-trained model's scores on Bluesky are not validated.
- The pilot is 10 hand-picked accounts, so rates above are illustrative, not representative.
- The public figures and organisations are public accounts used only for this schema check; scale collection should decide how to sample and store account data before anything larger is run.
