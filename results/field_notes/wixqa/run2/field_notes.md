# Field notes: /corpus

Use these cues to find and verify answers in the Wix Help Center snapshot. If the notes and an article disagree, trust the article.

## What this corpus is about

The corpus contains 5,599 documents in 76 leaf folders across nine areas: accounts/domains, apps/integrations, bookings/events (including hotels and restaurants), CMS/development (including Forms), commerce, content/media, marketing/growth, members/community, and site building. The largest branches are `site_building`, `commerce`, and `bookings_events`. The snapshot covers setup, troubleshooting, product limits, known issues, and feature requests.

## Formats and structure

- Files are UTF-8 Markdown. Each starts with `---`-delimited front matter containing `title`, `url`, `wix_id`, and `article_type`, followed by an H1 repeating the title. Use the filename stem as the document ID, not `wix_id`; `url` points to the Wix support source. Types are `article` (3,696), `feature_request` (1,843), and `known_issue` (60).
- Most files are short: the median is about 1,460 characters, and 90% are at or below 5,701. How-tos often open with scope or prerequisites and end with FAQs.
- Subheadings, numbered steps, and interface tabs often survive as plain text. Joined labels such as `DashboardWix app` can mark separate workflows. Former tables may run entries together; icons and link targets can be missing. Blank lines are useful for locating passages, but don't necessarily mark complete sections.

## Questions it can answer

- **Procedures and UI paths:** Where to find a setting and what steps to follow for the relevant platform or product version.
- **Availability and limits:** Whether a capability exists, what a limit affects, and what remains available.
- **Effects and prerequisites:** What changes when an action is taken, what must happen first, and whether the prerequisite has its own guide.
- **Troubleshooting:** Which checks apply to a specific symptom, error, or setup stage.
- **Behavior and defaults:** How settings interact, what carries over, and where exceptions or overrides apply.

## How to search it

1. **Use stems and paths to narrow the first pass.** Recursively enumerate `*.md` and shortlist by product and a distinctive task or feature term. Try related filename terms when the user's wording may not match. A clear product branch is a useful starting point, but widen the search if hits are weak. Compare front-matter titles and types when several files look similar. Include `feature_request` for availability questions.
2. **Search candidate bodies for the decisive wording.** Split on blank lines and match case-insensitive phrases, synonyms, or terms close together. The answer may sit inside a setup guide whose title never mentions the behavior in question. Print the stem and matching paragraph, then inspect surrounding paragraphs or character windows when text is flattened. Normalize whitespace and smart punctuation as needed; strict word boundaries can miss joined labels.
3. **Verify scope before answering.** Read short hits in full. In long files, check the opening scope, the complete relevant procedure or explanation, nearby notes, and any FAQ that qualifies it. Confirm the platform, editor, or product version. A title or contents list is not evidence for a step.
4. **Cite the stem that supports the answer.** If a related guide supplies a separate procedure, verify it independently and cite it too. Lead with the requested fact; add steps only when they help answer the question.

## Pitfalls

- Identical titles and similar wording do not make articles interchangeable. The two “Wix Automations: Troubleshooting Wix Automations” articles cover different builders. Studio Editor and Editor X may differ, and some articles contain both new and old workflows. Check labels and scope before combining instructions.
- Folder labels are clues, not guarantees: a Google Ads disapproval guide sits in `email_marketing`, and `Event Tracking by Service` is in `bookings_events/general`. Preserve numeric suffixes in document IDs.
- A feature request describes desired behavior, not necessarily an available setting. Read the statement of current support rather than the request title or voting boilerplate. A title-only known issue does not establish that an incident is ongoing; this snapshot is not a live status feed.

Sample questions from the self-test, each with the document that answers it: /guides/self_test_questions.jsonl
