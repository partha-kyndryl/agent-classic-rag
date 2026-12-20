# Field notes: /corpus
Use these notes to choose where to search and what to verify. If they conflict with an article, trust the article.

## What this corpus is about
A snapshot of the English Wix Help Center for site owners, collaborators, and app users. It contains 5,599 files across nine top-level folders and 76 product subfolders. `site_building` covers editors, Studio, accessibility, and multilingual sites; `account_domains` covers billing, domains, and business email; `bookings_events` includes hotels, restaurants, and online programs. Other folders cover commerce, content and media, marketing and analytics, members and communities, apps and integrations, and CMS, forms, and developer features. Expect documentation, feature limitations, and known issues—not live account or incident data.

## Formats and structure
- Files are Markdown. YAML front matter includes `title`, `url`, `article_type`, and `wix_id`; the H1 repeats the title. Use `url` for the canonical source link and the filename stem for the document ID. Stems were unique in the scan. There are 3,696 `article`, 1,843 `feature_request`, and 60 `known_issue` files.
- Median length is about 1,460 characters, and 90% of files are about 5,700 characters or fewer. Read short articles in full. Longer guides often start with scope or prerequisites and end with FAQs, exceptions, or workarounds.
- The export flattens web formatting: tab names, labels, and steps can run together, as in `DashboardWix app`. Blank-line splitting is useful for previewing hits, not for determining section boundaries. Links and images may be absent even when the prose refers to them.

## Questions it can answer
- **Procedures and navigation:** How to perform a task and where a control or visitor-facing feature appears.
- **Eligibility and prerequisites:** Required apps, plans, permissions, or supported languages.
- **Limitations and feature availability:** Whether a product, editor, or platform supports a particular behavior.
- **Troubleshooting and workarounds:** Documented fixes, known issues, and alternatives.
- **Effects of settings or actions:** What changes, what remains available, and what to do before making the change.

## How to search it
1. **Start with product and task terms in titles and stems.** Use the likely product folder to narrow the first pass, then widen across `/corpus` if needed. Search distinctive names across the tree when the folder is unclear, especially for third-party apps. Rank title and body matches separately so the repeated H1 doesn't count twice.
2. **Search bodies for wording the title may omit.** Case-insensitive regex and short keyword combinations work well. Pair product or object terms with action, symptom, or UI terms. Try stems, alternate spellings, and optional whitespace; normalize nonbreaking spaces and curly punctuation. Don't require the whole question or every keyword to appear in one paragraph.
3. **Open the best candidate and verify scope.** Read short files in full. For longer files, read the opening, the complete relevant procedure or FAQ, and nearby notes and warnings. Check the editor, version, device, and audience before using a passage. If one article establishes a prerequisite or action order and another supplies the steps, verify both before combining them.
4. **Answer directly and cite each distinct source once.** Check notes for qualifications that affect eligibility or use, even when the main answer is already clear. Preserve required action order and exact UI labels. Add related steps or settings only when they help answer the question and are supported by the source.

## Pitfalls
- Similar titles and openings do not make instructions interchangeable. Wix Automations has guides for previous and new builders, and Editor X and Studio Editor guides can diverge after similar introductions. A product mention can mark an exclusion rather than coverage.
- Folders and slugs are imperfect classifiers. A Google Ads article can appear under email marketing; a slug can be more specific than its displayed title. Numeric suffixes don't establish revision order.
- Feature requests often document what is **not** supported; don't turn them into instructions. Known-issue files may contain only a heading. Don't infer missing steps, link targets, or current rollout status from the snapshot.
- A keyword hit may describe an owner setting when the question asks what a member or visitor sees. Read the surrounding text before assigning steps or effects to an audience.

Sample questions from the self-test, each with the document that answers it: /guides/self_test_questions.jsonl
