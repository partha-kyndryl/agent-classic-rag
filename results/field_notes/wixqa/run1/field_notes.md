# Field notes: /corpus
Use these notes to choose where to search. Verify the answer against the source text; if these notes and the corpus disagree, trust the corpus.

## What this corpus is about
This is a snapshot of the English Wix Help Center: procedures, product explanations, troubleshooting, feature requests, and known issues. Nine top-level folders cover accounts/domains, app integrations, bookings/events, CMS/development/forms, commerce, content/media, marketing, members/community, and site building. The 76 product folders are useful starting points, not strict subject boundaries. This is product support documentation, not a source tree or a live status feed.

## Formats and structure
- All 5,599 files are UTF-8 Markdown. Each has YAML front matter (`title`, `url`, `wix_id`, `article_type`) and an H1 repeating the title. The filename stem is unique: use it to identify the document and the front-matter URL to link to it.
- Most files are short enough to read in full: the median is about 1,500 characters, and 90% are under 5,800. Some known issues have no body.
- The export often joins headings, tabs, bullets, and steps into strings like `Save.Step 2` or `DashboardWix app`. Expect nonbreaking spaces, long paragraphs, and references to screenshots, icons, or links that are missing from the export.

## Questions it can answer
- **Procedures and navigation:** Which interface to open, which controls to use, and which steps apply to the user's starting point.
- **Availability, prerequisites, and limits:** Whether a feature is supported, what it requires, and what remains available when a limit is reached.
- **Product and version differences:** Which instructions apply to a given editor, app, or builder, and how settings interact across scopes.
- **Troubleshooting:** Which checks, conditions, and remedies Wix documents for a symptom.

## How to search it
1. **Start with product and task terms in stems and titles.** Use `Path.rglob('*.md')` or `find` to shortlist candidates. Try related task words rather than requiring the entire question to match. Check the front-matter title as well as the stem; either can omit a useful search term. Boost likely folders without excluding the rest of the corpus.
2. **Search body text for exact labels, symptoms, limits, or prerequisites.** Casefold and normalize whitespace and punctuation. Try several short phrases or distinctive tokens, and search globally if the likely folder misses. Print numbered paragraphs or bounded character windows around hits; a single exported line may contain several steps.
3. **Read enough to select the right branch.** Read short candidates in full. In long guides, check the opening scope, the complete relevant procedure or tab, and any ending FAQs or caveats. Match the user's starting state and interface before extracting steps.
4. **Cross-check availability and setting behavior.** Search for both support guides and feature requests; read the request body for status updates. When a task depends on a general rule such as inheritance or overrides, consult the guide for that rule as well as the task-specific article.
5. **Answer the question first and cite each source once.** For a yes/no question, give the conclusion and the condition or caveat that matters. Add a click path when asked where or how, but don't turn a narrow availability or behavior question into a full tutorial.

## Pitfalls
- A `feature_request` label or `request` stem does not mean the feature is still unavailable. Look for an explicit status update and distinguish a narrow limitation from a product-wide one. An empty known-issue body establishes neither current status nor a fix.
- Identical titles can cover different interfaces: the two Wix Automations troubleshooting articles cover different builders. Verify scope using the body, stem, or URL, and keep dashboard, editor, live-site, and mobile steps separate.
- Generic feedback and voting copy are weak matches. Flattened tabs can make alternate paths look like consecutive steps. Don't infer missing icon labels or screenshot details from the export.

Sample questions from the self-test, each with the document that answers it: /guides/self_test_questions.jsonl
