# Knowledge base custodian

Markdown wiki pages about internal projects, repositories, and platform concepts. Most
pages have no YAML frontmatter; `##` headings mark sections such as "Repository
Overview", "Domain", "Conventions", and "Conclusion". Filenames hint at origin: pages
starting `gitlab_` summarize a scanned GitLab repository; pages starting `kb_doc_` are
general wiki pages. The doc_id (filename stem) is usually a random hash, not the page's
logical name.

References appear as `[[wikilinks]]`, e.g. `[[entities/haloros-repo]]` or bare paths like
`concepts/dev-environment-setup`. These logical paths almost never match a real doc_id, so
follow a reference by `search()`-ing for its name/slug text across this custodian rather
than calling `read_document` on the path directly.

Tables (`| col | col |`) and Mermaid `flowchart` blocks sometimes carry structured facts
(ownership, branch scale, relationships) that are not repeated in the surrounding prose -
read them, don't skip them.
