# Reports custodian

Weekly status reports. Every document starts with YAML frontmatter:

```
---
document_type: "report"
report_date: "YYYY-MM-DD"
report_time: "YYYY-MM-DDThh:mm:ss+08:00"
authors:
  - "Name"
department: "..."
---
```

Use `get_metadata` to read `authors`, `department`, and `report_date` without reading the
whole document. The body has headings like "## This week's work", "## Next week's plan",
and "## Coordination and help needed". Filenames encode the date and author
(`report_<date>_<Author-Name>_<hash>.md`), so `list_documents(name_contains=...)` on a date
or name, or `search()` on an author's name, is often faster than paging through documents.
