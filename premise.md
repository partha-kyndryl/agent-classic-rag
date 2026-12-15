# CodingAgent Assignment: RAG vs. Agentic Retrieval — Tyson vs. Holyfield

## 1. Purpose: What the hell is Partha doing here?

Partha has a fundamental architectural objection to conventional Retrieval-Augmented Generation (RAG).

We take documents already organized to convey meaning, break them into chunks, build embeddings and indexes, retrieve selected fragments, and then ask an LLM to reconstruct enough context to answer correctly.

We subsequently introduce hybrid search, rerankers, contextual expansion, and other techniques to improve the retrieval process.

**Are we solving the original business problem, or solving problems introduced by our chosen architecture?**

Partha's hypothesis is that modern LLM agents can investigate original documents using search and file-reading tools, follow references, examine surrounding evidence, and determine whether they have sufficient information to answer.

This might eliminate substantial retrieval infrastructure while preserving or improving answer quality.

The hypothesis extends beyond accuracy to operational simplicity, document freshness, maintenance, and total cost of ownership.

**This experiment is intended to test that hypothesis, not prove it.**

We will compare two architectures:

- **Tyson — Classic RAG:** Chunk → Embed → Index → Retrieve → Answer.
- **Holyfield — Agent + Files:** One reasoning agent with multiple skills → MCP tools → Search and read original documents → Answer.

No agent-plus-vector-index configuration and no closed-book baseline in the initial experiment.

The winner must earn the decision through evidence. Neither contestant gets favorable treatment, and Tyson is explicitly prohibited from biting Holyfield's ear.

---

## 2. Definition of Done: What would achieve the hell Partha wants?

The assignment is complete when:

1. Both architectures are implemented and executable against identical source documents and evaluation questions.
2. Three related enterprise knowledge collections are exposed as separate logical custodians.
3. At least 30 questions are evaluated, with meaningful coverage of multi-document and cross-custodian reasoning.
4. Both implementations use the same LLM for answer generation, with comparable inference settings.
5. Every answer includes supporting source citations or an explicit indication that sufficient evidence was unavailable.
6. We have measured:
   - Answer correctness.
   - Evidence completeness and citation validity.
   - Unsupported or hallucinated answers.
   - Appropriate abstention.
   - End-to-end latency.
   - LLM calls, token consumption, and inference cost.
   - Cost per correctly answered question.
   - Infrastructure components and implementation effort.
7. A document-update experiment establishes how both architectures respond when an authoritative source changes.
8. All results, including failures, are preserved in reproducible machine-readable files.
9. A comparison report identifies the advantages, disadvantages, and likely operational trade-offs of both architectures.
10. The implementation runs using Partha's existing AWS environment without unnecessary infrastructure or persistent charges.
11. Temporary resources created for the experiment are cleaned up after results have been preserved.
12. The project is organized so the Agent + Files implementation could eventually become a standalone open-source project.

**The most important success criterion is not whether Agent + Files wins. It is whether we can make a defensible architectural decision using measured evidence rather than intuition.**

---

## 3. Datasets: What are we using, and why?

### Primary benchmark: EntLORE

Hugging Face:

https://huggingface.co/datasets/Akrin-scitix/EntLORE

Reference implementation and benchmark:

https://github.com/scitix/entlore

Research paper:

https://arxiv.org/abs/2608.10679

EntLORE contains 2,341 Markdown documents representing a coherent synthetic enterprise, along with 907 evaluation questions and gold-standard evidence.

The corpus contains three related collections:

| Collection | Documents | Simulated custodian |
|---|---:|---|
| Knowledge base | 794 | Knowledge Management |
| Weekly reports | 1,194 | Business/Operations Reporting |
| Incident records | 353 | Incident Operations |

These are source categories, not three independent companies or actual organizational departments. For this experiment, treat them as three independently managed knowledge domains.

### Why EntLORE?

- The collections describe one coherent enterprise environment.
- Questions can require information distributed across documents.
- The dataset includes explicit lookups, cross-fact reasoning, and latent organizational relationships.
- Gold answers and evidence references support repeatable evaluation.
- The documents are Markdown, avoiding PDF extraction, OCR, and unnecessary preparation work.
- The approximately 21 MB corpus is small enough for an inexpensive initial experiment.
- Its three collections provide a practical starting point for testing federated knowledge discovery.

Question tiers:

- L1: Explicit fact lookup — 469 questions.
- L2: Cross-fact reasoning — 204 questions.
- L3: Latent organizational reasoning — 234 questions.

The benchmark also includes verified-unanswerable questions.

**Important:** A question requiring multiple facts does not necessarily require multiple custodians. Inspect the gold evidence and select questions that genuinely require crossing collection boundaries wherever possible.

Do not invent cross-domain relationships to manufacture results.

### Dataset constraints

EntLORE uses the CC BY-NC-SA 4.0 license. Respect attribution and non-commercial/share-alike requirements.

Do not redistribute the complete corpus as part of the future open-source application without reviewing the license implications.

Use the benchmark's original question IDs, gold packets, and scoring semantics wherever practical.

Never expose gold answers or evidence pointers to either system during inference.

### Initial evaluation set

Target 30 questions:

- Approximately 5 direct lookups to establish baseline behavior.
- Approximately 20 cross-fact questions, prioritizing genuine cross-custodian evidence.
- Approximately 5 difficult latent-reasoning or unanswerable questions.

Adjust the distribution if necessary after inspecting the actual evidence annotations. Record the final selection rationale.

Keep the full source corpus accessible to both implementations rather than giving either system only the documents needed for the selected questions.

---

## 4. Description: Implementation approach

### Architecture A — Classic RAG (Tyson)

Implement a straightforward, credible conventional RAG pipeline.

Flow:

`Question → Retriever → Vector Index → Relevant Chunks → LLM → Answer`

Requirements:

- Read all three enterprise collections.
- Preserve document identifiers, filenames, source collection, and useful metadata.
- Use deterministic, configurable chunking with reasonable overlap.
- Generate embeddings and construct a local vector index using FAISS or Chroma.
- Retrieve top-k relevant chunks.
- Provide retrieved evidence to the LLM.
- Generate answers with source citations.
- Abstain when the available evidence is insufficient.
- Record retrieved chunks, similarity scores, prompts, tokens, latency, and cost.

Use sensible initial defaults, such as 800–1,000-token chunks, approximately 10% overlap, and top-k of 5–8. Make these configurable.

This should be a credible basic RAG implementation, not a deliberately weak straw man.

Do not introduce reranking, graph retrieval, query expansion, or sophisticated hybrid pipelines during the first experiment. Document these as potential improvements and limitations of the selected baseline.

### Architecture B — Agent + Files (Holyfield)

Implement Partha's definition of agentic retrieval.

Flow:

`Question → Coordinator → One Agent with Multiple Skills → MCP Tools → Original Documents → Answer`

There must be **one reasoning agent**, not multiple specialist agents.

The agent can load or invoke different skills based on the question.

Use three lightweight MCP servers or logically isolated MCP tool endpoints, representing the three knowledge custodians.

Each custodian exposes controlled access to its documents and metadata.

Minimum tool capabilities:

- Discover available knowledge domains.
- List documents within an authorized domain.
- Search filenames and document contents.
- Read complete documents or specified sections/ranges.
- Read metadata such as source, title, and modification/version information.
- Follow document references when resolvable.

Use filesystem search tools such as `rg` where appropriate.

Do not pre-chunk or embed the documents. Do not construct a vector index for this implementation.

The original documents remain the authoritative knowledge representation.

The agent should:

1. Interpret the question.
2. Identify potentially relevant custodians.
3. Search the appropriate sources.
4. Inspect relevant documents and surrounding context.
5. Follow references and investigate unresolved conditions.
6. Continue searching when available evidence appears insufficient.
7. Produce an answer grounded in cited sources.
8. Abstain or explicitly qualify its answer when necessary.

Bound the investigation by configurable limits on tool calls, reading volume, tokens, and elapsed time.

### Data Mesh principles

Apply these lightly, without creating a full Data Mesh platform.

Each custodian owns its documents and exposes standardized metadata and access tools.

The coordinator should not require every document to be copied into a centrally maintained semantic index.

Keep source ownership separate from the orchestration logic.

For this experiment, enforce simple allowlisted read-only paths and MCP permissions. Document how user-level authorization would work in a production environment, but do not build a complete enterprise identity system.

**The objective is a minimal, working proof of the architecture, not another infrastructure framework.**

---

## 5. AWS environment and cost constraints

Use Partha's existing AWS account and development environment.

Start by inspecting the currently configured AWS CLI profile, region, available Bedrock models, credentials, and existing resources.

Use read-only discovery initially.

Do not assume a particular account, model, or region is available without verification.

### Preferred deployment

- Python for the implementation.
- Amazon Bedrock on-demand inference for the LLM.
- The same Bedrock model for both architectures.
- A reasonably inexpensive model capable of reliable tool calling and multi-document reasoning.
- Local FAISS/Chroma for Classic RAG.
- Local Markdown files and lightweight MCP servers for Agent + Files.
- Existing AWS development environment for execution.
- S3 only if useful for preserving experiment outputs or sharing data between execution components.

Avoid EKS, ECS, RDS, OpenSearch, NAT gateways, provisioned model throughput, and persistent compute unless absolutely required.

Prefer the simplest setup that can run both experiments reproducibly.

### Cost controls

Before running the full evaluation:

1. Identify the model and current pricing.
2. Estimate inference and embedding costs.
3. Perform a five-question smoke test.
4. Record actual token consumption.
5. Revise the projected cost for the full evaluation.

Target a total experimental AWS spend below **$20**, excluding resources that already exist.

Implement a configurable application-level hard-stop budget, initially **$25**. Stop further paid calls when the conservative projected cumulative cost would exceed that threshold.

Do not treat AWS budget alerts as hard spending limits.

Cap retries, model calls, and tool usage. Log actual measured usage and clearly distinguish estimated costs from billed amounts.

If the environment cannot complete the experiment economically, stop and explain the constraint instead of provisioning expensive infrastructure.

Do not modify unrelated AWS resources, IAM policies, or existing workloads.

Track every resource created by the experiment so it can be removed safely.

---

## 6. Experimental protocol: Referee's scorecard

### Fairness rules

Both systems must use:

- The same source corpus and document versions.
- The same evaluation questions.
- The same answer-generation LLM.
- Comparable prompts for factuality, citation requirements, and abstention.
- The same answer-scoring criteria.
- The same execution environment as far as practical.

Allow architecture-specific behavior where necessary.

Classic RAG retrieves chunks through its index.

Agent + Files performs iterative investigation using search and reading tools.

Do not artificially constrain the agent to one search, since iterative investigation is the capability being tested.

Instead, record the additional inference and tool cost.

Do not provide the agent with question-specific hints, gold source identifiers, or knowledge of expected answers.

Use the same fixed question set for both systems, and preserve all raw outputs before scoring.

### Scoring

Measure:

| Metric | What it establishes |
|---|---|
| Answer correctness | Did the system answer correctly? |
| Evidence completeness | Did it find all necessary supporting information? |
| Citation validity | Do the referenced sources support the claims? |
| Unsupported claims | Did it introduce facts not established by evidence? |
| Abstention quality | Did it recognize insufficient information? |
| Latency | How long did the full answer take? |
| Token usage | How much model inference was required? |
| Cost per correct answer | What did useful work cost? |
| Retrieval/tool calls | How much investigation was required? |
| Operational complexity | What machinery was necessary to implement and operate it? |

Use deterministic comparison against gold answers where feasible.

For complex semantic answers, use the benchmark's published scoring protocol where practical. If an LLM judge is required, keep it independent of both implementations, blind it to architecture identity, and record its cost and rubric.

Do not equate a plausible answer with a correct answer.

Report results separately by question tier and by single-custodian versus cross-custodian evidence requirements.

Do not manufacture precision from a small sample. Report question counts alongside percentages.

### Failure analysis

For incorrect answers, identify the probable failure stage:

- Failed to discover the relevant custodian.
- Failed to locate the relevant document.
- Found the document but missed necessary evidence.
- Retrieved incomplete or misleading context.
- Found sufficient evidence but interpreted it incorrectly.
- Encountered conflicting or outdated information.
- Failed to abstain.
- Exceeded time or cost limits.

The goal is to understand *why* failures occurred, not simply which contestant lost.

---

## 7. Source freshness experiment

After completing the main comparison, perform one controlled document-update test.

Choose a source document used by an evaluation question.

Create an experimental copy and deliberately modify an authoritative fact, condition, or exception.

Ensure the change has an unambiguous expected effect on the answer.

For Classic RAG:

- Update the source.
- Run the required synchronization/reindex procedure.
- Confirm stale chunks have been removed or superseded.
- Measure the work, elapsed time, and cost.

For Agent + Files:

- Update the original file.
- Repeat the question.
- Measure the work and elapsed time required for the new information to appear in the answer.

Both systems must receive the same changed source.

Preserve the initial results and document the source modification.

Restore the experimental corpus afterward.

This test is intended to quantify freshness and maintenance differences, not assume one architecture will win.

---

## 8. Execution plan: Minimize work and token consumption

Implement in this order.

**Phase 1 — Environment and dataset**

Inspect AWS, verify model availability and costs, download EntLORE, understand its schema, identify the test questions, and establish the evaluation directory.

**Phase 2 — Tyson**

Implement Classic RAG, build the local index, run the five-question smoke test, then the 30-question evaluation.

Save every result and the index configuration before removing any temporary resources.

**Phase 3 — Holyfield**

Implement one agent with multiple skills and three MCP custodians.

Run the same five-question smoke test, then the same 30-question evaluation.

**Phase 4 — Freshness**

Perform the controlled document-update experiment against both architectures.

**Phase 5 — Referee**

Score the results, analyze failures, calculate costs, and prepare the comparison report.

**Phase 6 — Cleanup**

Preserve code, configuration, evaluation manifests, traces, results, and reports.

Remove only resources created for this experiment that are no longer needed.

Do not delete existing AWS infrastructure or original datasets.

Do not build a frontend, authentication portal, dashboard, distributed orchestration platform, CI/CD infrastructure, or reusable agent framework during this exercise.

Simple command-line execution is sufficient.

---

## 9. Expected project deliverables

Produce a repository structured approximately as follows:

```text
rag-vs-agentic-retrieval/
├── README.md
├── pyproject.toml
├── config/
│   └── experiment.yaml
├── data/
│   ├── README.md
│   └── selected_questions.json
├── classic_rag/
│   ├── ingest.py
│   ├── retrieve.py
│   └── answer.py
├── agent_files/
│   ├── coordinator.py
│   ├── agent.py
│   ├── skills/
│   └── mcp/
│       ├── knowledge_base.py
│       ├── reports.py
│       └── incidents.py
├── evaluation/
│   ├── run.py
│   ├── score.py
│   ├── freshness.py
│   └── report.py
├── results/
│   ├── classic_rag.jsonl
│   ├── agent_files.jsonl
│   ├── scores.csv
│   └── comparison.md
└── docs/
    ├── architecture.md
    ├── methodology.md
    └── findings.md
```

Adapt filenames where useful. Avoid unnecessary abstractions.

The README must let another developer reproduce the experiment using their own AWS credentials and the public dataset, subject to the dataset's license.

The comparison report must include a concise scorecard, measured operating costs, implementation complexity, and representative failures.

It must clearly distinguish observed findings from architectural hypotheses.

---

## 10. What we are NOT trying to establish

We are not trying to prove that:

- Vector databases are inherently bad.
- All document chunking destroys meaning.
- Agents always reason more accurately.
- Agentic retrieval requires no infrastructure.
- Traditional RAG cannot scale or be reliable.
- This implementation is production-ready.
- Agent + Files is universally cheaper or faster.

The experiment compares two concrete architectures under defined conditions.

It must not generalize results beyond what the evaluation supports.

We also recognize that a well-engineered conventional RAG implementation can use parent-document retrieval, hybrid search, metadata filtering, and other techniques.

Those alternatives are outside the initial experimental scope, but the report must acknowledge their relevance when interpreting the outcome.

---

## 11. Final decision criteria

After reviewing the evidence, answer these questions:

1. Which implementation produces more correct and fully supported answers?
2. Which is better at gathering evidence across multiple custodians?
3. Which fails more gracefully when information is incomplete?
4. Which returns fresh answers with less update/synchronization work?
5. Which costs less per correctly answered question?
6. Which requires fewer specialized infrastructure components?
7. Which is easier to diagnose when it answers incorrectly?
8. Under what workload conditions would we recommend one architecture over the other?

An architecture can be preferable even if it does not achieve the highest raw accuracy, provided it meets an acceptable quality threshold and offers compelling lifecycle advantages.

Conversely, operational simplicity cannot compensate for unacceptable correctness or reliability.

**The decision must be based on total business and engineering value, not retrieval benchmark performance alone.**

---

## 12. Instructions to CodingAgent

Treat this assignment as a hands-on engineering experiment.

Do not stop after producing an architecture proposal. Build and run the implementations, subject to available permissions and the cost limits above.

Reuse existing libraries where they genuinely reduce implementation work.

Avoid creating abstractions or frameworks merely because they might be useful later.

Use small, testable increments. Keep the implementations independently runnable.

Prefer the simplest solution that meets the experimental requirements.

Document decisions, assumptions, expenses, and limitations as you proceed.

If you discover a flaw in the proposed experiment, correct it and document the reasoning rather than silently changing the research question.

If AWS access, dataset access, model availability, or permissions block execution, report the specific blocker and retain the working code. Never claim measurements from runs that did not occur.

### Final instruction

Partha's interest began with a simple architectural paradox:

**Why do we break apart documents that already convey meaning, then spend substantial engineering effort reconstructing that meaning for an LLM?**

This experiment is our first attempt to investigate that question empirically.

Keep it small. Keep it reproducible. Keep it economical.

And above all, **let the evidence decide whether Tyson or Holyfield wins.**
