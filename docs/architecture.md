# Architecture

Both engines share one core (`src/petition_triage/common`): the Pydantic schemas, the
policy file, the deterministic checks and the trace verifier. Only orchestration differs,
so any difference in behaviour comes from the framework.

## LangGraph

```mermaid
flowchart TD
    S([START]) --> C["classify<br/>LLM"]
    C -. "Command(goto)" .-> ED
    C -. "Command(goto)" .-> CT
    C -. "Command(goto)" .-> LD

    subgraph ED["exam_deferral subgraph · rules ED-1 to ED-5"]
        direction TB
        D["draft<br/>LLM specialist"] --> R["rule_check<br/>Python"]
        D --> Q["substance_check<br/>LLM critic"]
        R --> V{"verdict<br/>joins both branches"}
        Q --> V
        V -. "issues and fewer than 2 revisions" .-> D
    end

    subgraph CT["credit_transfer subgraph · rules CT-1 to CT-5"]
        CTN["same topology"]
    end

    subgraph LD["late_course_drop subgraph · rules LD-1 to LD-4"]
        LDN["same topology"]
    end

    ED --> H
    CT --> H
    LD --> H
    H[/"human_review<br/>interrupt(): run frozen in SQLite"/]
    H -. "reject + feedback" .-> ED
    H -. "reject + feedback" .-> CT
    H -. "reject + feedback" .-> LD
    H -. "approve or edit" .-> F["finalize<br/>Python: checks + FinalDecision"]
    F -. "breaks a rule: not issued" .-> H
    F --> E([END])

    classDef llm fill:#e0e7ff,stroke:#4f46e5,color:#1e1b4b
    classDef py fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef human fill:#fef3c7,stroke:#d97706,stroke-width:3px,color:#78350f
    class C,D,Q llm
    class R,V,F py
    class H human
```

Purple is an LLM call, green is plain Python, and amber is the human pause. Dotted arrows
are conditional. `rule_check` and `substance_check` run in parallel in the same superstep.

The version generated from the compiled graph, with all three subgraphs expanded, is in
[`diagrams/langgraph_auto.mmd`](diagrams/langgraph_auto.mmd).

## CrewAI

```mermaid
flowchart TD
    S(["@start"]) --> C

    subgraph FLOW["PetitionFlow · @persist to SQLite"]
        subgraph TC["Triage Crew"]
            C["classify_petition<br/>LLM"]
        end
        C --> RC{"@router<br/>route_category"}
        RC -. exam_deferral .-> DE["exam_deferral_desk"]
        RC -. credit_transfer .-> DC["credit_transfer_desk"]
        RC -. late_course_drop .-> DL["late_course_drop_desk"]
        DE --> T1
        DC --> T1
        DL --> T1

        subgraph SC["Specialist Crew · sequential"]
            T1["draft_decision<br/>LLM specialist"] --> G{"Task Guardrail<br/>Python"}
            G -. "fails, budget left: retry" .-> T1
            G -- passes --> T2["critique_decision<br/>LLM critic"]
        end

        T2 --> CG{"@router<br/>critic_gate"}
        G -. "fails, budget spent" .-> CG
        CG -. "issues and fewer than 2 revisions:<br/>back to the same desk" .-> T1
        CG -. needs_review .-> H[/"human_review<br/>@human_feedback: flow frozen in SQLite"/]
        H --> RR{"@router<br/>route_review"}
        RR -. "reject + feedback:<br/>back to the same desk" .-> T1
        RR -. decided .-> F{"@router finalize<br/>Python: checks + FinalDecision"}
        F -. "review_again: breaks a rule" .-> H
    end
    F -. issued .-> E([End])

    classDef llm fill:#e0e7ff,stroke:#4f46e5,color:#1e1b4b
    classDef py fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef human fill:#fef3c7,stroke:#d97706,stroke-width:3px,color:#78350f
    class C,T1,T2 llm
    class RC,G,CG,RR,F py
    class H human
```

CrewAI's own interactive plot of the Flow is in
[`diagrams/crewai_flow.html`](diagrams/crewai_flow.html). Open it in a browser. It shows Flow
methods only, so the crews inside appear in the diagram above.

## State and reducers

| Key | Written by | Merge rule | Why |
| --- | --- | --- | --- |
| `findings` | `rule_check` and `substance_check`, in the same superstep | `operator.add` | Two parallel writers need a reducer, or LangGraph raises `InvalidUpdateError` |
| `draft`, `revision`, `human_feedback` | one node at a time | last write wins | Only the current value matters, and old drafts are in the trace |
| `petition_type` | `classify` only | last write wins | No other node writes it, so a reject cannot reclassify |

A specialist subgraph declares a narrower input schema that omits `findings` and `revision`.
They start empty each round, which gives every human reject a fresh revision budget. It also
stops the parent's `operator.add` from appending findings it already holds.

## Required behaviour and where it lives

| Requirement | LangGraph | CrewAI |
| --- | --- | --- |
| Adaptive routing | `classify` returns `Command(goto=...)` | `@router route_category` |
| Deterministic check | `rule_check` node | Task Guardrail on `draft_decision` |
| LLM substance check | `substance_check` node | `critique_decision` task |
| At most 2 revisions | `verdict` | `critic_gate` plus `guardrail_max_retries`, one shared budget |
| Pause for a person | `interrupt()` with `SqliteSaver` | `@human_feedback` with `PauseForReviewer` and `SQLiteFlowPersistence` |
| Reject without reclassifying | `Command(goto=petition_type)` | `route_review` returns the stored category |
| Structured output | `checks.finalise` builds `FinalDecision` | the same function |
| Telemetry | tags and metadata on each LLM call, JSONL trace | JSONL trace with the same event names |
