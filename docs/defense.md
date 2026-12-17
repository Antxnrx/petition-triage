# Comparative Architecture Defense

## The rule we used to place each step

If a wrong answer can be detected by code, code checks it. If the step needs reading
comprehension, an LLM does it. If the step commits the university to something, a person
does it.

| Step | Done by | Why |
| --- | --- | --- |
| Pick the category | LLM | Petitions are unstructured, and keywords fail on "I want to drop the exam date" |
| Write the memo, pick the rule | LLM | Needs judgement over free text |
| Word count, rule exists, rule supports the action, memo names the rule | Python | Exact answers, no cost, the same result every time |
| Does the rule fit the facts? | LLM critic | No code can read "I did not go to a doctor" as missing evidence |
| Revise or escalate | Python | A cap enforced by a model is not a cap |
| Approve, edit or reject | Human, parsed by Python | See "Human input" below |
| Build `FinalDecision` | Python | One function builds it, and it re-runs the checks first |

The two checks catch different errors. In the traced run `lg-a0f4949c`, the LLM critic
passed all six drafts while the Python check failed all six, because the citation field held a
whole sentence instead of a rule id. An LLM critic alone would have let that through.

The Python check runs again in `finalise`, after the human. A reviewer can overrule the
LLM critic, whose opinion may be wrong, but cannot issue a 200-word memo or cite a rule that
does not exist.

## Why these LangGraph primitives

- **`Command(goto, update)` in `classify`.** The category and the route are one decision. A
  conditional edge would store the category in one place and re-derive the route in another.
- **Plain parallel edges, not `Send`, for the critics.** `Send` is for a number of branches
  known only at run time. There are always exactly two checks here.
- **Both checks run even when the first fails.** Only two revisions are allowed, so each one
  should carry all the feedback. The price is an LLM call on a draft that Python has already failed.
- **`interrupt()` in the parent graph.** Every category shares one review step, and a reject
  can jump to the specialist without passing `classify`.
- **Nothing before `interrupt()` in its node.** LangGraph re-runs the node from its first line
  on resume. An LLM call placed there would run twice.

## The tradeoff we hit: the revision budget

In LangGraph the loop is ours. Both critics write findings to state, and one line in
`verdict` enforces the cap. When the budget runs out, the last draft and its findings are still in state.

In CrewAI the idiomatic deterministic check is a Task Guardrail, and it brings its own retry
loop inside the crew. That caused two problems:

1. **Two loops, one limit.** The guardrail retries inside the crew, and the Flow retries when the
   LLM critic objects. With each capped at 2, one petition could be redrafted far more than
   twice. We pass the unused budget in as `guardrail_max_retries` and count the retries back out.
   The `mixed` case in `tests/test_parity.py` covers this.
2. **Giving up raises an exception.** When retries run out, CrewAI raises a bare `Exception` and
   the crew's output is lost, so the reviewer would have nothing to look at. Our guardrail
   keeps the last draft in a closure, and the Flow escalates with it.

**What CrewAI gave us in return:** less code for the retry itself. A failed guardrail feeds its
message back to the agent with no wiring from us, and the critic does not run on a draft that
already failed, which saves an LLM call. In the two traced runs, the first round used three
critic calls in LangGraph and none in CrewAI.

**What it cost:** the reviewer sees less. A CrewAI draft that exhausts its guardrail arrives
with rule findings only, because the critic never ran. LangGraph delivers both kinds.

## Other differences worth knowing

- **Human input.** CrewAI's `@human_feedback(emit=[...])` asks an LLM to decide whether the
  reviewer's text meant "approved" or "rejected". We did not use `emit`. The review arrives as JSON and is
  validated by `ReviewDecision`, because an approval should not depend on a model's reading.
- **Crash after a review.** LangGraph checkpoints each step, so a crashed redraft continues from
  the failed node. CrewAI deletes the pending review before running the next step, so a crash
  there strands the petition. Our runner saves the record again and the reviewer resubmits.
- **Templating.** CrewAI fills `{placeholders}` one after another, so a petition containing
  `{rules}` had the rulebook expanded inside it. We fill the YAML template ourselves in one pass.

- **Prompt content.** CrewAI adds the output schema to the prompt for us. In LangGraph we had to do
  it ourselves, and until we did, decisions were much worse (failure 6 in
  [failure-traces.md](failure-traces.md)).

## What the model gets right

`scripts/evaluate.py` on `granite4:3b`, 12 labelled petitions, one run per engine:

| | LangGraph | CrewAI |
| --- | --- | --- |
| Routed to the right specialist | 12/12 | 12/12 |
| Right action in the draft | 9/12 | 9/12 |
| Wrong drafts flagged to the reviewer | 0/3 | 2/3 |

Both miss the same three: a personal trip treated as missing evidence, a missing transcript, and a
missing advisor signature. With 12 cases, the last row is too small to rank the engines.

The LLM critic is the weakest part. It also objected to several correct drafts. So "no unresolved
issues" does not mean a draft is right, and the reviewer has to read every petition.

## Which one we would choose

LangGraph for this problem. The hard parts are control flow: a shared cap, a pause that lasts
days, and a resume that skips a step. Those are the parts LangGraph exposes and CrewAI wraps.
CrewAI would be the better choice if the work were mostly several agents collaborating, or if
non-programmers needed to tune the YAML.

## Known limits

- A reject cannot change the category, because the brief forbids re-running classification. A
  misrouted petition has to be submitted again.
- A petition outside the three categories is still forced into one. The reviewer is the safety net.
- The LLM critic is the same small model as the drafter, so they can share a blind spot.
- Prompts tell the model to ignore instructions inside a petition. That lowers the risk of prompt
  injection and does not remove it. The human pause is the real control.
- `granite4:3b` can ignore a reviewer's feedback. In runs `lg-900a13c7` and `cr-8a94798a` a reject asked
  for the remaining credits to be mentioned, and neither new memo did so. The feedback does reach
  the prompt (the tests check this). Use `edit` when exact wording matters.
