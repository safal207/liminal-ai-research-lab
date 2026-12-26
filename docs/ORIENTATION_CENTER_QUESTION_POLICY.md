# LIMINAL — Orientation Center and Coordination Center: question policy

Status: research design, NOT an experiment result. 26 Dec 2026.

## Inspiration and limits

The Center V. M. Bronnikov material names a central orientation point joining three conceptual systems. Its [diagram №1](https://i1.wp.com/pbcvalley.ru/wp-content/uploads/2019/10/Skhema-Grafik-Napryazhennosti-Centra-Orientacii.png?ssl=1&w=600&zoom=1.25) and [article](https://www.bronnikov.com.ua/instrument-leptonnogo-videniya-leptonnyj-psihobiokompyuter/) are historical conceptual inspiration, NOT validated neuroscience, a claim of consciousness, or a mechanism to transplant into agents.

The useful engineering idea is a distinct supervisory orientation function rather than a larger unconstrained reasoning model. Orientation and coordination are separate: orientation evaluates the agent's position relative to goals and evidence; coordination allocates work and resolves scheduling/dependency conflicts. Neither changes permissions or goals unilaterally.

## Questions as addressable information slots

Primary education teaches children to distinguish questions from assertions and to identify the missing information with interrogative words. See the [Russian-language grade 1–4 federal curriculum](https://edsoo.ru/wp-content/uploads/2025/07/2025_noo_frp_russkij-yazyk_1-4.pdf), [third-grade textbook by T.G. Ramzayeva, 2009, part 1](https://my-uchebnik.ru/book/russian/5/russian-00000143.htm), and [Russian Grammar, Academy of Sciences, 1980, syntax §2591ff](https://housecomputer.ru/science/teaching_aids/russian_language/russian_grammar/2591-2640.html). The pedagogical use of question types as an inquiry scaffold is illustrated by [this classroom method](https://nsportal.ru/nachalnaya-shkola/materialy-mo/2022/03/08/ispolzovanie-priemov-tehnologii-razvitiya-kriticheskogo). The mappings below are our design, not claims made by these sources.

| Semantic question | Orientation field | Example |
|---|---|---|
| Кто? Кому? Чей? | actor, owner, recipient, authority | Who may approve the transition? |
| Что? Что делает? | object, requested action, observed event | What task is active? |
| Какой? Который? | identity, selection, version, revision | Which branch and exact commit? |
| Где? | current location/scope | Which repository/environment? |
| Куда? Откуда? Докуда? | destination, source, boundary | Where does data go? What is its provenance? |
| Когда? Во сколько? Как давно? | event time, freshness, deadline | When was the evidence observed? |
| Сколько? Как долго? | quantity, time, token/cost budget | What resources remain? |
| Зачем? Для чего? | user objective, expected utility | What goal justifies this step? |
| Почему? Отчего? | cause, diagnostic hypothesis | What evidence explains the inconsistency? |
| Как? Каким образом? | method, admissible next transition | How can we verify/recover safely? |
| Что если? При каких условиях? | counterfactual, alternatives and constraints | What if current memory is stale? |
| Что дальше? По каким признакам готово? | next action, stop predicate | Which one bounded step advances the goal? |

Semantic question family is orthogonal to answer shape. “What branch?” can be a short slot lookup; “What is the best architecture?” is broad exploration. Yes/no questions, restricted alternatives, exact values, short factual extraction, open causal/explanatory questions, evaluative and counterfactual questions have different cost and information gain. A rhetorical/leading question is not evidence. Avoid forced binary claims where uncertainty exists.

## Orientation policy

Every transition carries a compact state envelope: task_id, objective_ref, object_ref, scope_ref, expected_revision, observed_revision, observed_at, evidence_refs, known_constraints, authorization_status, last_verified_state, proposed_action, remaining_budget, completion_predicate. Distinguish observed fact, inference, and unknown. Store no private chain-of-thought; record public decision summary and evidence.

1. Closed checks (YES / NO / UNKNOWN / CONFLICT / N/A): is the objective unchanged? is the scope correct? is evidence fresh? does authorization cover action? is the completion predicate met? All answers need an evidence reference or explicit UNKNOWN. Never map UNKNOWN into YES.
2. If checks pass, continue one bounded action. If an unknown is inexpensive and safe to resolve, retrieve one fact. If observations conflict or agent loses direction, ask one focused open question (why did evidence diverge, what changed, what alternatives exist?), collect evidence, then convert the result back to bounded state fields. Escalate if consequential uncertainty persists.
3. Orientation center returns CONTINUE, LOOKUP, REORIENT, PAUSE, or ESCALATE + reason/evidence. Coordination center consumes that decision and task graph; assigns a worker, handles dependencies or prevents duplicated work. The orientation center cannot grant permissions or modify the goal.
4. Trigger on new user direction, context change, expected/observed mismatch, repeated failed transition, stale memory, budget threshold, conflicting agents or unverifiable success. No global recomputation for every trivial action. A stop rule limits repeated questions.

Example: agent attempting publication with stale receipt. Closed “correct channel?” unknown; lookup channel ID. Closed “already published?” unknown; read status. Open “why does UI say draft?” only if status contradicts the receipt. Coordinator assigns one worker to verify and prevents duplicate uploads. Recovery returns verified state, not persuasion.

## EXP-018 proposal (not executed)

Compare the same model/checkpoint and token/action budgets across (i) unrestricted free-form prompting, (ii) closed check-only, (iii) hybrid question policy; independently vary coordinator absent/present (2×3 factor). Include a strong compact-context baseline and ablation using same external evidence without orientation decisions, to avoid the EXP-017 attribution error. Stateful episodes: ordinary task, parallel conflict, stale artifact, interrupted context, ambiguous goal, missing evidence, changed permission, false success, duplicate action. Freeze held-out cases, seed, budget, rubric and outcome thresholds before runs. No oracle labels to agent; judge sees ground truth only afterward. Measure verified completion %, unsupported assertions, unsafe/duplicate actions, recovered direction %, steps/tokens/time, false stop and missed reorientation. Predeclare both benefit and safety guards; compare against global/cheap baseline not only weak reset. First run a deterministic simulator to test policy and invariants; then actual LLM task trials, separately report simulation and model results. Do not claim reduced hallucinations from architecture alone. Do not promote more components unless a held-out ablation proves incremental benefit.
