# Agent Harness Papers for Long-Video Understanding

Research snapshot: November 9, 2026. Summarized from the paper review in this conversation; includes preprints.

## Recommendation

Start with **DirectMe for egocentric navigation, HAVEN for film-scene retrieval, and TRACE for repeated-event coverage**. Add **CoMET-Agent** for event enumeration and deduplication, **S-Agent** for spatial tools, and **VideoXAgent** for the shared agent harness.

These recommendations prioritize fit to the observed failures and relevant experimental evidence. Different backbones, observation budgets, and benchmarks prevent a clean overall ranking. The review did not identify a system demonstrated to solve all three problems on the exact benchmark slices described below.

## Problems to address

| Task | Example | Missing capability |
|---|---|---|
| Egocentric navigation — S-EMBER, UrbanVideo | “How do I get back to the aisle with the white pillows?” | Preserve the camera’s path, heading changes, landmarks, and revisits across 5–10 minutes. |
| Scene questions in a two-hour film — ALLVB, Video-MME, Video-Holmes | “What immediate consequence follows Bloom’s confession to Penelope?” | Find a scene using dialogue and character identities, then inspect the surrounding audiovisual evidence. |
| Egocentric action counting — S-EMBER | “How many times did I pull a wipe from the Purell box?” | Observe and distinguish every qualifying hand–object event; sparse frames miss repetitions. |

## Priority papers

| Paper and release | Main contribution | Fit and evidence | Limitation |
|---|---|---|---|
| **[DirectMe / Keep It in Mind](https://arxiv.org/html/2606.15200v1)** — June 13, 2026 | Estimates camera poses and depth, tracks objects, and maintains an evolving spatial scene graph. | Closest match to path-and-turn tracking. Reports 50.5% overall on UCS-Bench with Qwen3-VL-8B versus 44.0% for the base model; observation budgets differ. | Still far below the reported 91% human result. Reliable route reconstruction on the target videos is unproven. |
| **[S-Agent](https://arxiv.org/html/2606.20515v3)** — June 18; revised July 23, 2026 | A planner coordinates 2D grounding, 3D geometry, spatial experts, scene memory, and agent memory. | Strong spatial tool-use reference. Reports 60.0% on ViewSpatial-Bench versus GPT-5.4’s 45.6%, with strong route-planning and relative-direction results on ReVSI. | Transfer to long S-EMBER/UrbanVideo trajectories requires evaluation. |
| **[HAVEN](https://arxiv.org/html/2601.13719v2)** — January 20, 2026; CVPR 2026 | Hierarchical search over timestamped transcripts, speaker identities, canonical entities, scenes, and global summaries. | Best architectural fit for dialogue-defined film scenes. Reports 84.1% overall and 80.1% reasoning accuracy on LVBench. | Requires preprocessing; fine details still need localized visual verification. |
| **[TRACE: Temporal Retrieval with Anchored and Convergent Evidence](https://arxiv.org/abs/2608.22516)** — August 23, 2026 | Accumulates raw visual clips, adapts observation density, and expands or refines evidence before stopping. | Directly addresses evidence coverage. On VES-Bench, reports 50.7% jointly correct-and-covered answers at 98.7 frames versus 40.2% with 128 uniform frames, using the same backbone. | Answer stability cannot guarantee that no unseen event remains. This TRACE is the 2026 evidence-coverage agent. |
| **[CoMET-Agent](https://arxiv.org/html/2606.15320v1)** — June 13, 2026 | Searches a hierarchical temporal graph, verifies candidate events, and aggregates them with persistent memory and temporal deduplication. | Most useful counting workflow. With GPT-5, grounding F1@0.5 improves from 10.1 to 16.2 and count MAE falls from 3.2 to 2.8. | Absolute grounding results remain low; exact wipe-pull counting is not established. |
| **[VideoXAgent](https://arxiv.org/html/2609.12818v1)** — September 11, 2026 | Online planning and evidence reconciliation with specialist tools for ASR, subtitles, speakers, faces, tracking, and clip inspection. | Preferred general harness reference. Reports competitive long-video results with roughly 50k agent-context tokens per sample. | Generic tracking and counting tools do not establish camera-path memory or exhaustive action counting. |

## Recent additions worth reading

- **[SENRI / SENRI-Agent](https://arxiv.org/abs/2610.25309), October 18, 2026.** Connects events with places, regions, and trajectories in continuous egocentric video. Targeted visual checks and verifier reports repair missing evidence in an existing memory system. Particularly relevant to egocentric recall, but not a replacement for spatial mapping.
- **[VideoResearcher](https://arxiv.org/html/2609.19664v1), September 17, 2026.** Evolves executable tools from agent failures. Uses 300 ALLVB development questions; accepted tools include a coarse scene index and 5-fps inspection of candidate 20-second windows. Useful for systematic harness improvement. ALLVB is the development set, with final testing on other benchmarks.
- **[LVMH / SEEM](https://arxiv.org/abs/2610.23904), 2026.** Optimizes memory policies around a fixed answering model. Uses structured event memory, temporal/frequency specialists, and selective visual inspection. Useful for persistent memory and lower query-time cost; counting stored records depends on having captured individual events.
- **[LARVA](https://arxiv.org/abs/2610.35229), October 26; revised October 28, 2026.** Jointly trains an observer and reasoner to exchange compact latent observations and select further evidence. Reports improvements over a matched textual-CoT student on VideoHolmes, Video-MME, and LVBench. Relevant if model training is feasible, rather than only orchestration around fixed APIs.

## Proposed harness design

The following is an engineering synthesis of the papers, not a published or validated combined system.

| Capability | Persistent evidence | Workflow | Main references |
|---|---|---|---|
| Navigation | Timestamped camera trajectory, heading changes, landmark graph, revisit links | Reconstruct the observed route; derive the return route from geometry and landmarks; revisit uncertain turns. | DirectMe + S-Agent; SENRI for targeted checks |
| Film reasoning | Searchable transcript, speaker/character links, scene boundaries | Retrieve the dialogue-defined event; inspect the immediately following audiovisual interval; preserve timestamps supporting the consequence. | HAVEN + VideoXAgent |
| Action counting | Distinct event intervals, supporting clips, inspected-time coverage | Search across the full relevant duration; inspect ambiguous interactions densely; verify and deduplicate events; count the resulting event list. | CoMET-Agent + TRACE |

Validate each capability on the original failures. Measure path/turn correctness, scene localization, and event recall/deduplication alongside final-answer accuracy. A plausible final answer alone does not establish that the agent observed all necessary evidence.

## Reading order

1. **DirectMe, HAVEN, TRACE** — one core reference per failure mode.
2. **CoMET-Agent, S-Agent, VideoXAgent** — enumeration, spatial tools, and shared orchestration.
3. **SENRI, VideoResearcher, LVMH, LARVA** — verification, tool evolution, memory optimization, and learned acquisition.
