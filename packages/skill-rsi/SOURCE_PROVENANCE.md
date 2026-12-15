# Source provenance

| Reference | Revision | Reuse |
|---|---|---|
| Skill_RSI_hzh | `abbf143a7ab75f01596eb5e0e638330889b6a77c` | Native DSH records and SDK conventions, evidence archive and verifier, teacher phases, local benchmark and WorkBuddy adapters, DSH request-local tool views from the local working tree, including changes to dsh_system.py and plugins/clbench-submit. Adapted files carry source references. The original MIT notice is in LICENSE. |
| Skill_RSI_yangyang | `138cd13d79a50202fdf400accb176eb0bb8b5d80` | Claude Code transcript, hook, and Messages capture design. Adapted files retain source references and the original MIT notice. |
| ms-swift | `e42be49b11ba06f8843d46898af6930fb6aecdc7` | Command dispatch and lifecycle boundaries for pluggable data and environments. |
| LlamaFactory | `8ebba0d07dd14fdb1d429c497f018c7dae2e44b7` | Separation of CLI entry, dispatch, and declarative dataset configuration. |
| Continual Learning Bench | `5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26` | Optional external task lifecycle and official scorer. The user points the adapter at a pinned checkout. |
| skill_rl_train | Local workspace | File handoff fields align with the training-side source and scoring model. Training consumers retain their own candidate construction, scoring, and replay logic. |
| [CC Switch](https://github.com/farion1231/cc-switch) | `e6fd4accd257406bf9141baa402caaa78f975ba1` | Studied per-host navigation, shared extension storage with independent activation, and local executable discovery. The Python manager and browser interface are original implementations. |

## Task-suite integration (0.6.0.dev1)

- Base: `hzher/Skill_RSI`, branch `feat/dreaming`, commit
  `b07e1629bd709e8d702958e2c53bc9e29bd8ceb3`.
- OpenEnv capture remains pinned to
  `f7a643069b745f9f40824f2408f8f23ce18e4180`.
- Librarian runtime and reward are external upstream imports from
  `teresaz05/librarian-agents@27c9d86391b5da9c04e88b920076fa3867782bb9`.
  The adapter under `skill_rsi/benchmarks/librarian/` was ported from this task's
  companion `dreaming-agent-train` adapter, retaining its public/private split,
  original runtime calls and snapshot validation. Heavy upstream dependencies
  are installed separately, not vendored into the core wheel.
- The generic Mini SWE runner uses upstream `mini-swe-agent==2.2.8` and
  `litellm==1.81.7`; it does not substitute a new agent loop for Mini SWE.
- Optional native training bridge tested against
  `verl-project/uni-agent@77591814f1412450ed65bfa9c757a2acd576fc08`,
  VERL `2bc6ac46043e31855cea194236ff7548c91817c8`.
  It calls the original Task runner, Gateway and learner; no learner/loss source
  is copied into Skill_RSI.
- Test corpora, questions and HTTP policy responses are synthetic. No internal
  company corpus, account credentials or private training data are included.
