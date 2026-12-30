<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Users from a schedule

A users run plays a fixed set of users. Each user works through its own list of
recorded plays: the turns of a session, the sub-agents it starts, and the think
time between them. A schedule file fixes who the users are and what each one does
next. The simulated deployment decides when: a request is sent only after the
requests it depends on, and a play starts only after the user's last one ended.

Use a users run when the result depends on who sends a request:

| Question | Use |
| --- | --- |
| How does a router treat tenants, tiers and sessions under load? | Users run |
| What happens when users join, leave, or come back after a break? | Users run |
| How does a deployment perform on an agent trace, with a fixed number of plays at once? | [Agentic lanes](../workloads.md#agentic-load-controls) |
| Do I need seeded snapshots, warmup, or one command from YAML to report? | [Agentic lanes](../workloads.md#agentic-load-controls) |

A play can be used many times. Each copy gets its own session ids and prompt
blocks, so copies never share KV.

## Try a small schedule

The gold user sends a turn, starts a sub-agent, and sends a second turn 1.5 s
after the first one ends. The silver user joins at 1 s, plays a session of one
turn, waits 2 s, and plays it again.

Run these commands from the repository root:

```bash
mkdir users-example

cat > users-example/schedule.json <<'JSON'
{
  "schema": "aisim.users.schedule.timed",
  "horizon_s": 20,
  "cooldown_s": 2,
  "loss_cooldown_s": 10,
  "templates": "templates.jsonl",
  "client_headers": true,
  "hints": {"osl": true, "next_turn": true},
  "plan": [
    {"cls": "standard", "tenant": "team-a", "tier": "gold",
     "entries": [{"tmpl": 0}]},
    {"cls": "standard", "tenant": "team-b", "tier": "silver",
     "entries": [{"tmpl": 1, "at_s": 1}, {"tmpl": 1, "until_s": 15}]}
  ]
}
JSON

cat > users-example/templates.jsonl <<'JSON'
{"schema": "aisim.users.templates", "block_size": 512, "templates": 2}
{"i": 0, "blocks": 5, "nodes": [["a:0", "a:main", 1000, 40, 0, [], -1, 0, [0, 1]], ["a:1", "a:helper", 900, 20, 0, [[0, 1, 100, 1]], 0, 1, [2]], ["a:2", "a:main", 1900, 60, 0, [[0, 1, 1500, 0]], 0, 2, [3, 4]]]}
{"i": 1, "blocks": 1, "nodes": [["b:0", "b:main", 300, 30, 0, [], -1, 0, [0]]]}
JSON

cargo run -p aisim-core --example users_client_dump -- users-example/schedule.json
```

The example `users_client_dump` prints what the schedule sends when every request
completes at once. No engine runs. Use it to check a schedule, or to compare
another client that plays the same file. This schedule gives five lines, sorted by
time. The first one, indented here:

```json
{
  "attempt": 0,
  "headers": {
    "x-dynamo-meta-policy-class": "standard",
    "x-dynamo-meta-tenant": "team-a",
    "x-dynamo-meta-tier": "gold",
    "x-dynamo-session-id": "cp000000000000:a:main",
    "x-dynamo-turn-id": "cp000000000000:a:0",
    "x-request-id": "cp000000000000:a:0"
  },
  "input_tokens": 1000,
  "max_tokens": 40,
  "nvext": {"agent_hints": {"next_new_tokens": 876, "next_request_ms": 1500, "osl": 40}},
  "request_id": "cp000000000000:a:0",
  "t_ms": 0
}
```

## Run it through an engine

No traffic YAML or CLI option selects a users run. Start one from Rust:

```rust
use aisim_core::engine::{Backend, EngineConfig, TimingModelConfig};
use aisim_core::replay::loadgen::{AgenticUsers, WorkloadDriver};
use aisim_core::replay::{
    ReplayEngineConfig, ReplayEngineFactory, ReplayRuntimeInput, ReplaySpec, ReplayTopology,
    Replayer,
};

fn main() -> anyhow::Result<()> {
    let users = AgenticUsers::load("users-example/schedule.json".as_ref())?;
    // 512 is the engine's block size. `false`: round robin needs no router hashes.
    let driver = WorkloadDriver::new_agentic_users(users, 512, false)?;
    let engine = ReplayEngineConfig {
        rank: EngineConfig {
            block_size: 512,
            num_gpu_blocks: 1024,
            timing_model: TimingModelConfig::Fixed { prefill_ms: 50.0, decode_ms: 10.0 },
            ..EngineConfig::for_backend(Backend::Vllm)
        },
        ..Default::default()
    };
    let spec = ReplaySpec {
        version: 1,
        encoder: None,
        topology: ReplayTopology::aggregated(1),
        engine: serde_json::to_value(engine)?,
        adapters: Default::default(),
        requests: Vec::new(),
        max_in_flight: None,
        max_sim_time_ms: None,
        record_per_request: true,
        sla: Default::default(),
    };
    let report = Replayer::new(spec, ReplayEngineFactory::new())?
        .with_runtime_input(ReplayRuntimeInput::Workload(driver))
        .run()?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
```

Saved as `crates/core/examples/users_run.rs`, it runs with
`cargo run -p aisim-core --example users_run` and reports 5 completed requests in
3,680 ms. The timings are fixed values, not a model of any hardware.
`with_runtime_input` is an integration seam and not a stable API; see the
[Rust API](../api/rust.md#errors-and-stability).

This run places requests by round robin, which does not read the headers and hints.
A placement policy finds them in the request's replay context, in `metadata` under
the key `client`.

## Headers and hints

With `client_headers: true`, each request carries what a Dynamo client sends.
Without it, requests carry no headers and no hints.

| Header | Value | Sent on |
| --- | --- | --- |
| `x-dynamo-meta-policy-class` | The user's `cls` | Every request |
| `x-dynamo-meta-tenant`, `x-dynamo-meta-tier` | The user's `tenant` and `tier` | Every request, if set |
| `x-dynamo-session-id` | `cp<user><entry>:<session id>` | Every request |
| `x-dynamo-parent-session-id` | The session that started this one | Every request of a sub-agent |
| `x-dynamo-session-final` | `true` | The last request of a session |
| `x-dynamo-turn-id`, `x-request-id` | `cp<user><entry>:<request id>` | Every request |
| `x-dynamo-hint-compacted` | `true` | Requests listed in `compactions`, with `hints.compaction` |

`<user>` and `<entry>` are positions in the schedule, from 0, six digits each.

Hints go in the body, under `nvext.agent_hints`:

| Hint | Meaning | Switch in `hints` |
| --- | --- | --- |
| `osl` | Output tokens to expect | `osl` |
| `next_request_ms` | Think time before the session's next request | `next_turn` |
| `next_new_tokens` | New input tokens in that request | `next_turn` |

Hints come from the templates and are exact. The next-request hints are left out
when the session's next request also waits for something else, such as a sub-agent.
To send other values, for example with errors added, name a `hint_values` file. It
is then the only source.

## Refusals and failures

- **A refusal is handled by the placement policy, not by the schedule.** The
  built-in round robin never refuses. A policy that does can send the request again
  later, or give it up; the replay then ends the request as rejected.
- **A request that fails or is given up ends its play.** Its unsent requests are
  dropped. The user starts its next play after `loss_cooldown_s`, counted from the
  end of the play, instead of `cooldown_s`.
- **Nothing is sent at or after `horizon_s`.** Requests in flight then still finish.

## File format

File names in the schedule are relative to it.

**Schedule** (JSON)

| Key | Meaning |
| --- | --- |
| `schema` | `aisim.users.schedule.timed`, or `aisim.users.schedule` without `at_s`, `until_s` and `holds` |
| `horizon_s` | Nothing is sent at or after this time |
| `cooldown_s`, `loss_cooldown_s` | Wait before the next play, after a finished and after a failed one. Default 0 |
| `templates` | Templates file |
| `client_headers` | Send headers and hints. Default `false` |
| `hints` | Switches `osl`, `next_turn` and `compaction`. Default off; they need `client_headers` |
| `hint_values` | Optional JSON Lines file: `request_id` and any of the three hints. A missing value is not sent |
| `compactions` | JSON Lines file of `request_id`, the first request after a session's context was shortened. Required with `hints.compaction`, refused without it |
| `plan` | The users. Each has `cls`, optional `tenant` and `tier`, and `entries`, its plays in order |

An entry names a template by number in `tmpl`. In a timed schedule it starts no
earlier than `at_s`, and is skipped if it would start at or after `until_s`.
`holds`, a list of `[request, time in s]`, keeps a request back until that time of
the run; use it for a session that pauses. A hold cannot name a request without
dependencies.

**Templates** (JSON Lines). The first line has the `schema`, the `block_size` in
tokens and the number of `templates`. Every other line is a template: its number
`i`, its count of prompt `blocks`, and its requests in `nodes`. A request is a list:

| Position | Field | Meaning |
| --- | --- | --- |
| 0 | Request id | Unique in the file |
| 1 | Session id | Shared by the requests of one agent |
| 2, 3 | Input and output tokens | |
| 4 | Not before | Earliest send, in ms from the start of the play |
| 5 | Dependencies | List of `[request, trigger, delay in ms, relation]`. Trigger 0 releases when that request is sent, 1 when it ends. Relation 0 is the next turn, 1 the start of a sub-agent, 2 a join, 3 a replay barrier |
| 6 | Base | Position in `nodes` of an earlier request whose prompt this one starts with, or -1 |
| 7 | Prefix blocks | How many blocks it takes from the base |
| 8 | New blocks | Numbers of the blocks that follow, below `blocks` |

A template that starts in the middle of a conversation can name the parent of a
running sub-agent in `spawned_by`, as `{"<session id>": "<parent session id>"}`.

## Limits

- There is no exporter in this repository. Write the schedule and templates with
  your own tool.
- Results are functional only, like other [agentic replay](../README.md#runtime-boundaries).
- A users run keeps no lifecycle transcript and no per-play outcomes. Ignore the
  report's `trajectory` fields: they count the plays of this run as incomplete.
- A user with no entries left before the horizon stops, and a warning is logged. No
  warning is given if its last entry has `until_s`: that user has left.
- Fewer than 1,000,000 users, fewer than 1,000,000 entries for each user, and at
  most 4,294,967,295 prompt blocks over all copies.
