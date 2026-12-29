// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed-loop users for agentic replay: N user slots, each playing a scheduled sequence of play
//! templates, one after another, for a fixed horizon.
//!
//! Finite agentic replay preloads every request of every play as a graph node and runs each play
//! once. A users run instead keeps each play's requests once as a template (hash IDs stored as a
//! delta on an earlier request of the same play) and instantiates a copy of a template only when a
//! user starts it, freeing the copy's nodes when it settles. Each copy gets its own block identity
//! range, so copies never share KV, and its own request, session and play identity
//! (`cp<key>:<template request id>`, key = user and position, six digits each).
//!
//! The schedule (which template each user plays at each position, its class) is drawn outside,
//! once, so another simulator can run the same plays. A user starts its next entry when its play's
//! client work finishes (after `cooldown_s`, or `loss_cooldown_s` when the play failed); nothing is
//! dispatched at or after the horizon.
//!
//! Client headers and hints: a schedule with `"client_headers": true` makes each request carry what
//! a production client sends, in `ReplayRequestContext::metadata` under [`CLIENT_METADATA_KEY`].
//! That covers the headers `x-dynamo-meta-policy-class` (the user's `cls`), `-tenant` and `-tier`
//! (optional per-user `tenant` and `tier`), `x-dynamo-session-id`, `-parent-session-id`,
//! `-session-final`, `x-dynamo-turn-id` (the copy's request id, the same on every attempt) and
//! `x-request-id`. With `"hints": {"osl": true, "next_turn": true}` it also carries
//! `nvext.agent_hints` (`osl`, `next_request_ms`, `next_new_tokens`), derived from the templates;
//! the next-turn pair names the session's next node only when that node's one dependency is this
//! node's completion. A retry due at or after the horizon is not sent (the replay entry gives the
//! request up). [`client_dry_run_dump`] (example `users_client_dump`) prints the requests a
//! schedule sends against a zero-latency server, so a client that plays the same schedule against
//! real servers can be compared with it; a line without hints has `"nvext": {}`. A schedule's
//! `hint_values` file (rows of `request_id`, `osl`, `next_request_ms`, `next_new_tokens` by
//! template request id) replaces the template-derived hints entirely.
//!
//! With `"hints": {"compaction": true}` and a `compactions` file (rows of `request_id`, the first
//! template request after its session's context was shortened), a listed request carries
//! `x-dynamo-hint-compacted: true`; no other request carries the header. Off by default.
//!
//! A warm-cut template can name a member session's parent without the spawning request:
//! `"spawned_by": {"<session id>": "<parent session id>"}` on the template row. The exporter writes
//! it for a sub-agent or fork already running at the cut (or spawned by a request before it), whose
//! spawn dependency fell before the cut. The session's first request in the template then carries
//! `x-dynamo-parent-session-id` naming that parent, even when the parent sends nothing in the copy.

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use super::AgenticDependencyRelation;
use crate::replay::AgenticRuntimeIdentity;

const NO_BASE: u32 = u32::MAX;

#[derive(Debug)]
pub(super) struct TemplateDependency {
    pub(super) node: u32,
    pub(super) dispatch: bool,
    pub(super) delay_ms: f64,
}

#[derive(Debug)]
pub(super) struct TemplateNode {
    pub(super) request_id: String,
    pub(super) session_id: String,
    pub(super) input_length: usize,
    pub(super) output_length: usize,
    pub(super) not_before_ms: f64,
    pub(super) dependencies: Vec<TemplateDependency>,
    /// The request whose spawn started this one (a subagent's first request).
    pub(super) spawn_parent: Option<u32>,
    base: u32,
    prefix: u32,
    new_ranks: Vec<u32>,
}

#[derive(Debug)]
pub(super) struct PlayTemplate {
    pub(super) nodes: Vec<TemplateNode>,
    pub(super) roots: Vec<u32>,
    /// Distinct play-local block ranks (each copy reserves this many block identities).
    pub(super) blocks: u32,
    /// Per node: the session's next request when it waits on this one alone (its completion),
    /// with its delay, for the client's next-turn hints.
    pub(super) next_turn: Vec<Option<(u32, f64)>>,
    /// Per node: whether it is its session's last request in send order (not row order).
    pub(super) session_last: Vec<bool>,
    /// The parent session named by `spawned_by` for a session whose spawn fell before a warm cut,
    /// by the session's first node in the template (sorted by node).
    pub(super) cut_parents: Vec<(u32, String)>,
    /// Per node: its session's parent, `Spawn(node)` for the lowest node that spawns any of
    /// the session's nodes, else `Cut(i)` for `cut_parents[i]`.
    session_parent: Vec<Option<SessionParent>>,
}

/// Where a member session's parent comes from (see [`PlayTemplate::parent_session`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionParent {
    Spawn(u32),
    Cut(u32),
}

impl PlayTemplate {
    /// The parent session of node `index`'s session, the same for every node of a member
    /// session: the session of the lowest node that spawns any of the session's nodes, or
    /// the parent named by `spawned_by` when its spawn fell before a warm cut. A template's row
    /// order is not a session's request order, so the spawned node is often not the session's
    /// first request; the client names the parent on every request so the scheduler has it on
    /// whichever comes first. `None` for a root session.
    pub(super) fn parent_session(&self, index: usize) -> Option<&str> {
        match self.session_parent[index]? {
            SessionParent::Spawn(p) => Some(self.nodes[p as usize].session_id.as_str()),
            SessionParent::Cut(i) => Some(self.cut_parents[i as usize].1.as_str()),
        }
    }

    /// The play-local block ranks of node `index`'s prompt.
    fn ranks(&self, index: usize) -> Vec<u32> {
        let node = &self.nodes[index];
        let mut need = node.prefix as usize + node.new_ranks.len();
        let mut segments: Vec<(usize, usize)> = Vec::new();
        let mut cur = index;
        loop {
            let n = &self.nodes[cur];
            let prefix = n.prefix as usize;
            if need > prefix {
                segments.push((cur, need - prefix));
                need = prefix;
            }
            if need == 0 {
                break;
            }
            cur = n.base as usize;
        }
        let mut out = Vec::with_capacity(node.prefix as usize + node.new_ranks.len());
        for (at, take) in segments.into_iter().rev() {
            out.extend_from_slice(&self.nodes[at].new_ranks[..take]);
        }
        out
    }
}

/// Play templates, loaded once (`templates.jsonl` from the users exporter).
#[derive(Debug)]
pub struct UsersCorpus {
    pub(super) templates: Vec<PlayTemplate>,
    pub(super) block_size: usize,
}

#[derive(Deserialize)]
struct TemplatesHeader {
    schema: String,
    block_size: usize,
    templates: usize,
}

#[derive(Deserialize)]
struct TemplateRow {
    i: usize,
    blocks: u32,
    nodes: Vec<NodeRow>,
    /// Session id -> parent session id, for member sessions whose spawn fell before a warm cut.
    #[serde(default)]
    spawned_by: std::collections::BTreeMap<String, String>,
}

// [request_id, session_id, input_length, output_length, not_before_ms, deps, base, prefix, new_ranks];
// deps: [node, trigger (0 dispatch, 1 completion), delay_ms, relation (0 sequence, 1 spawn, 2 join, 3 barrier)].
#[derive(Deserialize)]
struct NodeRow(
    String,
    String,
    usize,
    usize,
    f64,
    Vec<(u32, u8, f64, u8)>,
    i64,
    u32,
    Vec<u32>,
);

impl UsersCorpus {
    pub fn load(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("opening users templates {}", path.display()))?;
        let mut lines = BufReader::new(file).lines();
        let header: TemplatesHeader =
            serde_json::from_str(&lines.next().context("users templates file is empty")??)?;
        ensure!(
            header.schema == "aisim.users.templates",
            "unknown users templates schema {}",
            header.schema
        );
        let mut templates = Vec::with_capacity(header.templates);
        for (number, line) in lines.enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row: TemplateRow = serde_json::from_str(&line)
                .with_context(|| format!("{}:{}", path.display(), number + 2))?;
            ensure!(
                row.i == templates.len(),
                "templates must be numbered in order"
            );
            templates.push(Self::template(row, header.block_size)?);
        }
        ensure!(
            templates.len() == header.templates,
            "users templates header announces {} templates, file has {}",
            header.templates,
            templates.len()
        );
        Ok(Self {
            templates,
            block_size: header.block_size,
        })
    }

    fn template(row: TemplateRow, block_size: usize) -> Result<PlayTemplate> {
        let count = row.nodes.len();
        let mut lengths = Vec::with_capacity(count);
        let mut nodes = Vec::with_capacity(count);
        let mut roots = Vec::new();
        for (
            index,
            NodeRow(
                request_id,
                session_id,
                input,
                output,
                not_before,
                deps,
                base,
                prefix,
                new_ranks,
            ),
        ) in row.nodes.into_iter().enumerate()
        {
            let (base, prefix) = if base < 0 {
                ensure!(prefix == 0, "{request_id}: a prefix needs a base request");
                (NO_BASE, 0)
            } else {
                let base = usize::try_from(base)?;
                ensure!(
                    base < index,
                    "{request_id}: a base must be an earlier request"
                );
                ensure!(
                    prefix as usize <= lengths[base],
                    "{request_id}: prefix longer than its base"
                );
                (u32::try_from(base)?, prefix)
            };
            ensure!(
                new_ranks.iter().all(|&r| r < row.blocks),
                "{request_id}: block rank outside the template"
            );
            let total = prefix as usize + new_ranks.len();
            super::trace::validate_synthesizable_prompt_len(input, total, block_size)
                .with_context(|| request_id.clone())?;
            lengths.push(total);
            ensure!(
                not_before.is_finite() && not_before >= 0.0,
                "{request_id}: invalid not_before_ms"
            );
            let mut dependencies = Vec::with_capacity(deps.len());
            let mut spawn_parent = None;
            for (node, trigger, delay_ms, relation) in deps {
                ensure!((node as usize) < count, "{request_id}: unknown dependency");
                ensure!(
                    delay_ms.is_finite() && delay_ms >= 0.0,
                    "{request_id}: invalid dependency delay"
                );
                let relation = match relation {
                    0 => AgenticDependencyRelation::Sequence,
                    1 => AgenticDependencyRelation::Spawn,
                    2 => AgenticDependencyRelation::Join,
                    3 => AgenticDependencyRelation::ReplayBarrier,
                    other => bail!("{request_id}: unknown dependency relation {other}"),
                };
                if relation == AgenticDependencyRelation::Spawn {
                    spawn_parent = Some(spawn_parent.map_or(node, |p: u32| p.min(node)));
                }
                dependencies.push(TemplateDependency {
                    node,
                    dispatch: trigger == 0,
                    delay_ms,
                });
            }
            if dependencies.is_empty() {
                roots.push(u32::try_from(index)?);
            }
            nodes.push(TemplateNode {
                request_id,
                session_id,
                input_length: input,
                output_length: output,
                not_before_ms: not_before,
                dependencies,
                spawn_parent,
                base,
                prefix,
                new_ranks,
            });
        }
        ensure!(
            count == 0 || !roots.is_empty(),
            "a template needs a root request"
        );
        let mut cut_parents = Vec::with_capacity(row.spawned_by.len());
        let mut first_of: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        if !row.spawned_by.is_empty() {
            for (index, n) in nodes.iter().enumerate() {
                first_of.entry(n.session_id.as_str()).or_insert(index);
            }
        }
        for (session, parent) in row.spawned_by {
            let first = *first_of
                .get(session.as_str())
                .with_context(|| format!("spawned_by names {session}, not in the template"))?;
            ensure!(
                nodes[first].spawn_parent.is_none(),
                "spawned_by names {session}, whose first request has a spawn dependency"
            );
            ensure!(
                !parent.is_empty() && parent != session,
                "spawned_by: {session} needs another session as its parent"
            );
            cut_parents.push((u32::try_from(first)?, parent));
        }
        cut_parents.sort_unstable_by_key(|(node, _)| *node);
        let mut by_session: std::collections::HashMap<&str, SessionParent> =
            std::collections::HashMap::new();
        for n in &nodes {
            let Some(p) = n.spawn_parent else { continue };
            if nodes[p as usize].session_id == n.session_id {
                continue;
            }
            let e = by_session
                .entry(n.session_id.as_str())
                .or_insert(SessionParent::Spawn(p));
            if let SessionParent::Spawn(q) = e
                && p < *q
            {
                *e = SessionParent::Spawn(p);
            }
        }
        for (i, (node, _)) in cut_parents.iter().enumerate() {
            by_session
                .entry(nodes[*node as usize].session_id.as_str())
                .or_insert(SessionParent::Cut(u32::try_from(i)?));
        }
        let session_parent: Vec<Option<SessionParent>> = nodes
            .iter()
            .map(|n| by_session.get(n.session_id.as_str()).copied())
            .collect();
        // A template's rows are in request-id order (lexical: outer:10 sorts before outer:2),
        // not in the order a session sends them, so a session's last request and its next turns
        // follow its send order instead (see [`send_order`]).
        let mut next_turn = vec![None; count];
        let mut session_last = vec![false; count];
        let mut by_session: std::collections::HashMap<&str, Vec<usize>> =
            std::collections::HashMap::new();
        for j in send_order(&nodes)? {
            by_session
                .entry(nodes[j].session_id.as_str())
                .or_default()
                .push(j);
        }
        for order in by_session.values() {
            session_last[*order.last().expect("a session has a request")] = true;
            for pair in order.windows(2) {
                let (prev, j) = (pair[0], pair[1]);
                // The hint names the session's next node only, and only when its one dependency is
                // the previous node's completion.
                if let [dep] = nodes[j].dependencies.as_slice()
                    && dep.node as usize == prev
                    && !dep.dispatch
                {
                    next_turn[prev] = Some((u32::try_from(j)?, dep.delay_ms));
                }
            }
        }
        Ok(PlayTemplate {
            nodes,
            roots,
            blocks: row.blocks,
            next_turn,
            session_last,
            cut_parents,
            session_parent,
        })
    }
}

/// The template's nodes in send order: by dependency depth (a node with no dependency is 0,
/// else 1 + the deepest of its dependencies, which may be later rows), then by request id in
/// natural order (digit runs as numbers: `outer:2` before `outer:10`), then by row. A request is
/// sent only after every request it depends on, so within a session this is the order its
/// requests go out. A dependency cycle is refused.
fn send_order(nodes: &[TemplateNode]) -> Result<Vec<usize>> {
    const UNSET: u32 = u32::MAX;
    const VISITING: u32 = u32::MAX - 1;
    let mut depth = vec![UNSET; nodes.len()];
    for start in 0..nodes.len() {
        if depth[start] != UNSET {
            continue;
        }
        // Iterative depth-first walk: (node, next dependency to look at).
        let mut stack = vec![(start, 0usize)];
        depth[start] = VISITING;
        while let Some(&(n, next)) = stack.last() {
            let deps = &nodes[n].dependencies;
            if let Some(d) = deps.get(next) {
                let top = stack.len() - 1;
                stack[top].1 += 1;
                let d = d.node as usize;
                match depth[d] {
                    VISITING => bail!("{}: dependency cycle", nodes[n].request_id),
                    UNSET => {
                        depth[d] = VISITING;
                        stack.push((d, 0));
                    }
                    _ => {}
                }
            } else {
                depth[n] = deps
                    .iter()
                    .map(|d| depth[d.node as usize] + 1)
                    .max()
                    .unwrap_or(0);
                stack.pop();
            }
        }
    }
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by(|&a, &b| {
        depth[a]
            .cmp(&depth[b])
            .then_with(|| natural_cmp(&nodes[a].request_id, &nodes[b].request_id))
            .then(a.cmp(&b))
    });
    Ok(order)
}

/// Natural order of two ids: digit runs compare as numbers (leading zeros ignored, then by
/// length, then digits), other runs as text.
fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    fn runs(s: &str) -> Vec<(bool, &str)> {
        let mut out = Vec::new();
        let mut start = 0;
        let bytes = s.as_bytes();
        for i in 1..=bytes.len() {
            if i == bytes.len() || bytes[i].is_ascii_digit() != bytes[start].is_ascii_digit() {
                out.push((bytes[start].is_ascii_digit(), &s[start..i]));
                start = i;
            }
        }
        out
    }
    let (ra, rb) = (runs(a), runs(b));
    for (x, y) in ra.iter().zip(rb.iter()) {
        let ord = match (x.0, y.0) {
            (true, true) => {
                let (tx, ty) = (x.1.trim_start_matches('0'), y.1.trim_start_matches('0'));
                tx.len().cmp(&ty.len()).then_with(|| tx.cmp(ty))
            }
            (false, true) => std::cmp::Ordering::Greater,
            (true, false) => std::cmp::Ordering::Less,
            (false, false) => x.1.cmp(y.1),
        };
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    ra.len().cmp(&rb.len())
}

#[derive(Deserialize)]
struct ScheduleFile {
    schema: String,
    horizon_s: f64,
    #[serde(default)]
    cooldown_s: f64,
    #[serde(default)]
    loss_cooldown_s: f64,
    /// Put the client's headers (tenant, tier, policy class, session) on each request. Off by
    /// default: requests carry none.
    #[serde(default)]
    client_headers: bool,
    /// Which agent hints the client sends with `client_headers`.
    #[serde(default)]
    hints: ClientHints,
    /// Per-node hint values (JSON Lines, relative to the schedule like `templates`). When set,
    /// they are the only hint source; otherwise hints are derived from the templates.
    #[serde(default)]
    hint_values: Option<String>,
    /// The template requests that open a shortened context (JSON Lines of `request_id`, relative
    /// to the schedule like `templates`). Needed by, and only with, `hints.compaction`.
    #[serde(default)]
    compactions: Option<String>,
    templates: String,
    plan: Vec<PlanUser>,
}

#[derive(Deserialize)]
struct PlanUser {
    cls: String,
    #[serde(default)]
    tenant: Option<String>,
    #[serde(default)]
    tier: Option<String>,
    entries: Vec<PlanEntry>,
}

/// Which `nvext.agent_hints` the client sends.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientHints {
    /// The request's planned output length (`osl`).
    #[serde(default)]
    pub osl: bool,
    /// The session's next think time and new tokens (`next_request_ms`, `next_new_tokens`).
    #[serde(default)]
    pub next_turn: bool,
    /// The header `x-dynamo-hint-compacted: true` on the schedule's `compactions`, and on no
    /// other request.
    #[serde(default)]
    pub compaction: bool,
}

/// One user's identity as the client sends it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserClient {
    pub class: String,
    pub tenant: Option<String>,
    pub tier: Option<String>,
}

/// One template request's hint values from a `hint_values` file; an absent value is not sent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeHintValues {
    pub osl: Option<u32>,
    pub next_request_ms: Option<u32>,
    pub next_new_tokens: Option<u32>,
}

/// Hint values by template request id (`hint_values`).
pub type HintValues = std::collections::HashMap<String, NodeHintValues>;

/// The client's per-request identity and hints, when the schedule asks for them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClientSpec {
    pub users: Vec<UserClient>,
    pub hints: ClientHints,
    /// Per-node hint values; `None` derives hints from the templates.
    pub values: Option<Arc<HintValues>>,
    /// Template request ids that open a shortened context (`hints.compaction`).
    pub compactions: Option<Arc<Compactions>>,
}

/// Template request ids that open a shortened context (`compactions`).
pub type Compactions = std::collections::HashSet<String>;

/// The compaction hint header.
pub const COMPACTED_HEADER: &str = "x-dynamo-hint-compacted";

/// Reads a `compactions` file: one `{"request_id"}` row per template request that opens a
/// shortened context. An unknown key, a missing or non-string `request_id`, or a duplicate rejects
/// the file.
pub fn load_compactions(path: &Path) -> Result<Compactions> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Row {
        request_id: String,
    }
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening compactions {}", path.display()))?;
    let mut out = Compactions::new();
    for (n, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Row =
            serde_json::from_str(&line).with_context(|| format!("{}:{}", path.display(), n + 1))?;
        ensure!(
            out.insert(row.request_id.clone()),
            "{}:{}: request {} appears twice",
            path.display(),
            n + 1,
            row.request_id
        );
    }
    Ok(out)
}

/// Reads a `hint_values` file: one `{"request_id", "osl"?, "next_request_ms"?,
/// "next_new_tokens"?}` row per template request. `osl` and
/// `next_new_tokens` are non-negative integers; `next_request_ms` may be fractional and rounds half
/// away from zero; `null` is a missing key. An unknown key, a missing or non-string `request_id`,
/// a duplicate `request_id`, a negative, non-finite or boolean value rejects the file.
pub fn load_hint_values(path: &Path) -> Result<HintValues> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Row {
        request_id: String,
        #[serde(default)]
        osl: Option<u32>,
        #[serde(default)]
        next_request_ms: Option<f64>,
        #[serde(default)]
        next_new_tokens: Option<u32>,
    }
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening hint values {}", path.display()))?;
    let mut out = HintValues::new();
    for (n, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Row =
            serde_json::from_str(&line).with_context(|| format!("{}:{}", path.display(), n + 1))?;
        let next_request_ms = match row.next_request_ms {
            Some(ms) => {
                ensure!(
                    ms.is_finite() && ms >= 0.0 && ms.round() <= f64::from(u32::MAX),
                    "{}:{}: next_request_ms must be finite, >= 0 and fit u32",
                    path.display(),
                    n + 1
                );
                // f64::round rounds half away from zero.
                Some(ms.round() as u32)
            }
            None => None,
        };
        let values = NodeHintValues {
            osl: row.osl,
            next_request_ms,
            next_new_tokens: row.next_new_tokens,
        };
        ensure!(
            out.insert(row.request_id.clone(), values).is_none(),
            "{}:{}: request {} appears twice",
            path.display(),
            n + 1,
            row.request_id
        );
    }
    Ok(out)
}

/// Where the client's request (headers and `nvext`) sits in a request's
/// `ReplayRequestContext::metadata`.
pub const CLIENT_METADATA_KEY: &str = "client";

#[derive(Deserialize)]
struct PlanEntry {
    tmpl: usize,
    /// Timed schedules only: the entry does not start before this time (a user joining).
    #[serde(default)]
    at_s: Option<f64>,
    /// Timed schedules only: the entry is skipped when it would start at or after this time (the
    /// user has left).
    #[serde(default)]
    until_s: Option<f64>,
    /// Timed schedules only: (template node, time): the node is not ready before the time
    /// (absolute; a session idle until a correlated return).
    #[serde(default)]
    holds: Vec<(u32, f64)>,
}

/// The users schedule schema; a timed schedule adds per-entry `at_s`, `until_s` and `holds`.
pub const USERS_SCHEMA: &str = "aisim.users.schedule";
pub const USERS_SCHEMA_TIMED: &str = "aisim.users.schedule.timed";

/// A timed schedule entry's start floor, skip time and holds, in ms.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EntryTiming {
    pub at_ms: f64,
    pub until_ms: Option<f64>,
    pub holds: Vec<(u32, f64)>,
}

/// A users run: templates, each user's entries (template indexes), the horizon and cooldowns.
#[derive(Debug)]
pub struct AgenticUsers {
    pub(super) corpus: Arc<UsersCorpus>,
    pub(super) plans: Vec<Vec<usize>>,
    pub(super) horizon_ms: f64,
    pub(super) cooldown_ms: f64,
    pub(super) loss_cooldown_ms: f64,
    /// Per user and entry, a timed schedule's start floor, skip time and holds (`None`: untimed).
    pub(super) timing: Option<Vec<Vec<EntryTiming>>>,
    /// The client's identity and hints per request, when the schedule sets
    /// `client_headers`.
    pub(super) client: Option<ClientSpec>,
}

impl AgenticUsers {
    /// Reads a schedule file (`schedule.json` from the users exporter) and its templates.
    pub fn load(schedule: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(schedule)
            .with_context(|| format!("reading users schedule {}", schedule.display()))?;
        let file: ScheduleFile = serde_json::from_str(&text)
            .with_context(|| format!("parsing users schedule {}", schedule.display()))?;
        let timed = file.schema == USERS_SCHEMA_TIMED;
        ensure!(
            timed || file.schema == USERS_SCHEMA,
            "unknown users schedule schema {}",
            file.schema
        );
        let beside = |name: &str| {
            let path = Path::new(name);
            if path.is_absolute() {
                path.to_path_buf()
            } else {
                schedule
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(path)
            }
        };
        let templates = beside(&file.templates);
        let corpus = Arc::new(UsersCorpus::load(&templates)?);
        ensure!(
            file.client_headers
                || (file.hints == ClientHints::default() && file.hint_values.is_none()),
            "schedule hints need client_headers"
        );
        ensure!(
            file.hints.compaction == file.compactions.is_some(),
            "hints.compaction and a compactions file go together"
        );
        let values = match &file.hint_values {
            Some(name) => Some(Arc::new(load_hint_values(&beside(name))?)),
            None => None,
        };
        let compactions = match &file.compactions {
            Some(name) => Some(Arc::new(load_compactions(&beside(name))?)),
            None => None,
        };
        let client = file.client_headers.then(|| ClientSpec {
            users: file
                .plan
                .iter()
                .map(|user| UserClient {
                    class: user.cls.clone(),
                    tenant: user.tenant.clone().filter(|t| !t.trim().is_empty()),
                    tier: user.tier.clone().filter(|t| !t.trim().is_empty()),
                })
                .collect(),
            hints: file.hints,
            values,
            compactions,
        });
        let mut timing = Vec::with_capacity(file.plan.len());
        let mut plans = Vec::with_capacity(file.plan.len());
        for user in file.plan {
            let mut tmpls = Vec::with_capacity(user.entries.len());
            let mut times = Vec::with_capacity(user.entries.len());
            for e in user.entries {
                ensure!(
                    timed || (e.at_s.is_none() && e.until_s.is_none() && e.holds.is_empty()),
                    "a schedule entry with at_s, until_s or holds needs schema {USERS_SCHEMA_TIMED}"
                );
                tmpls.push(e.tmpl);
                times.push(EntryTiming {
                    at_ms: e.at_s.unwrap_or(0.0) * 1000.0,
                    until_ms: e.until_s.map(|s| s * 1000.0),
                    holds: e.holds.into_iter().map(|(n, s)| (n, s * 1000.0)).collect(),
                });
            }
            plans.push(tmpls);
            timing.push(times);
        }
        let mut users = Self::new(
            corpus,
            plans,
            file.horizon_s,
            file.cooldown_s,
            file.loss_cooldown_s,
        )?;
        users.client = client;
        if timed {
            users = users.with_timing(timing)?;
        }
        Ok(users)
    }

    pub(super) fn new(
        corpus: Arc<UsersCorpus>,
        plans: Vec<Vec<usize>>,
        horizon_s: f64,
        cooldown_s: f64,
        loss_cooldown_s: f64,
    ) -> Result<Self> {
        ensure!(!plans.is_empty(), "a users run needs at least one user");
        ensure!(
            plans.len() < 1_000_000,
            "copy keys allow fewer than 1,000,000 users"
        );
        for entries in &plans {
            ensure!(
                entries.len() < 1_000_000,
                "copy keys allow fewer than 1,000,000 entries per user"
            );
            for &t in entries {
                ensure!(
                    t < corpus.templates.len(),
                    "schedule names unknown template {t}"
                );
            }
        }
        for (name, v) in [
            ("horizon_s", horizon_s),
            ("cooldown_s", cooldown_s),
            ("loss_cooldown_s", loss_cooldown_s),
        ] {
            ensure!(v.is_finite() && v >= 0.0, "{name} must be finite and >= 0");
        }
        Ok(Self {
            corpus,
            plans,
            horizon_ms: horizon_s * 1000.0,
            cooldown_ms: cooldown_s * 1000.0,
            loss_cooldown_ms: loss_cooldown_s * 1000.0,
            timing: None,
            client: None,
        })
    }

    /// A timed run: per user and entry, the start floor, skip time and holds (ms). A hold names a
    /// template node that is not a root (roots are ready when the copy starts).
    pub(super) fn with_timing(mut self, timing: Vec<Vec<EntryTiming>>) -> Result<Self> {
        ensure!(
            timing.len() == self.plans.len(),
            "timing needs one list per user"
        );
        for (entries, times) in self.plans.iter().zip(&timing) {
            ensure!(
                entries.len() == times.len(),
                "timing needs one value per schedule entry"
            );
            for (&t, e) in entries.iter().zip(times) {
                ensure!(
                    e.at_ms.is_finite() && e.at_ms >= 0.0,
                    "at_s must be finite and >= 0"
                );
                ensure!(
                    e.until_ms.is_none_or(|u| u.is_finite() && u >= 0.0),
                    "until_s must be finite and >= 0"
                );
                let template = &self.corpus.templates[t];
                for &(node, until) in &e.holds {
                    ensure!(
                        (node as usize) < template.nodes.len(),
                        "hold names node {node} of template {t}, which has {} nodes",
                        template.nodes.len()
                    );
                    ensure!(
                        !template.roots.contains(&node),
                        "hold names root node {node} of template {t}: use at_s to delay a start"
                    );
                    ensure!(
                        until.is_finite() && until >= 0.0,
                        "a hold time must be finite and >= 0"
                    );
                }
            }
        }
        self.timing = Some(timing);
        Ok(self)
    }

    /// Entry `position` of user `user`'s timing, in a timed run.
    pub(super) fn entry_timing(&self, user: usize, position: usize) -> Option<&EntryTiming> {
        self.timing.as_ref().map(|t| &t[user][position])
    }

    /// Whether user `user` has left for good: a timed plan whose last entry has a skip time.
    pub(super) fn left_for_good(&self, user: usize) -> bool {
        self.timing
            .as_ref()
            .is_some_and(|t| t[user].last().is_some_and(|e| e.until_ms.is_some()))
    }
}

/// One instantiated copy of a template (one per agentic play of a users run).
#[derive(Debug, Clone, Copy)]
pub(super) struct UserCopy {
    pub(super) user: u32,
    pub(super) position: u32,
    pub(super) template: u32,
    pub(super) token_base: u32,
    pub(super) node_offset: usize,
    pub(super) freed: bool,
}

#[derive(Debug)]
pub(super) struct UsersRuntime {
    pub(super) spec: AgenticUsers,
    /// Next schedule position per user.
    pub(super) next_entry: Vec<usize>,
    /// By agentic play index.
    pub(super) copies: Vec<UserCopy>,
    next_token_base: u64,
    pub(super) users_out_of_entries: usize,
}

impl UsersRuntime {
    pub(super) fn new(spec: AgenticUsers) -> Self {
        let users = spec.plans.len();
        Self {
            spec,
            next_entry: vec![0; users],
            copies: Vec::new(),
            next_token_base: 0,
            users_out_of_entries: 0,
        }
    }

    pub(super) fn horizon_ms(&self) -> f64 {
        self.spec.horizon_ms
    }

    /// Reserves the block identity range of a new copy of template `template`.
    pub(super) fn reserve_tokens(&mut self, template: usize) -> Result<u32> {
        let base = self.next_token_base;
        let blocks = u64::from(self.spec.corpus.templates[template].blocks.max(1));
        let end = base + blocks;
        if end > u64::from(u32::MAX) {
            bail!(
                "users run exhausted the u32 block identity space after {} copies",
                self.copies.len()
            );
        }
        self.next_token_base = end;
        Ok(base as u32)
    }

    pub(super) fn key(copy: &UserCopy) -> String {
        format!("{:06}{:06}", copy.user, copy.position)
    }

    /// The prompt's block identities for node `node` of copy `copy`.
    pub(super) fn hash_ids(&self, copy: &UserCopy, node: usize) -> Vec<u32> {
        let mut ids = self.spec.corpus.templates[copy.template as usize].ranks(node);
        for id in &mut ids {
            *id += copy.token_base;
        }
        ids
    }

    /// The client's request for node `node` of copy `copy`: its headers and
    /// `nvext.agent_hints` `None` unless
    /// the schedule sets `client_headers`.
    pub(super) fn client_metadata(
        &self,
        copy: &UserCopy,
        node: usize,
    ) -> Option<serde_json::Value> {
        let spec = self.spec.client.as_ref()?;
        let user = &spec.users[copy.user as usize];
        let template = &self.spec.corpus.templates[copy.template as usize];
        let n = &template.nodes[node];
        let identity = self.identity(copy, node);
        let mut headers = serde_json::Map::new();
        let mut put = |name: &str, value: String| {
            headers.insert(name.to_string(), serde_json::Value::String(value));
        };
        put("x-dynamo-meta-policy-class", user.class.clone());
        if let Some(tenant) = &user.tenant {
            put("x-dynamo-meta-tenant", tenant.clone());
        }
        if let Some(tier) = &user.tier {
            put("x-dynamo-meta-tier", tier.clone());
        }
        put("x-dynamo-session-id", identity.conversation_id.clone());
        if let Some(parent) = template.parent_session(node) {
            let key = Self::key(copy);
            put("x-dynamo-parent-session-id", format!("cp{key}:{parent}"));
        }
        if template.session_last[node] {
            put("x-dynamo-session-final", "true".to_string());
        }
        if spec.hints.compaction
            && spec
                .compactions
                .as_ref()
                .is_some_and(|ids| ids.contains(&n.request_id))
        {
            put(COMPACTED_HEADER, "true".to_string());
        }
        // The turn's stable id, the same on every attempt (a 429 retry resends this request).
        put("x-dynamo-turn-id", identity.request_id.clone());
        put("x-request-id", identity.request_id);
        let mut hints = serde_json::Map::new();
        if let Some(values) = &spec.values {
            // The file is the only source: a request without a row, or a value it leaves out,
            // sends no hint.
            let v = values.get(&n.request_id).copied().unwrap_or_default();
            let mut put = |name: &str, on: bool, value: Option<u32>| {
                if let (true, Some(value)) = (on, value) {
                    hints.insert(name.into(), value.into());
                }
            };
            put("osl", spec.hints.osl, v.osl);
            put("next_request_ms", spec.hints.next_turn, v.next_request_ms);
            put("next_new_tokens", spec.hints.next_turn, v.next_new_tokens);
        } else if spec.hints.osl {
            hints.insert("osl".into(), clamp_u32(n.output_length as f64).into());
        }
        if spec.values.is_none()
            && spec.hints.next_turn
            && let Some((next, delay_ms)) = template.next_turn[node]
        {
            let next = &template.nodes[next as usize];
            let block = self.spec.corpus.block_size;
            let new_tokens = next
                .input_length
                .saturating_sub(next.prefix as usize * block);
            hints.insert("next_request_ms".into(), clamp_u32(delay_ms.round()).into());
            hints.insert(
                "next_new_tokens".into(),
                clamp_u32(new_tokens as f64).into(),
            );
        }
        let mut client = serde_json::Map::new();
        client.insert("headers".into(), serde_json::Value::Object(headers));
        if !hints.is_empty() {
            client.insert(
                "nvext".into(),
                serde_json::json!({ "agent_hints": serde_json::Value::Object(hints) }),
            );
        }
        Some(serde_json::json!({ CLIENT_METADATA_KEY: serde_json::Value::Object(client) }))
    }

    /// Request id, play id, conversation id and identity of node `node` of copy `copy`.
    pub(super) fn identity(&self, copy: &UserCopy, node: usize) -> AgenticRuntimeIdentity {
        let template = &self.spec.corpus.templates[copy.template as usize];
        let n = &template.nodes[node];
        let key = Self::key(copy);
        AgenticRuntimeIdentity {
            request_id: format!("cp{key}:{}", n.request_id),
            play_id: format!("users:{key}"),
            conversation_id: format!("cp{key}:{}", n.session_id),
            lane_id: Some(format!("lane:{}", copy.user)),
            root_id: None,
            parent_id: n
                .spawn_parent
                .map(|p| format!("cp{key}:{}", template.nodes[p as usize].request_id)),
            cache_id: None,
            lineage: None,
        }
    }
}

/// A dry run: plays `users` against a
/// zero-latency server (every request completes at once, none is refused) and returns the request
/// dump, one canonical JSON line per request, sorted by (`t_ms`, `request_id`). Another
/// client that plays the same schedule can be compared with it.
pub fn client_dry_run_dump(users: AgenticUsers) -> Result<Vec<String>> {
    let block_size = users.corpus.block_size;
    let mut driver = super::WorkloadDriver::new_agentic_users(users, block_size, true)?;
    let mut rows: Vec<(u64, String, String)> = Vec::new();
    let mut now_ms = 0.0;
    loop {
        let ready = driver.pop_ready(now_ms, usize::MAX);
        if ready.is_empty() {
            match driver.next_ready_time_ms() {
                Some(next) if next > now_ms => {
                    now_ms = next;
                    continue;
                }
                Some(_) => bail!("users dry run made no progress at {now_ms} ms"),
                None => break,
            }
        }
        for turn in &ready {
            let request_id = turn.authored_request_id.clone().unwrap_or_default();
            let client = turn
                .request
                .replay_context
                .as_ref()
                .and_then(|c| c.metadata.get(CLIENT_METADATA_KEY));
            let headers = client
                .and_then(|c| c.get("headers"))
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            let mut line = serde_json::json!({
                "t_ms": now_ms.round() as u64,
                "request_id": request_id,
                "attempt": 0,
                "headers": headers,
                "input_tokens": turn.request.tokens.len(),
                "max_tokens": turn.request.max_output_tokens,
            });
            // The dump always has `nvext`, `{}` without hints; the request leaves it out.
            line["nvext"] = client
                .and_then(|c| c.get("nvext"))
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            rows.push((now_ms.round() as u64, request_id, canonical_json(&line)));
        }
        for turn in ready {
            driver.on_complete(turn.request_uuid, now_ms)?;
        }
    }
    rows.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    Ok(rows.into_iter().map(|(_, _, line)| line).collect())
}

/// JSON with object keys sorted at every level, whatever map order serde_json was built with.
fn canonical_json(value: &serde_json::Value) -> String {
    fn sort(value: &serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Object(map) => {
                let sorted: std::collections::BTreeMap<&String, serde_json::Value> =
                    map.iter().map(|(k, v)| (k, sort(v))).collect();
                serde_json::to_value(sorted).expect("a map of JSON values serializes")
            }
            serde_json::Value::Array(items) => {
                serde_json::Value::Array(items.iter().map(sort).collect())
            }
            other => other.clone(),
        }
    }
    serde_json::to_string(&sort(value)).expect("JSON values serialize")
}

fn clamp_u32(v: f64) -> u32 {
    if v.is_finite() && v > 0.0 {
        v.min(f64::from(u32::MAX)) as u32
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::loadgen::WorkloadDriver;

    // Template 0: r0 (2 blocks), then r1 after r0 completes plus 1 s (r0's 2 blocks plus 1 new).
    // Template 1: one request of 1 block.
    fn corpus() -> Arc<UsersCorpus> {
        let rows = [
            r#"{"i":0,"blocks":3,"nodes":[["t0:r0","t0:s",8,2,0.0,[],-1,0,[0,1]],["t0:r1","t0:s",12,2,0.0,[[0,1,1000.0,0]],0,2,[2]]]}"#,
            r#"{"i":1,"blocks":1,"nodes":[["t1:r0","t1:s",4,1,0.0,[],-1,0,[0]]]}"#,
        ];
        let templates = rows
            .iter()
            .map(|r| UsersCorpus::template(serde_json::from_str(r).unwrap(), 4).unwrap())
            .collect();
        Arc::new(UsersCorpus {
            templates,
            block_size: 4,
        })
    }

    fn driver(horizon_s: f64) -> WorkloadDriver {
        let users = AgenticUsers::new(
            corpus(),
            vec![vec![0, 1], vec![1, 0]],
            horizon_s,
            2.0,
            120.0,
        )
        .unwrap();
        WorkloadDriver::new_agentic_users(users, 4, true).unwrap()
    }

    fn id(turn: &crate::replay::loadgen::ReadyTurn) -> String {
        turn.authored_request_id.clone().unwrap()
    }

    #[test]
    fn templates_rebuild_prompts_from_deltas() {
        let c = corpus();
        assert_eq!(c.templates[0].ranks(0), vec![0, 1]);
        assert_eq!(c.templates[0].ranks(1), vec![0, 1, 2]);
        assert_eq!(c.templates[0].roots, vec![0]);
    }

    #[test]
    fn users_play_their_entries_in_order_with_cooldown_and_own_blocks() {
        let mut d = driver(3600.0);
        let mut first = d.pop_ready(0.0, usize::MAX);
        first.sort_by_key(id);
        let ids = first.iter().map(id).collect::<Vec<_>>();
        assert_eq!(ids, vec!["cp000000000000:t0:r0", "cp000001000000:t1:r0"]);
        // Copies of different templates (and of the same one, below) never share blocks.
        let a0 = first[0].request.tokens.clone();
        let b0 = first[1].request.tokens.clone();
        assert!(a0.iter().all(|t| !b0.contains(t)));
        // User 1's play ends at 5 s; its next entry (template 0) starts after the 2 s cooldown.
        d.on_complete(first[1].request_uuid, 5000.0).unwrap();
        assert_eq!(d.next_ready_time_ms(), Some(7000.0));
        assert!(d.pop_ready(6999.0, usize::MAX).is_empty());
        let second = d.pop_ready(7000.0, usize::MAX);
        assert_eq!(
            second.iter().map(id).collect::<Vec<_>>(),
            vec!["cp000001000001:t0:r0"]
        );
        let c0 = second[0].request.tokens.clone();
        assert!(
            c0.iter().all(|t| !a0.contains(t)),
            "two copies of one template share no blocks"
        );
        // Within a copy, the next request extends the previous prompt (released 1 s after completion).
        d.on_complete(first[0].request_uuid, 10_000.0).unwrap();
        assert!(d.pop_ready(10_999.0, usize::MAX).is_empty());
        let next = d.pop_ready(11_000.0, usize::MAX);
        assert_eq!(id(&next[0]), "cp000000000000:t0:r1");
        let a1 = next[0].request.tokens.clone();
        assert_eq!(&a1[..a0.len()], &a0[..]);
        assert_eq!(a1.len(), 12);
    }

    #[test]
    fn nothing_is_dispatched_at_or_after_the_horizon() {
        let mut d = driver(10.0);
        let mut first = d.pop_ready(0.0, usize::MAX);
        first.sort_by_key(id);
        // User 0's second request would be ready at 9.5 s + 1 s, past the 10 s horizon.
        d.on_complete(first[0].request_uuid, 9500.0).unwrap();
        // User 1's next play would start at 9 s + 2 s.
        d.on_complete(first[1].request_uuid, 9000.0).unwrap();
        assert_eq!(d.next_ready_time_ms(), None);
        assert!(d.pop_ready(20_000.0, usize::MAX).is_empty());
        assert!(d.is_drained());
    }

    fn timed(at_s: f64, until_s: Option<f64>, holds: Vec<(u32, f64)>) -> EntryTiming {
        EntryTiming {
            at_ms: at_s * 1000.0,
            until_ms: until_s.map(|s| s * 1000.0),
            holds: holds.into_iter().map(|(n, s)| (n, s * 1000.0)).collect(),
        }
    }

    #[test]
    fn timed_users_join_at_their_time_and_skip_entries_after_leaving() {
        // User 0 joins at 100 s. User 1 plays template 1, then an entry it has left by (until 4 s),
        // then joins again at 50 s with template 0.
        let users = AgenticUsers::new(corpus(), vec![vec![1], vec![1, 1, 0]], 3600.0, 2.0, 120.0)
            .unwrap()
            .with_timing(vec![
                vec![timed(100.0, None, vec![])],
                vec![
                    timed(0.0, Some(4.0), vec![]),
                    timed(0.0, Some(4.0), vec![]),
                    timed(50.0, None, vec![]),
                ],
            ])
            .unwrap();
        let mut d = WorkloadDriver::new_agentic_users(users, 4, true).unwrap();
        let first = d.pop_ready(0.0, usize::MAX);
        assert_eq!(
            first.iter().map(id).collect::<Vec<_>>(),
            vec!["cp000001000000:t1:r0"]
        );
        // Done at 5 s: the next entry would start at 7 s, after its until (4 s), so it is skipped.
        d.on_complete(first[0].request_uuid, 5000.0).unwrap();
        assert_eq!(d.next_ready_time_ms(), Some(50_000.0));
        assert!(d.pop_ready(49_999.0, usize::MAX).is_empty());
        let back = d.pop_ready(50_000.0, usize::MAX);
        assert_eq!(
            back.iter().map(id).collect::<Vec<_>>(),
            vec!["cp000001000002:t0:r0"]
        );
        assert!(d.pop_ready(99_999.0, usize::MAX).is_empty());
        let joined = d.pop_ready(100_000.0, usize::MAX);
        assert_eq!(
            joined.iter().map(id).collect::<Vec<_>>(),
            vec!["cp000000000000:t1:r0"]
        );
    }

    #[test]
    fn a_hold_keeps_a_later_turn_until_its_time() {
        let users = AgenticUsers::new(corpus(), vec![vec![0]], 3600.0, 2.0, 120.0)
            .unwrap()
            .with_timing(vec![vec![timed(0.0, None, vec![(1, 60.0)])]])
            .unwrap();
        let mut d = WorkloadDriver::new_agentic_users(users, 4, true).unwrap();
        let first = d.pop_ready(0.0, usize::MAX);
        d.on_complete(first[0].request_uuid, 5000.0).unwrap();
        // Without the hold r1 is ready at 6 s; held, at 60 s.
        assert_eq!(d.next_ready_time_ms(), Some(60_000.0));
        assert!(d.pop_ready(59_999.0, usize::MAX).is_empty());
        assert_eq!(
            id(&d.pop_ready(60_000.0, usize::MAX)[0]),
            "cp000000000000:t0:r1"
        );
    }

    #[test]
    fn a_user_that_left_is_not_out_of_entries() {
        let users = AgenticUsers::new(corpus(), vec![vec![1], vec![1]], 3600.0, 2.0, 120.0)
            .unwrap()
            .with_timing(vec![
                vec![timed(0.0, Some(30.0), vec![])],
                vec![timed(0.0, None, vec![])],
            ])
            .unwrap();
        let mut d = WorkloadDriver::new_agentic_users(users, 4, true).unwrap();
        let first = d.pop_ready(0.0, usize::MAX);
        for t in &first {
            d.on_complete(t.request_uuid, 5000.0).unwrap();
        }
        assert!(d.pop_ready(10_000.0, usize::MAX).is_empty());
        // User 1 (no until on its last entry) ran out; user 0 left.
        assert_eq!(d.users_out_of_entries(), Some(1));
    }

    #[test]
    fn timing_is_validated() {
        let new = || AgenticUsers::new(corpus(), vec![vec![0]], 3600.0, 2.0, 120.0).unwrap();
        assert!(
            new()
                .with_timing(vec![vec![timed(0.0, None, vec![(0, 5.0)])]])
                .is_err(),
            "a root"
        );
        assert!(
            new()
                .with_timing(vec![vec![timed(0.0, None, vec![(2, 5.0)])]])
                .is_err(),
            "no node 2"
        );
        assert!(
            new()
                .with_timing(vec![vec![timed(-1.0, None, vec![])]])
                .is_err()
        );
        assert!(new().with_timing(vec![]).is_err());
    }

    #[test]
    fn timing_fields_need_the_timed_schema() {
        let dir = std::env::temp_dir().join(format!("users-timed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let templates = dir.join("templates.jsonl");
        std::fs::write(
            &templates,
            concat!(
                r#"{"schema":"aisim.users.templates","version":1,"block_size":4,"templates":1,"cold":1}"#,
                "\n",
                r#"{"i":0,"blocks":1,"nodes":[["t1:r0","t1:s",4,1,0.0,[],-1,0,[0]]]}"#,
                "\n"
            ),
        )
        .unwrap();
        let schedule = |schema: &str| {
            let path = dir.join(format!("{schema}.json"));
            let text = format!(
                r#"{{"schema":"{schema}","horizon_s":60,"templates":"{}","plan":[{{"cls":"priority","entries":[{{"tmpl":0,"at_s":5}}]}}]}}"#,
                templates.display()
            );
            std::fs::write(&path, text).unwrap();
            AgenticUsers::load(&path)
        };
        assert!(schedule(USERS_SCHEMA).is_err());
        let users = schedule(USERS_SCHEMA_TIMED).unwrap();
        assert_eq!(users.entry_timing(0, 0).unwrap().at_ms, 5000.0);
    }

    fn client(users: &mut AgenticUsers, hints: ClientHints) {
        users.client = Some(ClientSpec {
            users: vec![
                UserClient {
                    class: "standard".into(),
                    tenant: Some("A".into()),
                    tier: Some("gold".into()),
                },
                UserClient {
                    class: "best_effort".into(),
                    tenant: Some("C".into()),
                    tier: Some("bronze".into()),
                },
            ],
            hints,
            values: None,
            compactions: None,
        });
    }

    #[test]
    fn hint_values_are_the_only_hint_source_when_given() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hints.jsonl");
        std::fs::write(
            &path,
            concat!(
                r#"{"request_id":"t0:r0","osl":7,"next_request_ms":250,"next_new_tokens":5}"#,
                "\n",
                r#"{"request_id":"t0:r1","next_request_ms":40}"#,
                "\n",
            ),
        )
        .unwrap();
        let values = load_hint_values(&path).unwrap();
        let mut users =
            AgenticUsers::new(corpus(), vec![vec![0], vec![1]], 3600.0, 2.0, 120.0).unwrap();
        client(
            &mut users,
            ClientHints {
                osl: true,
                next_turn: true,
                ..ClientHints::default()
            },
        );
        users.client.as_mut().unwrap().values = Some(Arc::new(values.clone()));
        let mut d = WorkloadDriver::new_agentic_users(users, 4, true).unwrap();
        let mut first = d.pop_ready(0.0, usize::MAX);
        first.sort_by_key(id);
        assert_eq!(
            client_of(&first[0])["nvext"]["agent_hints"],
            serde_json::json!({"osl": 7, "next_request_ms": 250, "next_new_tokens": 5})
        );
        // t1:r0 has no row: no hints at all, not the template-derived osl.
        assert!(client_of(&first[1]).get("nvext").is_none());
        d.on_complete(first[0].request_uuid, 0.0).unwrap();
        let next = d.pop_ready(1000.0, usize::MAX);
        // t0:r1's row has only next_request_ms, sent although the template rule gives none.
        assert_eq!(
            client_of(&next[0])["nvext"]["agent_hints"],
            serde_json::json!({"next_request_ms": 40})
        );
        // The switches still apply: next_turn off sends only osl.
        let mut users = AgenticUsers::new(corpus(), vec![vec![0]], 3600.0, 2.0, 120.0).unwrap();
        client(
            &mut users,
            ClientHints {
                osl: true,
                next_turn: false,
                ..ClientHints::default()
            },
        );
        users.client.as_mut().unwrap().values = Some(Arc::new(values));
        let mut d = WorkloadDriver::new_agentic_users(users, 4, true).unwrap();
        let turn = d.pop_ready(0.0, usize::MAX).remove(0);
        assert_eq!(
            client_of(&turn)["nvext"]["agent_hints"],
            serde_json::json!({"osl": 7})
        );
        // A duplicate row is an error.
        std::fs::write(&path, "{\"request_id\":\"a\"}\n{\"request_id\":\"a\"}\n").unwrap();
        assert!(load_hint_values(&path).is_err());
        // Parse rules.
        let parse = |row: &str| {
            std::fs::write(&path, row).unwrap();
            load_hint_values(&path).map(|v| v.get("a").copied())
        };
        assert_eq!(
            parse(r#"{"request_id":"a","next_request_ms":1000.5,"osl":null}"#).unwrap(),
            Some(NodeHintValues {
                osl: None,
                next_request_ms: Some(1001),
                next_new_tokens: None
            })
        );
        for bad in [
            r#"{"request_id":"a","osl":2.5}"#,
            r#"{"request_id":"a","osl":20.0}"#,
            r#"{"request_id":"a","next_new_tokens":-1}"#,
            r#"{"request_id":"a","next_request_ms":-0.5}"#,
            r#"{"request_id":"a","osl":true}"#,
            r#"{"request_id":"a","next_request_ms":false}"#,
            r#"{"request_id":"a","fanout":2}"#,
            r#"{"request_id":7}"#,
            r#"{"osl":1}"#,
        ] {
            assert!(parse(bad).is_err(), "{bad} must be rejected");
        }
    }

    fn client_of(turn: &crate::replay::loadgen::ReadyTurn) -> serde_json::Value {
        turn.request.replay_context.as_ref().unwrap().metadata[CLIENT_METADATA_KEY].clone()
    }

    #[test]
    fn the_client_puts_identity_session_and_hints_on_each_request() {
        let mut users =
            AgenticUsers::new(corpus(), vec![vec![0], vec![1]], 3600.0, 2.0, 120.0).unwrap();
        client(
            &mut users,
            ClientHints {
                osl: true,
                next_turn: true,
                ..ClientHints::default()
            },
        );
        let mut d = WorkloadDriver::new_agentic_users(users, 4, true).unwrap();
        let mut first = d.pop_ready(0.0, usize::MAX);
        first.sort_by_key(id);
        let r0 = client_of(&first[0]);
        assert_eq!(
            r0["headers"],
            serde_json::json!({
                "x-dynamo-meta-policy-class": "standard",
                "x-dynamo-meta-tenant": "A",
                "x-dynamo-meta-tier": "gold",
                "x-dynamo-session-id": "cp000000000000:t0:s",
                "x-dynamo-turn-id": "cp000000000000:t0:r0",
                "x-request-id": "cp000000000000:t0:r0",
            })
        );
        // r1 follows r0's completion after 1 s and adds 12 - 2 x 4 = 4 new tokens.
        assert_eq!(
            r0["nvext"]["agent_hints"],
            serde_json::json!({"osl": 2, "next_request_ms": 1000, "next_new_tokens": 4})
        );
        // User 1's only request ends its session: final, no next-turn hints.
        let other = client_of(&first[1]);
        assert_eq!(other["headers"]["x-dynamo-session-final"], "true");
        assert_eq!(other["headers"]["x-dynamo-meta-tier"], "bronze");
        assert_eq!(other["nvext"]["agent_hints"], serde_json::json!({"osl": 1}));
        d.on_complete(first[0].request_uuid, 5000.0).unwrap();
        let next = d.pop_ready(6000.0, usize::MAX);
        let r1 = client_of(&next[0]);
        assert_eq!(r1["headers"]["x-dynamo-session-final"], "true");
        assert_eq!(r1["headers"]["x-request-id"], "cp000000000000:t0:r1");
        assert_eq!(r1["headers"]["x-dynamo-turn-id"], "cp000000000000:t0:r1");
        assert_eq!(r1["nvext"]["agent_hints"], serde_json::json!({"osl": 2}));
    }

    #[test]
    fn a_compactions_file_with_a_bad_row_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("compactions.jsonl");
        std::fs::write(&path, "{\"request_id\":\"t0:r1\"}\n\n").unwrap();
        assert_eq!(
            load_compactions(&path).unwrap(),
            Compactions::from(["t0:r1".to_string()])
        );
        for bad in [
            r#"{"request_id":"a","stop":true}"#,
            r#"{"request_id":1}"#,
            "{}",
            "{\"request_id\":\"a\"}\n{\"request_id\":\"a\"}",
        ] {
            std::fs::write(&path, bad).unwrap();
            assert!(load_compactions(&path).is_err(), "{bad} must be rejected");
        }
    }

    /// `hints.compaction`: only the file's requests carry the header; off, none does.
    #[test]
    fn the_compaction_hint_is_sent_only_on_the_listed_requests() {
        let run = |on: bool| {
            let mut users =
                AgenticUsers::new(corpus(), vec![vec![0], vec![1]], 3600.0, 2.0, 120.0).unwrap();
            client(
                &mut users,
                ClientHints {
                    compaction: on,
                    ..ClientHints::default()
                },
            );
            let ids = Compactions::from(["t0:r1".to_string()]);
            users.client.as_mut().unwrap().compactions = Some(Arc::new(ids));
            let mut d = WorkloadDriver::new_agentic_users(users, 4, true).unwrap();
            let mut first = d.pop_ready(0.0, usize::MAX);
            first.sort_by_key(id);
            d.on_complete(first[0].request_uuid, 0.0).unwrap();
            let next = d.pop_ready(1000.0, usize::MAX);
            [&first[0], &first[1], &next[0]]
                .map(|t| client_of(t)["headers"].get(COMPACTED_HEADER).cloned())
        };
        assert_eq!(run(true), [None, None, Some("true".into())]);
        assert_eq!(run(false), [None, None, None]);
    }

    #[test]
    fn without_client_headers_requests_carry_no_client_metadata() {
        let mut d = driver(3600.0);
        for turn in d.pop_ready(0.0, usize::MAX) {
            assert!(
                turn.request
                    .replay_context
                    .as_ref()
                    .unwrap()
                    .metadata
                    .get(CLIENT_METADATA_KEY)
                    .is_none()
            );
        }
    }

    #[test]
    fn the_next_turn_hint_names_only_the_sessions_next_node() {
        // r1 follows r0 on dispatch, r2 follows r0 on completion: r0's next node is r1, so r0
        // has no next-turn hint even though a later node of its session would qualify.
        // r1's next node r2 depends on r0, not r1: no hint either.
        let row = r#"{"i":0,"blocks":3,"nodes":[["r0","s",8,2,0.0,[],-1,0,[0,1]],["r1","s",8,2,0.0,[[0,0,0.0,0]],0,2,[]],["r2","s",12,2,0.0,[[0,1,500.0,0]],0,2,[2]]]}"#;
        let t = UsersCorpus::template(serde_json::from_str(row).unwrap(), 4).unwrap();
        assert_eq!(t.next_turn, vec![None, None, None]);
        assert_eq!(t.session_last, vec![false, false, true]);
        let row = r#"{"i":0,"blocks":3,"nodes":[["r0","s",8,2,0.0,[],-1,0,[0,1]],["r1","s",12,2,0.0,[[0,1,500.4,0]],0,2,[2]]]}"#;
        let t = UsersCorpus::template(serde_json::from_str(row).unwrap(), 4).unwrap();
        assert_eq!(t.next_turn, vec![Some((1, 500.4)), None]);
    }

    #[test]
    fn a_warm_cut_member_keeps_its_parent_session_header() {
        // A warm cut of a play: the root's spawning request fell before the cut. Sub-agent `a` was
        // running at the cut (a0 has no dependency left), `b` is spawned by a live root request,
        // and `w` names a parent session absent from the copy.
        let row = r#"{"i":0,"blocks":1,"spawned_by":{"a":"root","w":"gone"},"nodes":[
            ["r1","root",4,1,0.0,[],-1,0,[0]],
            ["a0","a",4,1,0.0,[],-1,0,[0]],
            ["a1","a",4,1,0.0,[[1,1,0.0,0]],1,1,[]],
            ["b0","b",4,1,0.0,[[0,0,0.0,1]],0,1,[]],
            ["w0","w",4,1,0.0,[],-1,0,[0]]]}"#;
        let t = UsersCorpus::template(serde_json::from_str(row).unwrap(), 4).unwrap();
        let parents: Vec<_> = (0..5).map(|i| t.parent_session(i)).collect();
        // Every request of a member session names its parent, not only the spawned one.
        assert_eq!(
            parents,
            vec![None, Some("root"), Some("root"), Some("root"), Some("gone")]
        );
        let corpus = Arc::new(UsersCorpus {
            templates: vec![t],
            block_size: 4,
        });
        let mut users = AgenticUsers::new(corpus, vec![vec![0]], 3600.0, 2.0, 120.0).unwrap();
        client(&mut users, ClientHints::default());
        let dump = client_dry_run_dump(users).unwrap();
        let parent: std::collections::BTreeMap<String, Option<String>> = dump
            .iter()
            .map(|line| {
                let row: serde_json::Value = serde_json::from_str(line).unwrap();
                let h = &row["headers"];
                (
                    row["request_id"].as_str().unwrap().to_string(),
                    h.get("x-dynamo-parent-session-id")
                        .map(|v| v.as_str().unwrap().to_string()),
                )
            })
            .collect();
        let want = |s: &str| Some(format!("cp000000000000:{s}"));
        assert_eq!(parent["cp000000000000:r1"], None);
        assert_eq!(parent["cp000000000000:a0"], want("root"));
        assert_eq!(parent["cp000000000000:a1"], want("root"));
        assert_eq!(parent["cp000000000000:b0"], want("root"));
        assert_eq!(parent["cp000000000000:w0"], want("gone"));
        // Refused: an unknown session, a session already linked by a spawn, no parent.
        for bad in [
            r#"{"x":"root"}"#,
            r#"{"b":"root"}"#,
            r#"{"a":""}"#,
            r#"{"a":"a"}"#,
        ] {
            let row = format!(
                r#"{{"i":0,"blocks":1,"spawned_by":{bad},"nodes":[["r1","root",4,1,0.0,[],-1,0,[0]],["a0","a",4,1,0.0,[],-1,0,[0]],["b0","b",4,1,0.0,[[0,0,0.0,1]],0,1,[]]]}}"#
            );
            assert!(
                UsersCorpus::template(serde_json::from_str(&row).unwrap(), 4).is_err(),
                "{bad} must be refused"
            );
        }
    }

    #[test]
    fn a_member_names_its_parent_on_every_request_even_when_its_spawn_is_a_later_row() {
        // `c`'s spawned row (c1) is not its first in row order or request order (c0 runs
        // first, after r1's completion by a replay barrier). Both name the root; the root none.
        let row = r#"{"i":0,"blocks":1,"nodes":[
            ["r1","root",4,1,0.0,[],-1,0,[0]],
            ["c0","c",4,1,0.0,[[0,1,0.0,3]],0,1,[]],
            ["c1","c",4,1,0.0,[[1,1,0.0,0],[0,0,0.0,1]],0,1,[]]]}"#;
        let t = UsersCorpus::template(serde_json::from_str(row).unwrap(), 4).unwrap();
        let parents: Vec<_> = (0..3).map(|i| t.parent_session(i)).collect();
        assert_eq!(parents, vec![None, Some("root"), Some("root")]);
    }

    #[test]
    fn final_and_next_turn_follow_send_order_not_row_order() {
        // Rows in lexical request-id order (outer:10 before outer:2), a sequence chain
        // 0 -> 1 -> 2 -> 10 in send order. The final goes on outer:10, the hints chain 0, 1, 2, 10.
        let row = r#"{"i":0,"blocks":1,"nodes":[
            ["s:outer:0","s",4,1,0.0,[],-1,0,[0]],
            ["s:outer:1","s",4,1,0.0,[[0,1,5.0,0]],0,1,[]],
            ["s:outer:10","s",4,1,0.0,[[3,1,7.0,0]],0,1,[]],
            ["s:outer:2","s",4,1,0.0,[[1,1,6.0,0]],0,1,[]]]}"#;
        let t = UsersCorpus::template(serde_json::from_str(row).unwrap(), 4).unwrap();
        assert_eq!(t.session_last, vec![false, false, true, false]);
        assert_eq!(
            t.next_turn,
            vec![Some((1, 5.0)), Some((3, 6.0)), None, Some((2, 7.0))]
        );
        // Equal depth: natural request-id order, then row.
        assert_eq!(
            natural_cmp("s:outer:2", "s:outer:10"),
            std::cmp::Ordering::Less
        );
        assert_eq!(natural_cmp("a:007", "a:7"), std::cmp::Ordering::Equal);
        // The client puts the final on outer:10 only.
        let corpus = Arc::new(UsersCorpus {
            templates: vec![t],
            block_size: 4,
        });
        let mut users = AgenticUsers::new(corpus, vec![vec![0]], 3600.0, 2.0, 120.0).unwrap();
        client(&mut users, ClientHints::default());
        let finals: Vec<String> = client_dry_run_dump(users)
            .unwrap()
            .iter()
            .filter_map(|line| {
                let row: serde_json::Value = serde_json::from_str(line).unwrap();
                row["headers"]
                    .get("x-dynamo-session-final")
                    .map(|_| row["request_id"].as_str().unwrap().to_string())
            })
            .collect();
        assert_eq!(finals, vec!["cp000000000000:s:outer:10"]);
        // A cycle is refused.
        let cyc = r#"{"i":0,"blocks":1,"nodes":[
            ["r0","s",4,1,0.0,[],-1,0,[0]],
            ["r1","s",4,1,0.0,[[2,1,0.0,0]],0,1,[]],
            ["r2","s",4,1,0.0,[[1,1,0.0,0]],0,1,[]]]}"#;
        assert!(UsersCorpus::template(serde_json::from_str(cyc).unwrap(), 4).is_err());
    }

    #[test]
    fn hints_off_send_headers_only() {
        let mut users =
            AgenticUsers::new(corpus(), vec![vec![0], vec![1]], 3600.0, 2.0, 120.0).unwrap();
        client(&mut users, ClientHints::default());
        let mut d = WorkloadDriver::new_agentic_users(users, 4, true).unwrap();
        for turn in d.pop_ready(0.0, usize::MAX) {
            let c = client_of(&turn);
            assert!(c.get("nvext").is_none());
            assert!(c["headers"].get("x-dynamo-session-id").is_some());
        }
    }

    #[test]
    fn a_dump_line_without_hints_has_an_empty_nvext() {
        let mut users = AgenticUsers::new(corpus(), vec![vec![1]], 10.0, 2.0, 120.0).unwrap();
        client(&mut users, ClientHints::default());
        let dump = client_dry_run_dump(users).unwrap();
        let row: serde_json::Value = serde_json::from_str(&dump[0]).unwrap();
        assert_eq!(row["nvext"], serde_json::json!({}));
    }

    #[test]
    fn the_dry_run_dump_is_closed_loop_on_a_zero_latency_server() {
        let mut users =
            AgenticUsers::new(corpus(), vec![vec![0, 1], vec![1]], 10.0, 2.0, 120.0).unwrap();
        client(
            &mut users,
            ClientHints {
                osl: true,
                next_turn: true,
                ..ClientHints::default()
            },
        );
        let dump = client_dry_run_dump(users).unwrap();
        let rows: Vec<serde_json::Value> = dump
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let at = rows
            .iter()
            .map(|r| {
                (
                    r["t_ms"].as_u64().unwrap(),
                    r["request_id"].as_str().unwrap().to_string(),
                )
            })
            .collect::<Vec<_>>();
        // User 0: r0 at 0, r1 1 s after r0's instant completion, its next play 2 s (cooldown) later.
        // User 1: one play at 0; its schedule then runs out.
        assert_eq!(
            at,
            vec![
                (0, "cp000000000000:t0:r0".to_string()),
                (0, "cp000001000000:t1:r0".to_string()),
                (1000, "cp000000000000:t0:r1".to_string()),
                (3000, "cp000000000001:t1:r0".to_string()),
            ]
        );
        assert_eq!(rows[0]["input_tokens"], 8);
        assert_eq!(rows[0]["max_tokens"], 2);
        assert_eq!(rows[0]["attempt"], 0);
        // Keys are sorted at every level, so the dump is byte-comparable across drivers.
        assert!(dump[0].starts_with(r#"{"attempt":0,"headers":{"x-dynamo-meta-policy-class":"#));
        assert_eq!(
            dump,
            client_dry_run_dump({
                let mut u =
                    AgenticUsers::new(corpus(), vec![vec![0, 1], vec![1]], 10.0, 2.0, 120.0)
                        .unwrap();
                client(
                    &mut u,
                    ClientHints {
                        osl: true,
                        next_turn: true,
                        ..ClientHints::default()
                    },
                );
                u
            })
            .unwrap(),
            "the dump is deterministic"
        );
    }

    #[test]
    fn schedule_client_fields_load_and_hints_need_client_headers() {
        let dir = std::env::temp_dir().join(format!("users-client-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let templates = dir.join("templates.jsonl");
        std::fs::write(
            &templates,
            concat!(
                r#"{"schema":"aisim.users.templates","version":1,"block_size":4,"templates":1,"cold":1}"#,
                "\n",
                r#"{"i":0,"blocks":1,"nodes":[["t1:r0","t1:s",4,1,0.0,[],-1,0,[0]]]}"#,
                "\n"
            ),
        )
        .unwrap();
        let load = |name: &str, extra: &str| {
            let path = dir.join(format!("{name}.json"));
            let text = format!(
                r#"{{"schema":"{USERS_SCHEMA}","horizon_s":60,"templates":"{}"{extra},"plan":[{{"cls":"standard","tenant":"A","tier":"silver","entries":[{{"tmpl":0}}]}}]}}"#,
                templates.display()
            );
            std::fs::write(&path, text).unwrap();
            AgenticUsers::load(&path)
        };
        assert!(
            load("plain", "").unwrap().client.is_none(),
            "old files stay header-free"
        );
        let on = load("on", r#","client_headers":true,"hints":{"osl":true}"#).unwrap();
        let spec = on.client.unwrap();
        assert_eq!(spec.users[0].tier.as_deref(), Some("silver"));
        assert!(spec.hints.osl && !spec.hints.next_turn);
        assert!(
            load("bad", r#","hints":{"osl":true}"#).is_err(),
            "hints without client_headers"
        );
        assert!(load("typo", r#","client_headers":true,"hints":{"os1":true}"#).is_err());
        // The compaction switch and its file go together.
        std::fs::write(
            dir.join("compactions.jsonl"),
            "{\"request_id\":\"t1:r0\"}\n",
        )
        .unwrap();
        let on = r#","client_headers":true,"hints":{"compaction":true},"compactions":"compactions.jsonl""#;
        let spec = load("cp", on).unwrap().client.unwrap();
        assert!(spec.hints.compaction && spec.compactions.unwrap().contains("t1:r0"));
        assert!(
            load(
                "cp-nofile",
                r#","client_headers":true,"hints":{"compaction":true}"#
            )
            .is_err()
        );
        assert!(
            load(
                "cp-noflag",
                r#","client_headers":true,"compactions":"compactions.jsonl""#
            )
            .is_err()
        );
    }

    #[test]
    fn a_failed_play_waits_the_loss_cooldown() {
        let mut d = driver(3600.0);
        let mut first = d.pop_ready(0.0, usize::MAX);
        first.sort_by_key(id);
        d.on_terminal(
            first[1].request_uuid,
            1000.0,
            crate::replay::ReplayTerminalStatus::Rejected,
        )
        .unwrap();
        assert_eq!(d.next_ready_time_ms(), Some(121_000.0));
    }
}
