// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
// Tests of a modified Rust simulation of vLLM v0.34.0
// (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) long_prefill_token_threshold
// scheduling; source and license: THIRD_PARTY_NOTICES.md.

//! `long_prefill_token_threshold` against hand-worked pass schedules.
//!
//! vLLM 0.34 `Scheduler.schedule` (vllm/v1/core/sched/scheduler.py at
//! v0.34.0, 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca): running requests
//! first, then waiting, each in queue order; a request's new tokens are
//! `min(remaining, threshold if remaining > threshold, budget left)`; the cap
//! is off while only one request is running or waiting; with the adaptive
//! flag the cap is floored at `max_num_batched_tokens // (running + waiting)`.
//! Every schedule below is worked by hand from those rules, not read back
//! from the simulator.

use uuid::Uuid;

use crate::engine::common::protocols::{DirectRequest, MockEngineArgs};
use crate::engine::scheduler::{SchedulerCommand, SchedulerCommandResult};

use super::core::VllmCore;

const BUDGET: usize = 16;

fn core(threshold: usize, adaptive: bool, max_concurrent_batches: usize) -> VllmCore {
    VllmCore::new(
        MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(512)
            .max_num_batched_tokens(Some(BUDGET))
            .max_num_seqs(Some(8))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .max_concurrent_batches(max_concurrent_batches)
            .long_prefill_token_threshold(threshold)
            .long_prefill_token_threshold_adaptive(adaptive)
            .build()
            .unwrap(),
    )
}

/// Submit `prompt` tokens with a long output (requests stay running), at a
/// pass boundary or while a pass is in flight.
fn arrive(core: &mut VllmCore, id: u128, prompt: usize, pass_in_flight: bool) -> Uuid {
    let request = DirectRequest {
        tokens: vec![id as u32; prompt],
        max_output_tokens: 100,
        uuid: Some(Uuid::from_u128(id)),
        ..Default::default()
    };
    match core
        .apply_command_effects(SchedulerCommand::Submit(request), !pass_in_flight)
        .unwrap()
        .result
    {
        SchedulerCommandResult::Submitted(uuid) => uuid,
        other => panic!("unexpected submit result {other:?}"),
    }
}

fn pass(core: &mut VllmCore) {
    let mut collector = crate::engine::trace::TraceCollector::default();
    core.execute_pass(&mut collector, 0.0);
}

/// Prompt tokens computed so far (decode tokens past the prompt excluded).
fn prompt_done(core: &VllmCore, uuid: Uuid) -> usize {
    let request = &core.state.requests[&uuid];
    request
        .num_computed_tokens
        .min(request.sequence.num_input_tokens())
}

fn progress(core: &VllmCore, uuids: &[Uuid]) -> Vec<usize> {
    uuids.iter().map(|uuid| prompt_done(core, *uuid)).collect()
}

/// A 40-token prompt alone, then two 6-token prompts arrive behind it.
fn long_then_two_short(threshold: usize, adaptive: bool) -> Vec<Vec<usize>> {
    let mut core = core(threshold, adaptive, 1);
    let long = arrive(&mut core, 1, 40, false);
    pass(&mut core);
    let mut seen = vec![vec![prompt_done(&core, long)]];
    let s1 = arrive(&mut core, 2, 6, false);
    let s2 = arrive(&mut core, 3, 6, false);
    for _ in 0..3 {
        pass(&mut core);
        seen.push(progress(&core, &[long, s1, s2]));
    }
    seen
}

#[test]
fn off_long_prefill_takes_the_whole_budget_until_it_ends() {
    // Today's behaviour (threshold 0, vLLM's default): the running long
    // prefill is scheduled first and takes all 16 tokens; the short prompts
    // get only what is left once it ends.
    // pass 1: L 16.  pass 2: L 16 (32), budget 0.
    // pass 3: L 8 (40), S1 6, S2 min(6, 2) = 2.
    // pass 4: L decode 1, S1 decode 1, S2 4 (6).
    assert_eq!(
        long_then_two_short(0, false),
        vec![vec![16], vec![32, 0, 0], vec![40, 6, 2], vec![40, 6, 6]]
    );
}

#[test]
fn threshold_caps_the_long_prefill_and_gives_the_rest_to_short_ones() {
    // Threshold 8, budget 16.
    // pass 1: L alone, so the cap is off: L 16.
    // pass 2: 3 requests: L min(24, 8) = 8 (24), budget 8; S1 6 <= 8: 6,
    //         budget 2; S2 min(6, 2) = 2.
    // pass 3: L 8 (32), budget 8; S1 decode 1, budget 7; S2 4 (6), budget 3.
    // pass 4: L 8 (40).
    assert_eq!(
        long_then_two_short(8, false),
        vec![vec![16], vec![24, 6, 2], vec![32, 6, 6], vec![40, 6, 6]]
    );
}

#[test]
fn threshold_caps_short_prompts_above_it_too() {
    // Threshold 4: the 6-token prompts are long too.
    // pass 2: L 4 (20), S1 4, S2 4; 4 of 16 tokens unused.
    // pass 3: L 4 (24), S1 2 (6), S2 2 (6).
    // pass 4: L 4 (28), S1 decode, S2 decode.
    assert_eq!(
        long_then_two_short(4, false),
        vec![vec![16], vec![20, 4, 4], vec![24, 6, 6], vec![28, 6, 6]]
    );
}

#[test]
fn adaptive_floors_the_cap_at_a_fair_share_of_the_budget() {
    // Threshold 2, adaptive: 3 requests, floor 16 / 3 = 5, cap 5.
    // pass 2: L 5 (21), budget 11; S1 5, budget 6; S2 5, budget 1.
    // pass 3: L 5 (26), budget 11; S1 1 (6), budget 10; S2 1 (6), budget 9.
    // pass 4: L 5 (31) (S1, S2 decode).
    assert_eq!(
        long_then_two_short(2, true),
        vec![vec![16], vec![21, 5, 5], vec![26, 6, 6], vec![31, 6, 6]]
    );
}

#[test]
fn two_long_prefills_leave_the_rest_of_the_budget_unused() {
    // Threshold 4. vLLM does not hand a capped request's unused budget back:
    // two long prompts take 4 + 4 of 16 tokens per pass.
    let mut core = core(4, false, 1);
    let a = arrive(&mut core, 1, 40, false);
    let b = arrive(&mut core, 2, 40, false);
    let mut seen = Vec::new();
    for _ in 0..3 {
        pass(&mut core);
        seen.push(progress(&core, &[a, b]));
    }
    assert_eq!(seen, vec![vec![4, 4], vec![8, 8], vec![12, 12]]);
}

#[test]
fn a_lone_request_is_never_capped() {
    // Threshold 4, one 40-token prompt: 16 per pass, as with the cap off.
    let mut core = core(4, false, 1);
    let a = arrive(&mut core, 1, 40, false);
    let mut seen = Vec::new();
    for _ in 0..3 {
        pass(&mut core);
        seen.push(prompt_done(&core, a));
    }
    assert_eq!(seen, vec![16, 32, 40]);
}

#[test]
fn an_arrival_after_vllm_formed_the_pass_does_not_cap_it() {
    // Async scheduling (two batches): a prompt that arrives while a pass is
    // in flight misses the pass vLLM already formed, so vLLM's waiting queue
    // holds only the long prompt and the cap is off for that pass.
    let mut core = core(8, false, 2);
    let long = arrive(&mut core, 1, 40, false);
    pass(&mut core);
    assert_eq!(prompt_done(&core, long), 16);
    let short = arrive(&mut core, 2, 6, true);
    pass(&mut core);
    assert_eq!(progress(&core, &[long, short]), vec![32, 0]);
}
