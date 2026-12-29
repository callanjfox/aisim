// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The requests that a users schedule sends, without running an engine.
//!
//! `cargo run -p aisim-core --example users_client_dump -- <schedule.json>` plays the schedule
//! against a zero-latency server and prints one canonical JSON line per request, sorted by
//! (`t_ms`, `request_id`). Another client that plays the same file can be compared with
//! it line by line.

use std::path::PathBuf;

use aisim_core::replay::loadgen::{AgenticUsers, client_dry_run_dump};

fn main() -> anyhow::Result<()> {
    let schedule: PathBuf = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("usage: users_client_dump <schedule.json>"))?;
    let users = AgenticUsers::load(&schedule)?;
    for line in client_dry_run_dump(users)? {
        println!("{line}");
    }
    Ok(())
}
