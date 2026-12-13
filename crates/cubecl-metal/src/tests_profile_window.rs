//! Profile windows that do not wait: opening one commits the open batch and
//! closing one commits its last; the GPU timestamps are read when the
//! duration resolves.

use core::time::Duration;
use cubecl_common::profile::TimingMethod;
use cubecl_core::server::Handle;
use cubecl_core::{self as cubecl, prelude::*};
use cubecl_server::runtime::Runtime;
use std::time::Instant;

type R = crate::MetalRuntime;

#[cube(launch_unchecked)]
fn add_one_kernel(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1;
    }
}

fn client() -> Client {
    R::client(&Default::default())
}

/// `launches` dependent passes over `n` words, each reading what the one
/// before it wrote.
fn chain(client: &Client, n: usize, launches: usize) -> Handle {
    let mut current = client.empty(n * core::mem::size_of::<u32>());
    for _ in 0..launches {
        let next = client.empty(n * core::mem::size_of::<u32>());
        unsafe {
            add_one_kernel::launch_unchecked(
                client,
                CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(current.clone(), n),
                BufferArg::from_raw_parts(next.clone(), n),
            );
        }
        current = next;
    }
    current
}

fn resolve(profile: cubecl_common::profile::ProfileDuration) -> Duration {
    assert_eq!(profile.timing_method(), TimingMethod::Device);
    cubecl_environment::future::block_on(profile.resolve())
        .expect("the window dispatched work, so it must be measured")
        .duration()
}

const N: usize = 1 << 24;

/// Closing a window returns before its work has run: the host is not held
/// for the device, and the duration still measures all of it once resolved.
#[test]
fn closing_a_window_does_not_wait_for_its_work() {
    let client = client();
    let _ = client.read_one_unchecked(chain(&client, 1024, 1));

    let window = client.profile_start().unwrap();
    let output = chain(&client, N, 48);
    let closing = Instant::now();
    let profile = client.profile_end(window).unwrap();
    let host = closing.elapsed();
    let device = resolve(profile);

    assert!(
        host * 2 < device,
        "closing took {host:?}, as long as the {device:?} of work it closed: it waited"
    );
    drop(client.read_one_unchecked(output));
}

/// A window opened behind work still running neither waits for that work nor
/// measures it: the window measures only its own.
#[test]
fn a_window_opened_behind_running_work_measures_only_its_own() {
    let client = client();
    let _ = client.read_one_unchecked(chain(&client, 1024, 1));

    let before = client.profile_start().unwrap();
    let earlier = chain(&client, N, 48);
    let earlier_time = client.profile_end(before).unwrap();

    let opening = Instant::now();
    let window = client.profile_start().unwrap();
    let host = opening.elapsed();
    let own = chain(&client, 1024, 1);
    let own_time = resolve(client.profile_end(window).unwrap());
    let earlier_time = resolve(earlier_time);

    assert!(
        host * 2 < earlier_time,
        "opening took {host:?}, as long as the {earlier_time:?} of work before it: it waited"
    );
    assert!(
        own_time * 4 < earlier_time,
        "one small launch measured {own_time:?} behind {earlier_time:?} of earlier work"
    );
    drop(client.read_one_unchecked(earlier));
    drop(client.read_one_unchecked(own));
}
