//! Work issued without blocking: a non-blocking commit of the stream's queued
//! work, and the order the device keeps for what is issued after it.

use cubecl_core::server::Handle;
use cubecl_core::{self as cubecl, prelude::*};
use cubecl_server::runtime::Runtime;

type R = crate::MetalRuntime;

#[cube(launch_unchecked)]
fn add_one_kernel(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1;
    }
}

fn client() -> Client {
    let device = Default::default();
    R::client(&device)
}

fn add_one(client: &Client, input: &Handle, output: &Handle, n: usize) {
    unsafe {
        add_one_kernel::launch_unchecked(
            client,
            CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
            CubeDim::new_1d(64),
            BufferArg::from_raw_parts(input.clone(), n),
            BufferArg::from_raw_parts(output.clone(), n),
        );
    }
}

/// A commit with nothing queued does nothing, and one between launches keeps
/// their order: each launch reads what the one before it wrote.
#[test]
fn commit_keeps_the_order_of_dependent_launches() {
    let client = client();
    client.commit();

    let n = 1000usize;
    let data: Vec<u32> = (0..n as u32).collect();
    let mut current = client.create_from_slice(u32::as_bytes(&data));
    for _ in 0..8 {
        let next = client.empty(n * core::mem::size_of::<u32>());
        add_one(&client, &current, &next, n);
        client.commit();
        client.flush_queue();
        current = next;
    }

    let bytes = client.read_one_unchecked(current);
    let expected: Vec<u32> = data.iter().map(|v| v + 8).collect();
    assert_eq!(u32::from_bytes(&bytes), expected.as_slice());
}

#[cube(launch_unchecked)]
fn copy_kernel(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

fn copy(client: &Client, input: &Handle, output: &Handle, n: usize) {
    unsafe {
        copy_kernel::launch_unchecked(
            client,
            CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(input.clone(), n),
            BufferArg::from_raw_parts(output.clone(), n),
        );
    }
}

fn data(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| i.wrapping_mul(7).wrapping_add(seed))
        .collect()
}

fn bytes(values: &[u32]) -> cubecl_common::bytes::Bytes {
    cubecl_common::bytes::Bytes::from_bytes_vec(u32::as_bytes(values).to_vec())
}

/// A host write runs without draining the stream when no pending work binds its
/// destination, and still waits when pending work reads it (write after read),
/// writes it (write after write), or read the bytes a released buffer leaves the
/// pool to reuse. The data assertions fail if a hazardous write skips its wait;
/// the counters are process-wide and other tests run alongside, so they are only
/// checked to have grown.
#[test]
fn host_write_waits_only_for_pending_work_on_its_destination() {
    use crate::compute::stream::tests::{WRITES_DRAINED, WRITES_SKIPPED};
    use core::sync::atomic::Ordering::Relaxed;

    let client = client();
    let n = 1 << 20;
    for round in 0..20u32 {
        let old = data(n, round);
        let new = data(n, round + 1000);
        let input = client.create_from_slice(u32::as_bytes(&old));
        let output = client.empty(n * 4);
        let _ = client.read_one_unchecked(output.clone());

        // Pending work elsewhere does not hold a write to an idle buffer.
        let busy_in = client.create_from_slice(u32::as_bytes(&old));
        let busy_out = client.empty(n * 4);
        copy(&client, &busy_in, &busy_out, n);
        let skipped = WRITES_SKIPPED.load(Relaxed);
        client.write(&input, bytes(&old));
        client.flush().unwrap();
        assert!(WRITES_SKIPPED.load(Relaxed) > skipped);

        // Write after read: the queued copy reads `input`, so the overwrite
        // waits for it and the copy sees the old bytes.
        copy(&client, &input, &output, n);
        let drained = WRITES_DRAINED.load(Relaxed);
        client.write(&input, bytes(&new));
        client.flush().unwrap();
        assert!(WRITES_DRAINED.load(Relaxed) > drained);
        assert_eq!(
            u32::from_bytes(&client.read_one_unchecked(output.clone())),
            &old[..]
        );
        assert_eq!(
            u32::from_bytes(&client.read_one_unchecked(input.clone())),
            &new[..]
        );

        // Write after write: the queued copy writes `output`, and the host's
        // overwrite lands after it.
        let other = client.create_from_slice(u32::as_bytes(&old));
        copy(&client, &other, &output, n);
        client.write(&output, bytes(&new));
        assert_eq!(
            u32::from_bytes(&client.read_one_unchecked(output.clone())),
            &new[..]
        );

        // Reuse: release a buffer a queued copy still reads, then upload data
        // of the same size, which the pool may place in the same bytes.
        let source = client.create_from_slice(u32::as_bytes(&old));
        let target = client.empty(n * 4);
        copy(&client, &source, &target, n);
        drop(source);
        let reused: Vec<_> = (0..4)
            .map(|k| client.create_from_slice(u32::as_bytes(&data(n, round + 2000 + k))))
            .collect();
        assert_eq!(
            u32::from_bytes(&client.read_one_unchecked(target.clone())),
            &old[..]
        );
        for (k, handle) in reused.into_iter().enumerate() {
            assert_eq!(
                u32::from_bytes(&client.read_one_unchecked(handle)),
                &data(n, round + 2000 + k as u32)[..]
            );
        }
        drop(busy_out);
    }
}
