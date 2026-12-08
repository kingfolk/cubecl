//! Host writes copied in place: the source is read in full before the write
//! returns, so it is neither staged nor held, and still lands in order with
//! the work around it.

use cubecl_common::bytes::Bytes;
use cubecl_core::server::Handle;
use cubecl_core::{self as cubecl, prelude::*};
use cubecl_server::runtime::Runtime;

type R = crate::MetalRuntime;

#[cube(launch_unchecked)]
fn add_kernel(input: &[u32], output: &mut [u32], #[comptime] by: u32) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + by;
    }
}

fn client() -> Client {
    let device = Default::default();
    R::client(&device)
}

fn add(client: &Client, input: &Handle, output: &Handle, n: usize, by: u32) {
    unsafe {
        add_kernel::launch_unchecked(
            client,
            CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(input.clone(), n),
            BufferArg::from_raw_parts(output.clone(), n),
            by,
        );
    }
}

fn data(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(seed))
        .collect()
}

/// Writes small and past the drop queue's flush size land intact, though
/// nothing holds their sources.
#[test]
fn host_writes_land_whatever_their_size() {
    let client = client();
    for (round, n) in [1usize, 255, 4096, 1 << 20, 3 << 20]
        .into_iter()
        .enumerate()
    {
        let values = data(n, round as u32);
        let target = client.empty(n * 4);
        client.write(
            &target,
            Bytes::from_bytes_vec(u32::as_bytes(&values).to_vec()),
        );
        assert_eq!(
            u32::from_bytes(&client.read_one_unchecked(target)),
            &values[..],
            "{n} words"
        );
    }
}

/// A write keeps its place among launches: one queued before it reads the old
/// bytes, one queued after it the new, and launches whose info differs each
/// get their own.
#[test]
fn host_writes_keep_their_order_with_launches() {
    let client = client();
    for round in 0..8u32 {
        let n = 1000 + round as usize * 37;
        let old = data(n, round);
        let new = data(n, round + 100);
        let input = client.create_from_slice(u32::as_bytes(&old));
        let before = client.empty(n * 4);
        let after = client.empty(n * 4);

        add(&client, &input, &before, n, 1);
        client.write(&input, Bytes::from_bytes_vec(u32::as_bytes(&new).to_vec()));
        add(&client, &input, &after, n, 2);

        let expect = |values: &[u32], by: u32| -> Vec<u32> {
            values.iter().map(|v| v.wrapping_add(by)).collect()
        };
        assert_eq!(
            u32::from_bytes(&client.read_one_unchecked(before)),
            expect(&old, 1).as_slice()
        );
        assert_eq!(
            u32::from_bytes(&client.read_one_unchecked(after)),
            expect(&new, 2).as_slice()
        );
    }
}
