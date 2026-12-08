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
