//! Track byte identities through reinterpret unrolling without executing a GPU kernel.
use cubecl_core::{
    ir::{
        AddressType, Scope, UIntKind,
        dialect::{
            general::{CopyOp, ReinterpretCastOp},
            memory::LoadOp,
            vector::{CompositeConstructOp, CompositeExtractOp},
        },
        interfaces::TypedExt,
        prelude::*,
        settings::{Dim3, ExecutionMode, KernelSettings},
        types::{VectorType, scalar::Float32Type},
    },
    post_processing::unroll::UnrollPass,
};
use pliron::{linked_list::ContainsLinkedList, operation::verify_operation};
use std::collections::HashMap;

fn byte_order(ctx: &Context, value: Value, memo: &mut HashMap<Value, Vec<usize>>) -> Vec<usize> {
    if let Some(bytes) = memo.get(&value) {
        return bytes.clone();
    }
    let op = value.defining_op().expect("an operation result");
    let bytes = if let Some(cast) = op.as_op::<ReinterpretCastOp>(ctx) {
        byte_order(ctx, cast.input(ctx), memo)
    } else if let Some(construct) = op.as_op::<CompositeConstructOp>(ctx) {
        construct
            .values(ctx)
            .into_iter()
            .flat_map(|value| byte_order(ctx, value, memo))
            .collect()
    } else if let Some(extract) = op.as_op::<CompositeExtractOp>(ctx) {
        let input = byte_order(ctx, extract.composite(ctx), memo);
        let size = value.scalar_ty(ctx).size(ctx);
        let start = extract.index(ctx).0 * size;
        input[start..start + size].to_vec()
    } else if let Some(copy) = op.as_op::<CopyOp>(ctx) {
        byte_order(ctx, copy.value(ctx), memo)
    } else {
        panic!("unexpected operation in reinterpret dataflow")
    };
    assert_eq!(
        bytes.len(),
        value.vector_size(ctx) * value.scalar_ty(ctx).size(ctx)
    );
    memo.insert(value, bytes.clone());
    bytes
}

fn run_reinterpret(in_bits: usize, in_lanes: usize, out_bits: usize, out_lanes: usize, max: usize) {
    let scope = Scope::root(KernelSettings::new(
        Dim3::new_single(),
        ExecutionMode::Checked,
        AddressType::U32,
    ));
    let ty = |bits, lanes, output| {
        let scalar = if output && bits == 32 {
            Float32Type::get(scope.ctx()).to_handle()
        } else {
            match bits {
                8 => UIntKind::U8,
                16 => UIntKind::U16,
                32 => UIntKind::U32,
                64 => UIntKind::U64,
                _ => panic!("unsupported test element width"),
            }
            .to_type(scope.ctx())
        };
        if lanes == 1 {
            scalar
        } else {
            VectorType::get(scope.ctx(), scalar, lanes).to_handle()
        }
    };
    let input_ty = ty(in_bits, in_lanes, false);
    let output_ty = ty(out_bits, out_lanes, true);
    let input_ptr = scope.create_local_mut(input_ty, None);
    let input = scope.register_with_result(&LoadOp::new(scope.ctx_mut(), input_ptr));
    let cast = ReinterpretCastOp::new(scope.ctx_mut(), output_ty, input);
    let result = scope.register_with_result(&cast);
    for index in 0..out_lanes {
        let lane = if result.is_vector(scope.ctx()) {
            scope.register_with_result(&CompositeExtractOp::new(scope.ctx_mut(), result, index))
        } else {
            result
        };
        scope.register(&CopyOp::new(scope.ctx_mut(), lane));
    }
    let func = scope.state().entry_func;
    let mut ctx = scope.into_context().unwrap();
    verify_operation(func.get_operation(), &ctx).expect("test input must be valid IR");
    UnrollPass::new(max)
        .run(
            func.get_operation(),
            &mut ctx,
            &mut AnalysisManager::default(),
        )
        .unwrap();
    verify_operation(func.get_operation(), &ctx).expect("unrolled IR must verify");

    let entry = func.get_entry_block(&ctx);
    let mut next_byte = 0;
    let mut memo = HashMap::new();
    let mut consumers = Vec::new();
    for op in entry.deref(&ctx).iter(&ctx) {
        for value in op.operands(&ctx).into_iter().chain(op.results(&ctx)) {
            assert!(
                value.vector_size(&ctx) <= max,
                "generated value exceeds the backend maximum"
            );
        }
        if let Some(load) = op.as_op::<LoadOp>(&ctx) {
            let value = load.get_result(&ctx);
            let size = value.vector_size(&ctx) * value.scalar_ty(&ctx).size(&ctx);
            memo.insert(value, (next_byte..next_byte + size).collect());
            next_byte += size;
        }
        if let Some(copy) = op.as_op::<CopyOp>(&ctx) {
            consumers.push(copy.value(&ctx));
        }
    }
    let expected_bytes = in_bits / 8 * in_lanes;
    assert_eq!(next_byte, expected_bytes);
    let actual = consumers
        .into_iter()
        .flat_map(|value| byte_order(&ctx, value, &mut memo))
        .collect::<Vec<_>>();
    assert_eq!(
        actual,
        (0..expected_bytes).collect::<Vec<_>>(),
        "{in_lanes}x{in_bits} -> {out_lanes}x{out_bits}, max={max}"
    );
}

#[test]
fn reinterpret_preserves_bytes_across_existing_unroll_paths() {
    for max in [4, 6, 8] {
        // Equal widths, both sides wide with compression, and either side fitting the limit.
        for (in_bits, in_lanes, out_bits, out_lanes) in [
            (32, 8, 32, 8),
            (8, 32, 32, 8),
            (32, 2, 8, 8),
            (8, 8, 32, 2),
            (32, 1, 8, 4),
        ] {
            run_reinterpret(in_bits, in_lanes, out_bits, out_lanes, max);
        }
    }
    for max in [2, 3] {
        for (in_bits, in_lanes, out_bits, out_lanes) in
            [(16, 16, 32, 8), (32, 2, 16, 4), (16, 4, 32, 2)]
        {
            run_reinterpret(in_bits, in_lanes, out_bits, out_lanes, max);
        }
    }
}

#[test]
#[should_panic(expected = "when both exceed 4 lanes and the lane counts differ")]
fn both_wide_reinterpret_expansion_remains_unsupported() {
    run_reinterpret(32, 8, 8, 32, 4);
}

#[test]
#[should_panic(expected = "side has no lane to give each")]
fn reinterpret_cannot_split_a_scalar_into_multiple_pieces() {
    run_reinterpret(64, 1, 8, 8, 4);
}
