//! CPU cube synchronization.

use crate::{cpu::entrypoint::runtime_arg, prelude::*, shared::builtin_values::constant};
use cubecl_core::{
    ir::{
        HasSideEffects,
        dialect::synchronization::{SyncOp, SyncScope},
        interfaces::side_effects::{MemoryEffect, MemoryEffectsOp, MemoryScope},
    },
    prelude::*,
};
use pliron::dict_key;

dict_key!(
    /// Kernel argument for the cube barrier.
    ATTR_SYNC_CUBE_STATE,
    "sync_cube_state"
);

/// Calls the cube barrier of the launch, a [`CubeBarrier`](super::jit::cube_barrier::CubeBarrier).
/// Returns once every unit of the cube has called it.
#[cube_op(name = "cpu.cube_barrier")]
#[result_ty(none)]
#[op_traits(HasSideEffects)]
pub struct CubeBarrierOp {
    pub barrier: Value,
    pub units: Value,
}

#[op_interface_impl]
impl MemoryEffectsOp for CubeBarrierOp {
    fn memory_effects(&self, _ctx: &Context) -> Vec<MemoryEffect> {
        let scope = MemoryScope::Global | MemoryScope::Shared;
        vec![
            MemoryEffect::MakeAvailable(scope.into()),
            MemoryEffect::MakeVisible(scope.into()),
        ]
    }
}

pub fn lower_sync_cube(scope: &Scope, op: Ptr<Operation>) {
    let ctx = scope.ctx();
    let func = enclosing_func(ctx, op);
    let units = func
        .get_entrypoint_abi(ctx)
        .expect("sync_cube must be lowered inside an entry point")
        .cube_dim
        .num_elems();

    if units > 1 {
        let barrier = runtime_arg(ctx, func, &ATTR_SYNC_CUBE_STATE);
        let units = constant::expand(scope, units).value(scope);
        let op = CubeBarrierOp::new(scope.ctx_mut(), barrier, units);
        scope.register(&op);
    }
}

pub fn uses_cube_barrier(ctx: &Context, op: Ptr<Operation>) -> bool {
    let mut found = false;
    visit_all_ops_of_type::<SyncOp, _>(ctx, &mut found, op, |ctx, found, sync| {
        *found |= sync.scope(ctx).0 >= SyncScope::Cube;
    });
    found
}

fn enclosing_func(ctx: &Context, op: Ptr<Operation>) -> FuncOp {
    let mut current = op;
    loop {
        current = current
            .deref(ctx)
            .get_parent_op(ctx)
            .expect("op must be nested in a function");
        if let Some(func) = current.as_op::<FuncOp>(ctx) {
            return func;
        }
    }
}
