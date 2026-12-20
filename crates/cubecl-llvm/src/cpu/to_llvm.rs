//! CPU operation lowering.

use crate::{cpu::synchronization::CubeBarrierOp, prelude::*};

#[op_interface_impl]
impl ToLLVMDialect for CubeBarrierOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let barrier = self.barrier(ctx);
        let units = self.units(ctx);
        let ptr_ty = LlvmPointerType::get(ctx, 0).into();
        let i32_ty = IntegerType::get(ctx, I32_WIDTH, Signedness::Signless).into();
        let void_ty = VoidType::get(ctx).into();

        // `CubeBarrier` starts with its function.
        let arrive = llvm::LoadOp::new(ctx, barrier, ptr_ty);
        rewriter.insert_op(ctx, &arrive);
        let arrive_ty = FuncType::get(ctx, void_ty, vec![ptr_ty, i32_ty], false);
        let arrive = CallOpCallable::Indirect(arrive.get_result(ctx));
        let call = llvm::CallOp::new(ctx, arrive, arrive_ty, vec![barrier, units]);
        rewriter.insert_op(ctx, &call);
        rewriter.erase_operation(ctx, self.get_operation());
        Ok(())
    }
}
