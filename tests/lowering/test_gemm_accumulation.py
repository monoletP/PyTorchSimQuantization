"""Guard GEMM's physical bank bounds and the SRAM cost of FP32 accumulation."""
from types import SimpleNamespace

import tempfile
import unittest
from unittest.mock import patch

import torch  # Initialize the registered backend before importing frontend internals.


class GemmAccumulationTests(unittest.TestCase):
    def test_compute_only_accumulator_has_physical_sram_declaration(self):
        from mlir.ir import Context, Module
        from PyTorchSimFrontend.mlir.passes.build_skeleton import build_skeleton

        with Context() as context:
            context.allow_unregistered_dialects = True
            module = Module.parse('''module {
              memref.global @C_acc_spad : memref<128x128xf32, 1>
                {togsim.sram_bytes = 65536 : i64}
              func.func @kernel() {
                %c = memref.get_global @C_acc_spad : memref<128x128xf32, 1>
                %z = arith.constant dense<0.0> : vector<128xf32>
                affine.for %i = 0 to 1 {
                  affine.vector_store %z, %c[0, 0] : memref<128x128xf32, 1>, vector<128xf32>
                } {outer_loop=true}
                return
              }
            }''')
            build_skeleton(module)
            assert 'write_bytes = [65536]' in str(module)
            assert module.operation.verify()

    def test_weight_bank_tail_is_not_clipped_at_logical_n(self):
        from mlir.ir import Context, Module, Location, InsertionPoint, MemRefType
        from PyTorchSimFrontend.mlir.passes.lower_to_vcix import _bank_view

        with Context() as context, Location.unknown():
            context.allow_unregistered_dialects = True
            module = Module.parse('''module {
              func.func @weight_bank(%w: memref<64x56xf16, 1>) { return }
            }''')
            block = module.body.operations[0].regions[0].blocks[0]
            with InsertionPoint(list(block.operations)[-1]):
                bank = _bank_view(block.arguments[0], 128)
            assert list(MemRefType(bank.type).shape) == [64]
            # k=48..63 fits the physical bank, even though logical N is only 56.
            assert 48 + 16 <= MemRefType(bank.type).shape[0]
            assert module.operation.verify()


    def test_fp16_mapping_budgets_separate_fp32_accumulator(self):
        from PyTorchSimFrontend import extension_config
        from PyTorchSimFrontend.mlir.mlir_template import MLIRTemplateKernel

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory_patch = patch.object(extension_config, 'CONFIG_TORCHSIM_DIR', temporary.name)
        directory_patch.start()
        self.addCleanup(directory_patch.stop)
        kernel = SimpleNamespace(
            spad_info={'spad_size': 2048}, vector_lane=128, num_cores=1,
            get_spad_size_per_lane=lambda m, n: max(m * ((n + 127) // 128), 2))
        mapping = MLIRTemplateKernel.gemm_combination_mapping
        # Half the SRAM is reserved for the other resident tile. X/W/Y alone fit;
        # X/W/Y plus the separate f32 accumulator do not.
        assert mapping(kernel, 128, 128, 128, precision_bytes=2,
                       accumulator_precision_bytes=0)
        assert not mapping(kernel, 128, 128, 128, precision_bytes=2,
                           accumulator_precision_bytes=4)
        # 144KiB per slot still cannot fit the separate buffers (160KiB).
        kernel.spad_info['spad_size'] = 2304
        assert not mapping(kernel, 128, 128, 128, precision_bytes=2,
                           accumulator_precision_bytes=4)
        kernel.spad_info['spad_size'] = 4096
        assert mapping(kernel, 128, 128, 128, precision_bytes=2,
                       accumulator_precision_bytes=4)


if __name__ == "__main__":
    unittest.main()
