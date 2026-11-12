import json
import copy
from pathlib import Path
from torch import empty_strided, float8_e4m3fn
from torch._inductor.virtualized import V
from typing import List, Optional
import sympy

from PyTorchSimFrontend.mlir.mlir_template import MLIRTemplate
from PyTorchSimFrontend.mlir.mlir_template import MLIRTemplateKernel
from torch._inductor.ir import IRNode
from PyTorchSimFrontend import extension_config
from PyTorchSimFrontend.mlir import mlir_common

GEMM_TEMPLATE = r"""
// GEMM {% if prologue_nodes -%}prologue fused{%- endif %} {% if epilogue_nodes -%}eilogue fused{%- endif %} kernel
// M = {{ M }}
// N = {{ N }}
// K = {{ K }}
// TILE_M = {{ TILE_M }}
// TILE_N = {{ TILE_N }}
// TILE_K = {{ TILE_K }}
// SUB_TILE_M = {{ SUB_TILE_M }}
// SUB_TILE_N = {{ SUB_TILE_N }}
{{kernel.def_global_vars()}}

func.func @{{ KERNEL_NAME }}{{kernel.def_kernel(inputs=[X, WEIGHT_INPUT, Bias], outputs=[Y], names_str="X, W, Bias, Y", input_reorder=input_reorder)}} {
  {{ kernel.def_sram_buffer("X", X_tile_desc, indent_size=2) }}
  {{ kernel.def_sram_buffer("W", W_tile_desc, indent_size=2) }}
  {% if WIDEN_ACC %}{{ kernel.def_sram_buffer("C_acc", C_acc_desc, indent_size=2) }}{% endif %}
  {{ kernel.def_sram_buffer("Y", Y_tile_desc, indent_size=2) }}
  {% if not Bias %}
  %v0 = arith.constant dense<0.0> : vector<{{ kernel.get_spad_size_per_lane(TILE_M, TILE_N) }}x{{ACC_STYPE}}>{% endif %}
  {{ kernel.def_local_vars(indent_size=2) }}
  affine.for %index0 = 0 to {{ M }} step {{ TILE_M }} {
    affine.for %index1 = 0 to {{ N }} step {{ TILE_N }} {
      {%- if Bias %}
      {{ kernel.def_dma_op("MVIN", "Bias", Bias_idx, Bias_tile_desc, subtile_size=[SUB_TILE_M, SUB_TILE_N], async_type=False if WIDEN_ACC else None, indent_size=6) }}
      {{ ACC_INIT }}
      {%- else %}
      affine.vector_store %v0, %{{C_acc_desc.name}}[0, 0] : {{ C_acc_desc.get_mlir_shape(ACC_STYPE) }}, vector<{{ kernel.get_spad_size_per_lane(TILE_M, TILE_N) }}x{{ACC_STYPE}}>
      {%- endif %}
      affine.for %index2 = 0 to {{ K }} step {{ TILE_K }} {
        {% if prologue_nodes -%}
        // prologue nodes
        {{kernel.load_input(indent_size=8)}}
        {%- else -%}
        {{ kernel.def_dma_op("MVIN", "X", X_idx, X_tile_desc, subtile_size=[SUB_TILE_M, SUB_TILE_K], indent_size=8) }}
        {{ kernel.def_dma_op("MVIN", "W", W_idx, W_tile_desc, subtile_size=[SUB_TILE_K, SUB_TILE_N], indent_size=8) }}
        {%- endif %}
        {% if kernel.weight_prologue_node is not none %}
        "torchsim.matmul"(%X_buffer, %W_buffer, %{{C_acc_desc.name}}) ({
          {{ kernel.codegen_weight_prologue(
              kernel.weight_prologue_node, WEIGHT_INPUT, WEIGHT_VEC_SIZE
          ) }}
        }) : (
          {{ X_tile_desc.get_mlir_shape(DATA_STYPE) }},
          {{ W_tile_desc.get_mlir_shape(WEIGHT_STYPE) }},
          {{ C_acc_desc.get_mlir_shape(ACC_STYPE) }}
        ) -> ()
        {% else %}
        linalg.matmul ins(%X_buffer, %W_buffer :
            {{ X_tile_desc.get_mlir_shape(DATA_STYPE) }},
            {{ W_tile_desc.get_mlir_shape(DATA_STYPE) }})
          outs(%{{C_acc_desc.name}} : {{ C_acc_desc.get_mlir_shape(ACC_STYPE) }})
        {% endif %}
      } { accumulation_loop=true, subtile_loop="k" }
      {{ ACC_STORE }}
      {{kernel.store_output(indent_size=6)}}
    } { outer_loop=true, subtile_loop="n"  }
  } { outer_loop=true, subtile_loop="m" }
  return
}
"""

EMPTY_TEMPLATE = r"""
func.func @{{ KERNEL_NAME }}{{kernel.def_kernel(inputs=[X, W, Bias], outputs=[Y], names_str="X, W, Bias, Y", input_reorder=input_reorder)}} {
    return
}
"""

GEMM_REDUCTION_TEMPLATE = r"""
// GEMM reduction kernel
// M = {{ M }}
// N = {{ N }}
// K = {{ K }}
// TILE_M = {{ TILE_M }}
// TILE_N = {{ TILE_N }}
// TILE_K = {{ TILE_K }}
// SUB_TILE_M = {{ SUB_TILE_M }}
// SUB_TILE_N = {{ SUB_TILE_N }}
{{kernel.def_global_vars()}}

func.func @{{ KERNEL_NAME }}{{kernel.def_kernel(inputs=[X, W, Bias], outputs=[Y], names_str="X, W, Bias, Y", input_reorder=input_reorder)}} {
  {{ kernel.def_sram_buffer("X", X_tile_desc, indent_size=2) }}
  {{ kernel.def_sram_buffer("W", W_tile_desc, indent_size=2) }}
  {% if WIDEN_ACC %}{{ kernel.def_sram_buffer("C_acc", C_acc_desc, indent_size=2) }}{% endif %}
  {{ kernel.def_sram_buffer("Y", Y_tile_desc, indent_size=2) }}
  {% if not Bias %}
  %v0 = arith.constant dense<0.0> : vector<{{ kernel.get_spad_size_per_lane(TILE_M, TILE_N) }}x{{ACC_STYPE}}>
  {% endif %}
  {{ kernel.def_local_vars(indent_size=2) }}
  affine.for %index1 = 0 to {{ N }} step {{ TILE_N }} {
    affine.for %index0 = 0 to {{ M }} step {{ TILE_M }} {
      %{{C_acc_desc.name}}T = memref.reinterpret_cast %{{C_acc_desc.name}} to offset: [0], sizes: [{{ TILE_M }}, {{ TILE_N }}], strides: [{{ TILE_N }}, 1] : {{ C_acc_desc.get_mlir_shape(ACC_STYPE) }} to memref<{{ TILE_M }}x{{ TILE_N }}x{{ACC_STYPE}}, 1>
      {%- if Bias %}
      {{ kernel.def_dma_op("MVIN", "Bias", Bias_idx, Bias_tile_desc, subtile_size=[SUB_TILE_M, SUB_TILE_N], async_type=False if WIDEN_ACC else None, indent_size=6) }}
      {{ ACC_INIT }}
      {%- else %}
      affine.vector_store %v0, %{{C_acc_desc.name}}[0, 0] : {{ C_acc_desc.get_mlir_shape(ACC_STYPE) }}, vector<{{ kernel.get_spad_size_per_lane(TILE_M, TILE_N) }}x{{ACC_STYPE}}>
      {%- endif %}
      affine.for %index2 = 0 to {{ K }} step {{ TILE_K }} {
        {{ kernel.def_dma_op("MVIN", "X", X_idx, X_tile_desc, subtile_size=[SUB_TILE_M, SUB_TILE_K], indent_size=8) }}
        {{ kernel.def_dma_op("MVIN", "W", W_idx, W_tile_desc, subtile_size=[SUB_TILE_K, SUB_TILE_N], indent_size=8) }}
        linalg.matmul ins(%X_buffer, %W_buffer : {{ X_tile_desc.get_mlir_shape(DATA_STYPE) }}, {{ W_tile_desc.get_mlir_shape(WEIGHT_STYPE) }})
                outs(%{{C_acc_desc.name}}T : memref<{{TILE_M}}x{{TILE_N}}x{{ACC_STYPE}}, 1>)
      } { accumulation_loop=true, subtile_loop="k" }
      {{ ACC_STORE }}
      {{kernel.store_output(indent_size=6)}}
    } { outer_loop=true, subtile_loop="m" }
    {{kernel.reduction_output(indent_size=4)}}
  } { outer_loop=true, subtile_loop="n" }
  return
}
"""

class MLIRGemmTemplate(MLIRTemplate):
    # 2-D frame (M rows x N cols): one row index + the reduced N index.
    REDUCTION_EPILOGUE_ALIASING = {"index0": "index1", "index1": "index0"}

    def __init__(self, input_nodes, layout, input_reorder=None):
        super().__init__("kernel", input_nodes, layout, input_reorder)
        self.support_epilogue_fusion = True
        self.support_prologue_fusion = True

    def render(self,
               kernel: MLIRTemplateKernel,
               template_buffer_node = None,
               epilogue_nodes: Optional[List[IRNode]] = None,
               prologue_nodes: Optional[List[IRNode]] = None,
               tile_info = None,
               **kwargs):

        X, W, Y, M, N, K, n_epilogue_node, n_prologue_node, n_extra_read, weight_input, weight_node = self.extract_info(template_buffer_node, epilogue_nodes, prologue_nodes)
        precision_bytes = mlir_common.get_dtype_nbytes(X.get_dtype())
        if tile_info is None:
            TILE_M, TILE_N, TILE_K, SUB_TILE_M, SUB_TILE_N, SUB_TILE_K = self.select_tile(kernel, M, N, K, n_epilogue_node, n_extra_read, n_prologue_node, precision_bytes,
                                                                                          weight_precision_bytes=mlir_common.get_dtype_nbytes(weight_input.get_dtype()),
                                                                                          inline_weight_prologue=weight_node is not None,)[0]
        else:
            TILE_M, TILE_N, TILE_K, SUB_TILE_M, SUB_TILE_N, SUB_TILE_K = tile_info

        # Select template code
        if (M == 0) or (N == 0) or (K == 0): # exception for MoE
            template = EMPTY_TEMPLATE
            nr_rdim = 0
            epilogue_dim_aliasing = {}
        elif n_epilogue_node>=1 and epilogue_nodes[0].is_reduction():
            template = GEMM_REDUCTION_TEMPLATE
            epilogue_dim_aliasing = self.REDUCTION_EPILOGUE_ALIASING
            nr_rdim = 1
        else:
            template = GEMM_TEMPLATE
            epilogue_dim_aliasing = {"index0":"index0", "index1":"index1"}
            nr_rdim = 0

        TOG_latency = M if SUB_TILE_M > M else SUB_TILE_M
        kernel.loop_size =[TOG_latency, SUB_TILE_N, SUB_TILE_K]

        kernel.weight_prologue_node = weight_node
        storage_dtype = weight_input.get_dtype()

        if kernel.weight_prologue_node is not None:
            if len(prologue_nodes) != 1:
                raise NotImplementedError("Expected one weight prologue")
            if nr_rdim != 0:
                raise NotImplementedError(
                    "FP8 weight prologue with reduction epilogue is unsupported"
                )

        # Prepare tile descriptors
        vlane_stride = 1
        vlane_split_axis = 1
        X_tile_size = [TILE_M, TILE_K]
        X_tile_stride = [1, TILE_M]
        X_tile_desc = mlir_common.MLIRMultiDimTile(X_tile_size, kernel.vector_lane, vlane_split_axis, vlane_stride)
        X_tile_desc.set_tile_size_stride(X_tile_size, X_tile_stride)
        X_tile_desc.set_name("X_buffer")
        X_tile_desc.offset = X.get_layout().offset
        X_stride = X.get_layout().stride
        X_idx = [sympy.Symbol("index0") * X_stride[0], sympy.Symbol("index2") * X_stride[1]] # To keep index arguemnt order, we used index_list

        W_tile_size = [TILE_K, TILE_N]
        W_tile_stride = [1, TILE_K]
        W_tile_desc = mlir_common.MLIRMultiDimTile(W_tile_size, kernel.vector_lane, vlane_split_axis, vlane_stride)
        W_tile_desc.set_tile_size_stride(W_tile_size, W_tile_stride)
        W_tile_desc.set_name("W_buffer")
        
        W_tile_desc.offset = weight_input.get_layout().offset
        W_stride = weight_input.get_layout().stride if N>1 else [Y.get_layout().stride[0], 0]
        W_idx = [sympy.Symbol("index2") * W_stride[0], sympy.Symbol("index1") * W_stride[1]]

        vlane_split_axis = vlane_split_axis if nr_rdim==0 else 0
        Y_tile_size = [TILE_M, TILE_N] if nr_rdim == 0 else [TILE_N, TILE_M]
        Y_tile_stride=[1, TILE_M] if nr_rdim == 0 else [TILE_M, 1]
        Y_tile_desc = mlir_common.MLIRMultiDimTile(Y_tile_size, kernel.vector_lane, vlane_split_axis, vlane_stride)
        Y_tile_desc.set_tile_size_stride(Y_tile_size, Y_tile_stride)
        Y_tile_desc.set_name("Y_buffer")
        Y_stride = Y.get_layout().stride if N>1 else [Y.get_layout().stride[0], 0]
        if nr_rdim == 0:
            Y_idx = [sympy.Symbol("index0") * Y_stride[0], sympy.Symbol("index1") * Y_stride[1]]
        else:
            Y_idx = [sympy.Symbol("index1") * Y_stride[1], sympy.Symbol("index0") * Y_stride[0]]

        # Extract Bias info
        Bias = None if len(self.input_nodes) == 2 else self.input_nodes[2]
        Bias_tile_desc = copy.deepcopy(Y_tile_desc)
        if Bias is not None:
          Bias_stride = Bias.get_layout().stride
          Bias_tile_desc.offset = Bias.get_layout().offset
          if nr_rdim == 0:
            Bias_idx = [sympy.Symbol("index0") * Bias_stride[0], sympy.Symbol("index1") * Bias_stride[1]]
          else:
            Bias_idx = [sympy.Symbol("index1") * Bias_stride[1], sympy.Symbol("index0") * Bias_stride[0]]
        else:
          Bias_idx = None

        data_stype = mlir_common.DTYPE_TO_MLIR[X.get_dtype()]
        widen_acc = data_stype == "f16"
        acc_stype = "f32" if widen_acc else data_stype
        acc_desc = copy.deepcopy(Y_tile_desc)
        acc_desc.set_name("C_acc_buffer" if widen_acc else "Y_buffer")

        if prologue_nodes:
            prologue_output_name = list(prologue_nodes[0].read_writes.writes)[0].name
            if prologue_output_name == X.get_name():
                # Input fusion case
                prologue_var = "X"
                prologue_sram_var = "X_buffer"
                prologue_tile_desc = X_tile_desc
                prologue_dim_aliasing = {"index0":"index0", "index1":"index2"}
                is_input_fused = True
            else:
                # Weight fusion case
                prologue_var = "W"
                prologue_sram_var = "W_buffer"
                prologue_tile_desc = W_tile_desc
                prologue_dim_aliasing = {"index0":"index2", "index1":"index1"}
                is_input_fused = False

            kernel.prologue_info = dict (
                input_dram_var = "X",
                input_sram_var = "X_buffer",
                input_tile_desc = X_tile_desc,
                input_idx = X_idx,
                input_subtile_size = [TILE_M, TILE_K],
                input_dim_aliasing = {"index0":"index0", "index1":"index2"},

                weight_dram_var = "W",
                weight_sram_var = "W_buffer",
                weight_tile_desc = W_tile_desc,
                weight_idx = W_idx,
                weight_subtile_size = [TILE_K, TILE_N],
                weight_dim_aliasing = {"index0": "index2", "index1": "index1"},

                # Descriptor for fusion
                dram_var = prologue_var,
                sram_var = prologue_sram_var,
                dram_tile_desc = prologue_tile_desc,
                dim_aliasing = prologue_dim_aliasing,
                is_bmm = False,
                is_input_fused = is_input_fused
            )
        kernel.epilogue_info = dict(
            output_node = self.output_node.name,
            dram_var = "Y",
            sram_var = "Y_buffer",
            dram_idx = Y_idx,
            dram_tile_desc = Y_tile_desc,
            nr_rdim = nr_rdim,
            r_dim_size = M,
            dim_aliasing = epilogue_dim_aliasing
        )
        
        kernel.render_options = dict(
            KERNEL_NAME=self.name,
            kernel=kernel,
            M=M, N=N, K=K,
            TILE_M=TILE_M,
            TILE_N=TILE_N,
            TILE_K=TILE_K,
            SUB_TILE_M=SUB_TILE_M,
            SUB_TILE_N=SUB_TILE_N,
            SUB_TILE_K=SUB_TILE_K,
            DATA_STYPE=data_stype,
            WIDEN_ACC=widen_acc,
            ACC_STYPE=acc_stype,
            C_acc_desc=acc_desc,
            ACC_INIT=self.accumulator_cast(Y_tile_desc, acc_desc, data_stype, acc_stype) if widen_acc and Bias is not None else "",
            ACC_STORE=self.accumulator_cast(acc_desc, Y_tile_desc, acc_stype, data_stype) if widen_acc else "",
            X = X, W = W, Y = Y,
            Bias = Bias,
            X_idx = X_idx,
            W_idx = W_idx,
            Bias_idx = Bias_idx,
            X_tile_desc = X_tile_desc,
            W_tile_desc = W_tile_desc,
            Y_tile_desc = Y_tile_desc,
            Bias_tile_desc = Bias_tile_desc,
            epilogue_nodes = epilogue_nodes,
            prologue_nodes = prologue_nodes,
            input_reorder = self.input_reorder,
            WEIGHT_INPUT=weight_input,
            WEIGHT_STYPE=mlir_common.DTYPE_TO_MLIR[storage_dtype],
            WEIGHT_VEC_SIZE=(
                extension_config.vpu_vector_length_bits // mlir_common.MLIR_TO_BIT[data_stype]
            ),
        )
        
        code = self._template_from_string(template).render(**kernel.render_options)
        kernel.add_loop_info([kernel.render_options["M"], kernel.render_options["N"], kernel.render_options["K"]], [kernel.render_options["TILE_M"], kernel.render_options["TILE_N"], kernel.render_options["TILE_K"]])
        return code

    @staticmethod
    def accumulator_cast(source, dest, source_type, dest_type):
        """Convert a whole tile through each lane's physical bank, including padded rows."""
        depth = max(source.get_numel_per_lane(), 2)
        width = min(depth, extension_config.vpu_vector_length_bits // 32)
        prefix = "acc_init" if dest_type == "f32" else "acc_output"
        operation = "extf" if dest_type == "f32" else "truncf"
        return f"""
      %{prefix}_src = memref.reinterpret_cast %{source.get_name()} to offset: [0], sizes: [{depth}], strides: [1] : {source.get_mlir_shape(source_type)} to memref<{depth}x{source_type}, 1>
      %{prefix}_dst = memref.reinterpret_cast %{dest.get_name()} to offset: [0], sizes: [{depth}], strides: [1] : {dest.get_mlir_shape(dest_type)} to memref<{depth}x{dest_type}, 1>
      %{prefix}_pad = arith.constant 0.0 : {source_type}
      affine.for %{prefix}_i = 0 to {depth} step {width} {{
        %{prefix}_v = vector.transfer_read %{prefix}_src[%{prefix}_i], %{prefix}_pad : memref<{depth}x{source_type}, 1>, vector<{width}x{source_type}>
        %{prefix}_cast = arith.{operation} %{prefix}_v : vector<{width}x{source_type}> to vector<{width}x{dest_type}>
        vector.transfer_write %{prefix}_cast, %{prefix}_dst[%{prefix}_i] : vector<{width}x{dest_type}>, memref<{depth}x{dest_type}, 1>
      }}"""

    def get_tile_candidates(self,
               kernel: MLIRTemplateKernel,
               template_buffer_node = None,
               epilogue_nodes: Optional[List[IRNode]] = None,
               prologue_nodes: Optional[List[IRNode]] = None,
               **kwargs):
        X, W, Y, M, N, K, n_epilogue_node, n_prologue_node, n_extra_read, weight_input, weight_node = self.extract_info(template_buffer_node, epilogue_nodes, prologue_nodes)
        precision_bytes = mlir_common.get_dtype_nbytes(X.get_dtype())
        return self.select_tile(kernel, M, N, K, n_epilogue_node, n_extra_read, n_prologue_node, precision_bytes,
                                weight_precision_bytes=mlir_common.get_dtype_nbytes(weight_input.get_dtype()), inline_weight_prologue=weight_node is not None,)

    def extract_info(self, template_buffer_node, epilogue_nodes, prologue_nodes):
        if template_buffer_node is not None:
            self.output_node = template_buffer_node

        # Extract input arguments info
        X, W, Y = self.input_nodes[0], self.input_nodes[1], self.output_node
        dtype_infos = [("X", X.get_dtype()), ("W", W.get_dtype()), ("Y", Y.get_dtype())]
        if len(self.input_nodes) > 2:
            dtype_infos.append(("Bias", self.input_nodes[2].get_dtype()))
        if len({dtype for _, dtype in dtype_infos}) != 1:
            dtype_desc = ", ".join(f"{name}={dtype}" for name, dtype in dtype_infos)
            raise NotImplementedError(f"Mixed dtype GEMM is not implemented yet ({dtype_desc})")
        X_tensor = empty_strided(X.layout.size, X.layout.stride)
        W_tensor = empty_strided(W.layout.size, W.layout.stride)
        if len(W_tensor.size()) > 2 or len(X_tensor.size()) > 2:
            raise NotImplementedError("Please report this case to us...")

        # Extract fusion info
        n_epilogue_node = len(epilogue_nodes) if epilogue_nodes is not None else 0
        n_prologue_node = len(prologue_nodes) if prologue_nodes is not None else 0
        n_extra_read = set()
        if epilogue_nodes is not None:
            for enode in epilogue_nodes:
                n_extra_read.update(enode.node.get_read_names())
            if self.output_node.name in n_extra_read:
                n_extra_read.remove(self.output_node.name)

        weight_input = W
        weight_node = None

        if prologue_nodes:
            output_name = next(iter(prologue_nodes[0].read_writes.writes)).name

            if output_name == W.get_name():
                for node in prologue_nodes:
                    for read in node.read_writes.reads:
                        candidate = V.graph.graph_inputs.get(read.name)
                        if candidate is not None and candidate.get_dtype() == float8_e4m3fn:
                            weight_input = candidate
                            weight_node = node

        # Select tile size
        M, N, K = X_tensor.size()[0], W_tensor.size()[1], X_tensor.size()[1]
        return X,W,Y,M,N,K,n_epilogue_node,n_prologue_node,len(n_extra_read), weight_input, weight_node

    def select_tile(self, kernel, M, N, K, n_extra_node, n_extra_read, n_prologue_node, precision_bytes, weight_precision_bytes=None, inline_weight_prologue=False,):
        data = {}
        gemm_shape = f"{M}_{N}_{K}"
        if "external" in extension_config.codegen_mapping_strategy:
            # case 1: use manual tile size
            path = Path(extension_config.codegen_external_mapping_file)
            with path.open("r") as f:
                data = json.load(f)
        if gemm_shape in data:
            tile_info = data[gemm_shape]
            if len(tile_info) == 3:
                TILE_M, TILE_N, TILE_K = tile_info.values()
                tile_candidates = [[TILE_M, TILE_N, TILE_K]]
            elif len(tile_info) == 6:
                TILE_M, TILE_N, TILE_K, SUB_TILE_M, SUB_TILE_N, SUB_TILE_K = tile_info.values()
                full_tile_candidates = [[TILE_M, TILE_N, TILE_K, SUB_TILE_M, SUB_TILE_N, SUB_TILE_K]]
                return full_tile_candidates
        else:
            # case 2: use heuristic mapping
            tile_candidates = kernel.gemm_combination_mapping(
                M, N, K,
                n_extra_node + n_extra_read,
                n_prologue_node,
                min_tile=True,
                precision_bytes=precision_bytes,
                weight_precision_bytes=weight_precision_bytes,
                inline_weight_prologue=inline_weight_prologue,
                accumulator_precision_bytes=4 if precision_bytes == 2 else 0,
            )

        # Edge case
        if (M == 0) or (N == 0) or (K == 0):
            TILE_M, TILE_N, TILE_K = 1, 1, 1
            tile_candidates = [[TILE_M, TILE_N, TILE_K]]

        full_tile_candidates = []
        for idx, (TILE_M, TILE_N, TILE_K) in enumerate(tile_candidates):
            # Case 1: calculate sub tile size for fine-grained DMA
            if extension_config.CONFIG_SUBTILE:
                full_tile_candidates.append([TILE_M, TILE_N, TILE_K]*2)
                SUB_TILE_M = TILE_M if (TILE_M < kernel.vector_lane or n_prologue_node) else kernel.vector_lane
                if (TILE_M == M and TILE_N == N and TILE_N <= 512):
                    SUB_TILE_N = TILE_N if TILE_N < kernel.vector_lane else kernel.vector_lane
                else: # Avoid Row Conflict of weights
                    SUB_TILE_N = TILE_N
                SUB_TILE_K = TILE_K
            # Case 2: None Subtile
            else:
                SUB_TILE_M = TILE_M
                SUB_TILE_N = TILE_N
                SUB_TILE_K = TILE_K
            full_tile_candidates.append([TILE_M,TILE_N,TILE_K, SUB_TILE_M, SUB_TILE_N, SUB_TILE_K])
        return full_tile_candidates
