// The tensor values are logical. Transient storage and device choices belong to execution.
include "mlir/IR/OpBase.td"

def TFI : Dialect {
  let name = "tfi";
  let cppNamespace = "::tfi::compiler";
}

class ValueOp<string name, dag inputs> : Op<TFI, name> {
  let arguments = inputs;
  let results = (outs AnyRankedTensor:$result);
}
class Source<string name> : ValueOp<name, (ins)>;
class Unary<string name> : ValueOp<name, (ins AnyRankedTensor:$input)>;
class Binary<string name> : ValueOp<name, (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs)>;

def TokensOp : Source<"tokens">;
def PositionsOp : Source<"positions">;
def EmbeddingOp : Unary<"embedding">;
def ScaleOp : Unary<"scale">;
def LearnedOp : Unary<"learned">;
def SinusoidalOp : Unary<"sinusoidal">;
def AddOp : Binary<"add">;
def IdentityOp : Unary<"identity">;
def NormalizeOp : Unary<"normalize">;
// A decoder references parameters by name. In MDL they are SSA operands.
def LinearOp : ValueOp<"linear", (ins AnyRankedTensor:$input, Variadic<AnyRankedTensor>:$parameters)>;
def ParamOp : Source<"param">;
def ApplyOp : ValueOp<"apply", (ins Variadic<AnyRankedTensor>:$args, StrAttr:$kind)>;
def HeadsOp : Unary<"heads">;
def RopeOp : Binary<"rope">;
def CausalOp : Binary<"causal">;
def MixOp : Binary<"mix">;
def MergeOp : Unary<"merge">;
def ActivateOp : Unary<"activate">;
def MultiplyOp : Binary<"multiply">;
def SoftcapOp : Unary<"softcap">;

def AliasOp : Unary<"alias">;
def ViewOp : Unary<"view">;
def LayerNormOp : Unary<"layer_norm">;
def RmsNormOp : Unary<"rms_norm">;
def FullAttentionOp : Binary<"full_attention">;
def WindowAttentionOp : Binary<"window_attention">;
def ProjectGroupOp : Op<TFI, "project_group"> {
  let arguments = (ins AnyRankedTensor:$input, Variadic<AnyRankedTensor>:$parameters);
  let results = (outs Variadic<AnyRankedTensor>:$projections);
}
// Keep the activation as a logical result even if execution can omit its storage.
def GluOp : Op<TFI, "glu"> {
  let arguments = (ins AnyRankedTensor:$gate, AnyRankedTensor:$up);
  let results = (outs AnyRankedTensor:$activated, AnyRankedTensor:$product);
}
def OutputsOp : Op<TFI, "outputs"> {
  let arguments = (ins Variadic<AnyRankedTensor>:$outputs);
}

// Reverse SSA. A cotangent seed belongs to a result value, not to any
// particular objective. Every use contributes an edge to its accumulator.
def SeedOp : Source<"seed">;
def AccumulateOp : Binary<"accumulate">;
def VjpOp : Op<TFI, "vjp"> {
  let arguments = (ins AnyRankedTensor:$cotangent, Variadic<AnyRankedTensor>:$primals,
                       StrAttr:$kernel, DenseI64ArrayAttr:$targets);
  let results = (outs Variadic<AnyRankedTensor>:$contributions);
}
