// Offline lowering. Each result keeps its logical ID through rewrites, even
// when two or more results become the outputs of one physical operation.
#include <algorithm>
#include <stdexcept>

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"

#include "lowering.h"

#define GET_OP_CLASSES
#include "TFIOps.h.inc"
#define GET_OP_CLASSES
#include "TFIOps.cpp.inc"

namespace tfi::compiler {
namespace {

using mlir::Operation;

class TFIDialect : public mlir::Dialect {
  public:
    static llvm::StringRef getDialectNamespace() { return "tfi"; }
    explicit TFIDialect(mlir::MLIRContext* ctx) : Dialect(getDialectNamespace(), ctx, mlir::TypeID::get<TFIDialect>()) {
        addOperations<
#define GET_OP_LIST
#include "TFIOps.cpp.inc"
            >();
    }
};

// Distinct symbolic extents stay in the portable program. MLIR represents
// each as dynamic. Rewrites which require equality check the original symbols.
void result_type(mlir::OpBuilder& b, mlir::OperationState& state, Shape dims, bool integer, int64_t id) {
    for (auto& dim : dims)
        if (dim < 0) dim = mlir::ShapedType::kDynamic;
    mlir::Type type = b.getF32Type();
    if (integer) type = b.getI64Type();
    state.addTypes(mlir::RankedTensorType::get(dims, type));
    state.addAttribute("id", b.getI64IntegerAttr(id));
}

void import_graph(mlir::ModuleOp module, const ::tfi::detail::DecoderProgram& program, const ModelConfig& cfg) {
    mlir::OpBuilder b(module.getContext());
    b.setInsertionPointToEnd(module.getBody());
    std::vector<mlir::Value> values;
    std::vector<ModelConfig> layers;
    for (int64_t i = 0; i < cfg.n_layers; ++i) layers.push_back(cfg.layer_config(i));
    for (const auto& v : program.values) {
        const auto& c = v.layer < 0 ? cfg : layers.at(v.layer);
        mlir::OperationState state(module.getLoc(), "tfi." + v.op);
        for (auto input : v.inputs) state.addOperands(values.at(input));
        result_type(b, state, v.shape, v.dtype == "i64", values.size());
        state.addAttribute("port", b.getStringAttr(v.port));
        state.addAttribute("layer", b.getI64IntegerAttr(v.layer));
        if (!v.weights.empty()) {
            llvm::SmallVector<mlir::Attribute> refs;
            for (const auto& w : v.weights) refs.push_back(b.getStringAttr(w));
            state.addAttribute("weights", b.getArrayAttr(refs));
        }
        if (v.op == "rope") state.addAttribute("pairs", b.getI64IntegerAttr(program.layout.layers.at(v.layer).pairs));
        if (v.op == "side_slice") state.addAttribute("offset", b.getI64IntegerAttr(v.layer * program.layout.side));
        if (v.op == "activate") state.addAttribute("activation", b.getStringAttr(c.mlp_activation()));
        if (v.op == "normalize") state.addAttribute("norm", b.getStringAttr(c.layernorm() ? "layer" : "rms"));
        if (v.op == "causal" && c.sliding_window) state.addAttribute("window", b.getI64IntegerAttr(*c.sliding_window));
        values.push_back(b.create(state)->getResult(0));
    }
    mlir::OperationState outputs(module.getLoc(), OutputsOp::getOperationName());
    outputs.addAttribute("id", b.getI64IntegerAttr(values.size()));
    outputs.addOperands(values.back());
    for (auto [k, v] : program.state) {
        outputs.addOperands(values.at(k));
        outputs.addOperands(values.at(v));
    }
    b.create(outputs);
}

int64_t id(Operation* op) { return op->getAttrOfType<mlir::IntegerAttr>("id").getInt(); }

// Measure lifetimes on the logical graph before grouping. A later execution
// can extend these for snapshots, backward saves and pending device reads.
void lifetimes(mlir::ModuleOp module, auto& choices) {
    for (auto& op : *module.getBody()) {
        if (llvm::isa<OutputsOp>(op)) continue;
        int64_t last = id(&op);
        for (auto* user : op.getUsers()) last = std::max(last, id(user));
        auto& v = choices.at(id(&op));
        v.last_use = last;
        v.group = -1;
    }
}

void specialize(mlir::ModuleOp module) {
    mlir::IRRewriter rw(module.getContext());
    for (auto& op : llvm::make_early_inc_range(module.getBody()->getOperations())) {
        llvm::StringRef name;
        if (llvm::isa<NormalizeOp>(op))
            name = op.getAttrOfType<mlir::StringAttr>("norm").getValue() == "layer" ? LayerNormOp::getOperationName()
                                                                                   : RmsNormOp::getOperationName();
        else if (llvm::isa<CausalOp>(op))
            name = op.hasAttr("window") ? WindowAttentionOp::getOperationName() : FullAttentionOp::getOperationName();
        else if (llvm::isa<IdentityOp>(op))
            name = AliasOp::getOperationName();
        else if (llvm::isa<MergeOp>(op)) {
            // mix already produces contiguous [rows, heads, width].
            if (!op.getOperand(0).getDefiningOp<MixOp>()) continue;
            name = ViewOp::getOperationName();
        } else
            continue;
        rw.setInsertionPoint(&op);
        mlir::OperationState state(op.getLoc(), name, op.getOperands(), op.getResultTypes(), op.getAttrs());
        rw.replaceOp(&op, rw.create(state));
    }
}

// Keep every logical result so execution can expose intermediate activations.
void combine(mlir::ModuleOp module) {
    mlir::IRRewriter rw(module.getContext());
    for (auto* op = &module.getBody()->front(); op;) {
        auto* next = op->getNextNode();
        llvm::SmallVector<Operation*> parts{op};
        llvm::SmallVector<mlir::Value> inputs;
        llvm::StringRef name;
        if (llvm::isa<LinearOp>(op)) {
            while (next && llvm::isa<LinearOp>(next) && next->getOperand(0) == op->getOperand(0)) {
                parts.push_back(next);
                next = next->getNextNode();
            }
            inputs.push_back(op->getOperand(0));
            name = ProjectGroupOp::getOperationName();
        } else if (llvm::isa<ActivateOp>(op) && next && llvm::isa<MultiplyOp>(next) &&
                   next->getOperand(0) == op->getResult(0) && op->hasOneUse()) {
            parts.push_back(next);
            inputs = {op->getOperand(0), next->getOperand(1)};
            next = next->getNextNode();
            name = GluOp::getOperationName();
        }
        if (parts.size() > 1) {
            rw.setInsertionPoint(op);
            mlir::OperationState state(op->getLoc(), name);
            state.addOperands(inputs);
            llvm::SmallVector<mlir::Attribute> results;
            for (auto* part : parts) {
                state.addTypes(part->getResultTypes());
                results.push_back(part->getAttrDictionary());
            }
            state.addAttribute("ports", rw.getArrayAttr(results));
            auto* replacement = rw.create(state);
            for (size_t i = parts.size(); i-- > 0;) rw.replaceOp(parts[i], replacement->getResult(i));
        }
        op = next;
    }
}

// The program stores the selected implementations alongside the original
// dependency edges. Groups share their first ID, never an address or slot.
void export_graph(mlir::ModuleOp module, auto& choices) {
    for (auto& op : *module.getBody()) {
        if (llvm::isa<OutputsOp>(op)) continue;
        if (auto ports = op.getAttrOfType<mlir::ArrayAttr>("ports")) {
            int64_t first = -1;
            for (auto attr : ports) {
                auto port = llvm::cast<mlir::DictionaryAttr>(attr);
                auto index = port.getAs<mlir::IntegerAttr>("id").getInt();
                auto& v = choices.at(index);
                if (first < 0) first = index;
                if (llvm::isa<ProjectGroupOp>(op)) {
                    v.kernel = "linear";
                    v.group = first;
                } else if (llvm::isa<GluOp>(op)) {
                    v.kernel = index == first ? port.getAs<mlir::StringAttr>("activation").str() : "glu";
                }
            }
        } else {
            auto& v = choices.at(id(&op));
            if (llvm::isa<ActivateOp>(op))
                v.kernel = op.getAttrOfType<mlir::StringAttr>("activation").str();
            else v.kernel = op.getName().stripDialect().str();
        }
    }
}

// Keep the forward scheduling passes independent of the extra reverse
// uses. Each grouped result retains its logical ID after the rewrites.
void reverse_ssa(mlir::ModuleOp module, ::tfi::detail::DecoderProgram& graph) {
    mlir::OpBuilder b(module.getContext());
    b.setInsertionPointToEnd(module.getBody());
    std::vector<mlir::Value> values(graph.values.size()), gradients(values.size());
    llvm::DenseMap<mlir::Value, int64_t> index;
    for (auto& op : *module.getBody()) {
        auto ports = op.getAttrOfType<mlir::ArrayAttr>("ports");
        for (auto result : op.getResults()) {
            const auto i = ports ? llvm::cast<mlir::DictionaryAttr>(ports[result.getResultNumber()])
                                       .getAs<mlir::IntegerAttr>("id").getInt()
                                 : id(&op);
            values[i] = result;
            index[result] = i;
        }
    }
    // Logits seed the reverse pass. Returned K/V is persistent state.
    mlir::OperationState seed(module.getLoc(), SeedOp::getOperationName());
    seed.addTypes(values.back().getType());
    seed.addAttribute("id", b.getI64IntegerAttr(std::ssize(values) - 1));
    gradients.back() = b.create(seed)->getResult(0);
    // Walk the logical results of the rewritten MLIR in reverse order.
    // A live cotangent is the demand for a derivative, including readers
    // several layers away from a shared K/V writer.
    for (int64_t i = std::ssize(values); i-- > 0;) {
        if (!gradients[i]) continue;
        const auto step = ::tfi::detail::adjoint(graph, i);
        if (step.op.empty()) continue;
        mlir::OperationState state(module.getLoc(), VjpOp::getOperationName());
        state.addOperands(gradients[step.id]);
        for (auto i : step.reads) state.addOperands(values[i]);
        state.addAttribute("id", b.getI64IntegerAttr(step.id));
        state.addAttribute("kernel", b.getStringAttr(step.op));
        state.addAttribute("targets", b.getDenseI64ArrayAttr(step.targets));
        for (auto i : step.targets) state.addTypes(values[i].getType());
        auto* rule = b.create(state);
        for (auto [i, result] : llvm::zip(step.targets, rule->getResults())) {
            if (!gradients[i]) gradients[i] = result;
            else {
                mlir::OperationState sum(module.getLoc(), AccumulateOp::getOperationName());
                sum.addOperands({gradients[i], result});
                sum.addTypes(values[i].getType());
                gradients[i] = b.create(sum)->getResult(0);
            }
        }
    }
    // Lower the typed sums to in-place accumulation into each target
    // slot. The final use of a saved forward result releases its storage.
    auto& tape = graph.reverse;
    tape.steps.clear();
    tape.last_use.assign(values.size(), -1);
    for (auto vjp : module.getOps<VjpOp>()) {
        ::tfi::detail::Adjoint step{vjp.getKernel().str(), id(vjp), {}, {}};
        for (auto i : vjp.getTargets()) step.targets.push_back(i);
        for (auto operand : vjp.getPrimals()) {
            const auto i = index.at(operand);
            step.reads.push_back(i);
            tape.last_use[i] = std::ssize(tape.steps);
        }
        tape.steps.push_back(std::move(step));
    }
}

}  // namespace

void lower(::tfi::detail::DecoderProgram& program, const ModelConfig& config, bool dump) {
    mlir::MLIRContext ctx(mlir::MLIRContext::Threading::DISABLED);
    ctx.getOrLoadDialect<TFIDialect>();
    mlir::OwningOpRef<mlir::ModuleOp> module(mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx)));
    import_graph(*module, program, config);
    if (failed(mlir::verify(*module))) throw std::runtime_error("invalid TFI graph");
    lifetimes(*module, program.values);
    specialize(*module);
    combine(*module);
    export_graph(*module, program.values);
    reverse_ssa(*module, program);
    if (failed(mlir::verify(*module))) throw std::runtime_error("invalid lowered program");
    if (dump) module->print(llvm::errs());
}

}  // namespace tfi::compiler
