// Offline lowering. Each result keeps its logical ID through rewrites, even
// when two or more results become the outputs of one physical operation.
#include <algorithm>
#include <stdexcept>

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"

#include "lowering.h"
#include "model/transformer/recognition.h"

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

// MDL keeps the logical operations and their attributes in the verified
// program. Only operations with a scheduling rule need a specialized MLIR op.
void import_graph(mlir::ModuleOp module, const ::tfi::detail::ProgramIR& graph) {
    mlir::OpBuilder b(module.getContext());
    b.setInsertionPointToEnd(module.getBody());
    std::vector<mlir::Value> values;
    for (const auto& v : graph.values) {
        auto kind = ApplyOp::getOperationName();
        if (v.op == "param") kind = ParamOp::getOperationName();
        else if (v.op == "linear") kind = LinearOp::getOperationName();
        else if (v.op == "activate") kind = ActivateOp::getOperationName();
        else if (v.op == "multiply") kind = MultiplyOp::getOperationName();
        else if (v.op == "reshape" || v.op == "identity") kind = ViewOp::getOperationName();
        mlir::OperationState state(module.getLoc(), kind);
        for (auto input : v.inputs) state.addOperands(values.at(input));
        result_type(b, state, v.shape, v.integer, values.size());
        state.addAttribute("kind", b.getStringAttr(v.op));
        state.addAttribute("dims", b.getDenseI64ArrayAttr(v.shape));
        if (v.op == "activate") state.addAttribute("activation", b.getStringAttr(v.mode));
        if (v.op == "multiply" && graph.values[v.inputs[0]].shape != graph.values[v.inputs[1]].shape)
            state.addAttribute("broadcast", b.getUnitAttr());
        values.push_back(b.create(state)->getResult(0));
    }
    mlir::OperationState outputs(module.getLoc(), OutputsOp::getOperationName());
    outputs.addAttribute("id", b.getI64IntegerAttr(values.size()));
    for (const auto& [_, i] : graph.outputs) outputs.addOperands(values.at(i));
    for (const auto& [_, i] : graph.updates) outputs.addOperands(values.at(i));
    b.create(outputs);
}

int64_t id(Operation* op) { return op->getAttrOfType<mlir::IntegerAttr>("id").getInt(); }

// Discover decoder regions before local rewrites hide individual projection
// results. Def-use edges, including the terminal outputs, come from MLIR.
// The ID-indexed side table retains checked mathematical attributes and the
// state signature, which are not repeated on physical operations.
void analyze(mlir::ModuleOp module, ::tfi::detail::ProgramIR& ssa) {
    for (auto& op : module.getBody()->getOperations()) {
        auto args = op.getOperands();
        if (llvm::isa<OutputsOp>(op)) {
            size_t i = 0;
            for (auto& [_, v] : ssa.outputs) v = id(args[i++].getDefiningOp());
            for (auto& [_, v] : ssa.updates) v = id(args[i++].getDefiningOp());
            continue;
        }
        auto& v = ssa.values.at(id(&op));
        v.op = op.getAttrOfType<mlir::StringAttr>("kind").str();
        v.inputs.clear();
        for (auto input : args) v.inputs.push_back(id(input.getDefiningOp()));
    }
    ssa.reverse = ::tfi::detail::differentiate(ssa);
    ssa.transformer = ::tfi::detail::recognize_decoder(ssa);
    const auto& decoder = ssa.transformer;
    if (!decoder) return;
    mlir::Builder builder(module.getContext());
    llvm::SmallVector<mlir::Attribute> regions;
    for (const auto& layer : decoder->layers) {
        mlir::NamedAttrList ports;
        for (const auto& [role, value] : layer.ports) ports.set(role, builder.getI64IntegerAttr(value));
        regions.push_back(ports.getDictionary(module.getContext()));
    }
    module->setAttr("tfi.transformer", builder.getArrayAttr(regions));
}

// Measure lifetimes on the logical graph before grouping. A later execution
// can extend these for snapshots, backward saves and pending device reads.
void lifetimes(mlir::ModuleOp module, auto& choices) {
    for (auto& op : *module.getBody()) {
        if (llvm::isa<OutputsOp>(op)) continue;
        int64_t last = id(&op);
        for (auto* user : op.getUsers()) last = std::max(last, id(user));
        choices.at(id(&op)).last_use = last;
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

// Computed weights are allowed in MDL, but only parameter projections group.
bool projection(Operation* op) {
    return llvm::isa<LinearOp>(op) && llvm::all_of(op->getOperands().drop_front(), [](mlir::Value v) {
        return v.getDefiningOp<ParamOp>() != nullptr;
    });
}

// Keep every logical result so execution can expose intermediate activations.
void combine(mlir::ModuleOp module) {
    mlir::IRRewriter rw(module.getContext());
    for (auto* op = &module.getBody()->front(); op;) {
        auto* next = op->getNextNode();
        llvm::SmallVector<Operation*> parts{op};
        llvm::SmallVector<mlir::Value> inputs;
        llvm::StringRef name;
        if (projection(op)) {
            while (next && projection(next) && next->getOperand(0) == op->getOperand(0)) {
                parts.push_back(next);
                next = next->getNextNode();
            }
            inputs.push_back(op->getOperand(0));
            for (auto* part : parts)
                llvm::append_range(inputs, part->getOperands().drop_front());
            name = ProjectGroupOp::getOperationName();
        } else if (llvm::isa<ActivateOp>(op) && next && llvm::isa<MultiplyOp>(next) &&
                   next->getOperand(0) == op->getResult(0) && op->hasOneUse() &&
                   !next->hasAttr("broadcast")) {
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
                    auto key = port.contains("kind") ? "kind" : "activation";
                    v.kernel = index == first ? port.getAs<mlir::StringAttr>(key).str() : "glu";
                }
            }
        } else {
            auto& v = choices.at(id(&op));
            if (op.hasAttr("kind") && !llvm::isa<ViewOp>(op))
                v.kernel = op.getAttrOfType<mlir::StringAttr>("kind").str();
            else if (llvm::isa<ActivateOp>(op))
                v.kernel = op.getAttrOfType<mlir::StringAttr>("activation").str();
            else v.kernel = op.getName().stripDialect().str();
        }
    }
}

// Keep the forward scheduling passes independent of the extra reverse
// uses. Each grouped result retains its logical ID after the rewrites.
void reverse_ssa(mlir::ModuleOp module, ::tfi::detail::ProgramIR& graph) {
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
    for (const auto& [_, i] : graph.outputs) {
        if (gradients[i]) continue;
        mlir::OperationState seed(module.getLoc(), SeedOp::getOperationName());
        seed.addTypes(values[i].getType());
        seed.addAttribute("id", b.getI64IntegerAttr(i));
        gradients[i] = b.create(seed)->getResult(0);
    }
    for (const auto& step : graph.reverse.steps) {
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

void schedule(auto& choices, bool dump, const auto& import_graph_into, ::tfi::detail::ProgramIR* graph = nullptr) {
    mlir::MLIRContext ctx(mlir::MLIRContext::Threading::DISABLED);
    ctx.getOrLoadDialect<TFIDialect>();
    mlir::OwningOpRef<mlir::ModuleOp> module(mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx)));
    import_graph_into(*module);
    if (failed(mlir::verify(*module))) throw std::runtime_error("invalid TFI graph");
    lifetimes(*module, choices);
    specialize(*module);
    combine(*module);
    if (failed(mlir::verify(*module))) throw std::runtime_error("invalid lowered graph");
    export_graph(*module, choices);
    if (graph) {
        reverse_ssa(*module, *graph);
        if (failed(mlir::verify(*module))) throw std::runtime_error("invalid reverse graph");
    }
    if (dump) module->print(llvm::errs());
}

}  // namespace

void lower(::tfi::detail::DecoderProgram& program, const ModelConfig& cfg, bool dump) {
    schedule(program.values, dump, [&](auto module) { import_graph(module, program, cfg); });
}

void lower(::tfi::detail::ProgramIR& graph, bool dump) {
    struct Choice {
        std::string kernel;
        int64_t group = -1, last_use = -1;
    };
    std::vector<Choice> choices(graph.values.size());
    schedule(choices, dump, [&](auto module) {
        import_graph(module, graph);
        analyze(module, graph);
    }, &graph);
    for (size_t i = 0; i < choices.size(); ++i) {
        auto& v = graph.values[i];
        v.last_use = choices[i].last_use;
        v.group = choices[i].group;
        v.glu = choices[i].kernel == "glu";
        v.view = choices[i].kernel == "view";
    }
}

}  // namespace tfi::compiler
