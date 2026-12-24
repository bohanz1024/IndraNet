#include "model/program/execution.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

#include "model/loading.h"
#include "model/transformer/ops.h"
#include "model/transformer/program.h"
#include "support/settings.h"
#include "tfi/device.h"

namespace tfi::detail::program {

Gpu* DeviceContext::place(int64_t rows, double work, bool fp16) const {
    const auto mode = device();
    if (mode == Device::Cpu) return nullptr;
    const auto threshold = fp16 ? Knob::gpu_row_work_fp16 : Knob::gpu_row_work_fp32;
    if (mode == Device::Both && rows < knob_int(Knob::gpu_min_rows) && work < knob(threshold)) return nullptr;
    std::scoped_lock lock(mutex);
    if (!checked) {
        gpu = Gpu::create();
        checked = true;
    }
    if (!gpu && mode == Device::Gpu) throw std::runtime_error("GPU-only: no GPU for graph inference");
    return gpu.get();
}

const Tensor& Slot::tensor() {
    if (weight) {
        if (weight->dim() != 2) return weight->f32();
        if (data.empty()) data = weight->to_tensor();
    }
    return data;
}

const Shape& Slot::shape() const {
    return ids ? ids->shape : weight ? weight->shape : data.shape;
}

Frame::Frame(const ProgramIR& program, const DeviceContext& context, bool record)
    : graph(program), device(context), record(record), slots(graph.values.size()), shapes(slots.size()),
      regions(record ? slots.size() : 0), gradients(record ? slots.size() : 0) {}

namespace {

constexpr int64_t kMaxAxis = std::numeric_limits<int>::max();

void check_size(const Shape& shape, int64_t n) {
    // Multiplying positive factors separately checks strides even if a
    // different axis is zero (an initially empty history).
    Shape positive;
    for (auto d : shape) {
        if (d < 0 || d > kMaxAxis) throw std::invalid_argument("TFI graph: invalid tensor extent");
        if (d) positive.push_back(d);
    }
    (void)shape_numel(positive);
    if (shape_numel(shape) != n) throw std::invalid_argument("TFI graph: tensor size mismatch");
}

}  // namespace

// Resolve every shape before the first callback. Dynamic dimensions denote
// equal extents throughout the graph. Nothing is cached between requests.
void Frame::layout() {
    std::map<int64_t, int64_t> dimensions;
    auto bind = [&](int64_t key, int64_t size) {
        if ((key > 0 && key != size) || (dimensions.contains(key) && dimensions.at(key) != size))
            throw std::invalid_argument("TFI graph: shape mismatch for dimension " + std::to_string(key));
        if (key < 0) dimensions[key] = size;
    };
    for (int64_t i = 0; i < std::ssize(slots); ++i) {
        const auto& v = graph.values[i];
        auto& shape = shapes[i];
        if (v.op == "input" || v.op == "state") {
            const Slot& s = slots[i];
            shape = s.shape();
            if (shape.size() != v.shape.size()) throw std::invalid_argument("TFI graph: rank mismatch for " + v.name);
            check_size(shape, s.ids ? std::ssize(s.ids->data) : s.weight ? s.weight->numel() : s.data.numel());
            for (size_t j = 0; j < shape.size(); ++j) bind(v.shape[j], shape[j]);
        } else {
            for (auto id : v.inputs)
                if (v.op != "concat" && std::ranges::find(shapes[id], 0) != shapes[id].end())
                    throw std::invalid_argument("TFI graph: empty state must be appended before use");
            if (v.op == "concat") {
                int64_t size = 0;
                for (auto id : v.inputs) size += shapes[id][v.axis];
                if (size > kMaxAxis) throw std::invalid_argument("TFI graph: concat extent overflow");
                bind(v.shape[v.axis], size);
            }
            shape = v.shape;
            for (auto& d : shape)
                if (d < 0) d = dimensions.at(d);
        }
        if (v.op != "state" && std::ranges::find(shape, 0) != shape.end())
            throw std::invalid_argument("TFI graph: expected nonempty tensor");
        (void)shape_numel(shape);
        if (v.op == "linear" && shape_numel(shape) / shape.back() > kMaxAxis)
            throw std::invalid_argument("TFI graph: too many linear rows");
        if (v.op == "slice" && v.stop > shapes[v.inputs[0]][v.axis])
            throw std::invalid_argument("TFI graph: slice out of range");
        if (v.op == "causal_mask" && shape[shape.size() - 2] > shape.back())
            throw std::invalid_argument("TFI graph: more queries than keys");
    }
}

void Frame::project(int64_t id) {
    const auto& first = graph.values[id];
    if (first.group >= 0 && first.group != id) return;  // already computed
    const auto& x = slots[first.inputs[0]].tensor();
    const int64_t rows = x.numel() / x.size(-1);
    std::vector<const Weight*> weights, biases;
    bool half = false;
    double work = 0;
    for (int64_t i = id; i < std::ssize(slots); ++i) {
        const auto& v = graph.values[i];
        if (i > id && v.group != id) break;
        const auto& w = slots[v.inputs[1]];
        const Slot* b = v.inputs.size() == 3 ? &slots[v.inputs[2]] : nullptr;
        // A computed weight is an activation, so never put it in the GPU's
        // persistent matrix cache. Groups contain bound parameters only.
        if (!w.weight || (b && !b->weight)) {
            auto& matrix = slots[v.inputs[1]];
            const Tensor* bias = b ? &slots[v.inputs[2]].tensor() : nullptr;
            slots[i].data = linear(x, matrix.tensor(), bias);
            return;
        }
        weights.push_back(w.weight);
        biases.push_back(b ? b->weight : nullptr);
        half |= w.weight->is_fp16();
        work += static_cast<double>(rows) * w.weight->numel();
    }
    std::vector<Tensor> results;
    if (auto* gpu = device.place(rows, work, half && !record)) {
        try {
            results = gpu->linear_many(x, weights, biases, half && !record);
        } catch (const std::runtime_error&) {
            if (tfi::device() == Device::Gpu) throw;
        }
    }
    if (results.empty()) results = linear_many(x, weights, biases);
    for (size_t j = 0; j < results.size(); ++j) slots[id + j].data = std::move(results[j]);
}

Tensor Frame::region(int64_t id, const ProgramIR& body, const std::vector<const Slot*>& args) {
    auto frame = std::make_unique<Frame>(body, device, record);
    for (size_t i = 0; i < args.size(); ++i) frame->slots[body.inputs[i]] = *args[i];
    frame->run();
    Tensor result = frame->slots[body.outputs.begin()->second].tensor();
    if (record) regions[id].push_back(std::move(frame));
    return result;
}

Tensor Frame::evaluate(int64_t id) {
    const auto& v = graph.values[id];
    const auto& op = v.op;
    const auto& shape = shapes[id];
    auto arg = [&](size_t i) -> const Tensor& { return slots[v.inputs[i]].tensor(); };
    if (op == "constant") return Tensor({}, static_cast<float>(v.number));
    if (op == "identity" || op == "reshape") {
        const auto source = v.inputs[0];
        auto& slot = slots[source];
        if (v.view && (!record || graph.reverse.last_use[source] < 0) && !slot.weight &&
            graph.values[source].last_use == id)
            return std::move(slot.data).reshape(shape);
        return arg(0).reshape(shape);
    }
    if (op == "embedding") {
        const auto& tokens = slots[v.inputs[0]].ids->data;
        const auto& matrix = slots[v.inputs[1]];
        const int64_t width = shape.back();
        Tensor out(shape);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int64_t token = tokens[i];
            if (token < 0 || token >= matrix.shape()[0]) throw std::out_of_range("TFI graph: invalid token ID");
            if (matrix.weight) matrix.weight->read_rows(token, token + 1, out.ptr() + i * width);
            else std::copy_n(arg(1).ptr() + token * width, width, out.ptr() + i * width);
        }
        return out;
    }
    if (op == "add" || op == "subtract" || op == "multiply" || op == "divide")
        return elementwise(v, arg(0), arg(1), shape);
    if (op == "matmul") return product(arg(0), arg(1), shape);
    if (op == "normalize") {
        if (v.inputs.size() == 1) return normalize(arg(0), Tensor({shape.back()}, 1.f), nullptr, false, v.number);
        return normalize(arg(0), arg(1), v.inputs.size() == 3 ? &arg(2) : nullptr, v.mode == "layernorm", v.number);
    }
    if (op == "scale") return scale(arg(0), v.number);
    if (op == "transpose") return permute(arg(0), v.axes);
    if (op == "sum" || op == "mean" || op == "softmax") return reduce(v, arg(0), shape);
    if (op == "concat") {
        Tensor out(shape);
        int64_t offset = 0;
        for (auto src : v.inputs) {
            const Tensor& part = slots[src].tensor();
            slice_copy(out, part, v.axis, offset, true);
            offset += part.shape[v.axis];
        }
        return out;
    }
    if (op == "slice") {
        Tensor out(shape);
        slice_copy(out, arg(0), v.axis, v.start, false);
        return out;
    }
    if (op == "select") return arg(slots[v.inputs[0]].ids->data[0] ? 1 : 2);
    if (op == "cond") {
        const auto& chosen = slots[v.inputs[0]].ids->data[0] ? v.body : v.otherwise;
        std::vector<const Slot*> args;
        for (size_t i = 1; i < v.inputs.size(); ++i) args.push_back(&slots[v.inputs[i]]);
        return region(id, *chosen, args);
    }
    if (op == "last") {
        const auto& x = arg(0);
        return Tensor(shape, std::vector<float>(x.data.end() - shape_numel(shape), x.data.end()));
    }
    if (op == "scan") {
        const auto& sequence = arg(0);
        const int64_t length = sequence.shape.front(), width = sequence.numel() / length;
        Slot item, carry;
        item.data = Tensor(Shape(sequence.shape.begin() + 1, sequence.shape.end()));
        carry.data = arg(1);
        std::vector<const Slot*> args{&item, &carry};
        for (size_t i = 2; i < v.inputs.size(); ++i) args.push_back(&slots[v.inputs[i]]);
        Tensor out(shape);
        for (int64_t t = 0; t < length; ++t) {
            std::copy_n(sequence.ptr() + t * width, width, item.data.ptr());
            carry.data = region(id, *v.body, args);
            std::ranges::copy(carry.data.data, out.ptr() + t * carry.data.numel());
        }
        return out;
    }
    Tensor out = arg(0);
    if (op == "activate") activate_(out, v.mode);
    else if (op == "softcap") {
        const float cap = v.number;
        for (float& x : out.data) x = cap * std::tanh(x / cap);
    } else if (op == "causal_mask") mask(out, v.number, -std::numeric_limits<float>::infinity());
    else if (op == "rope") rotate(out, v, *slots[v.inputs[1]].ids, false);
    else throw std::logic_error("TFI graph: unbound operation " + op);
    return out;
}

void Frame::run(const Hooks* hooks, const ActivationCache* seeds) {
    layout();
    if (seeds) {
        if (seeds->empty()) throw std::invalid_argument("TFI graph: missing output gradients");
        for (const auto& [name, seed] : *seeds) {
            const auto dest = graph.outputs.find(name);
            if (dest == graph.outputs.end() || shapes[dest->second] != seed.shape ||
                seed.numel() != shape_numel(seed.shape))
                throw std::invalid_argument("TFI graph: invalid gradient seed " + name);
            accumulate(dest->second, seed);
        }
    }
    const int64_t n = std::ssize(slots);
    for (int64_t i = 0; i < n; ++i) {
        const auto& v = graph.values[i];
        if (v.op == "param" || v.integer) continue;
        auto& slot = slots[i];
        bool observe = hooks && !v.name.empty();
        if (v.op == "linear") project(i);
        else if (v.op == "activate" && !record && i + 1 < n && graph.values[i + 1].glu &&
                 (!observe || !hooks->matches(v.name))) {
            // The sole consumer is a multiplication. An observer at the
            // activation forces separate kernels and sees the true boundary.
            auto& product = slots[i + 1].data;
            product = slots[v.inputs.front()].tensor();
            activate_(product, v.mode, &slots[graph.values[i + 1].inputs[1]].tensor());
            observe = false;
        } else if (v.op != "input" && v.op != "state" && slot.data.empty()) slot.data = evaluate(i);
        if (v.op == "cond" && slot.data.shape != shapes[i])
            throw std::invalid_argument("TFI graph: branch returned an inconsistent extent");
        if (observe) {
            hooks->run(v.name, slot.data);
            if (slot.data.shape != shapes[i] || slot.data.numel() != shape_numel(shapes[i]))
                throw std::invalid_argument("TFI graph: hook changed shape at " + v.name);
        }
        auto release = [&](int64_t id) {
            if (graph.values[id].last_use == i && (!record || graph.reverse.last_use[id] < 0))
                slots[id].data = {};
        };
        for (auto src : v.inputs) release(src);
        release(i);
    }
}

}  // namespace tfi::detail::program

namespace tfi {
namespace {

using detail::program::Frame;

std::string read_program(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(file), {}};
}

template <typename Map>
const auto& lookup(const Map& values, const std::string& name) {
    const auto item = values.find(name);
    if (item == values.end()) throw std::invalid_argument("TFI graph: missing " + name);
    return item->second;
}

}  // namespace

struct Program::Impl {
    detail::ProgramIR program;
    std::set<std::string> observables;
    std::map<std::string, Weight> weights;
    detail::program::DeviceContext device;  // destroyed before the weights it references

    explicit Impl(detail::ProgramIR ir) : program(std::move(ir)) {
        for (const auto& value : program.values)
            if (!value.name.empty() && !value.integer && value.op != "param") observables.insert(value.name);
    }

    void check_parameters() const {
        for (const auto& [name, id] : program.parameters)
            if (lookup(weights, name).shape != program.values[id].shape)
                throw std::invalid_argument("TFI graph: wrong shape for parameter " + name);
        if (weights.size() != program.parameters.size()) throw std::invalid_argument("TFI graph: unexpected parameter");
    }

    Frame prepare(const ProgramInputs& inputs, const ActivationCache& state, const Hooks* hooks, bool record) const {
        if (hooks) {
            if (hooks->has_positions() || hooks->has_pattern_rows())
                throw std::invalid_argument("TFI graph: sequence positions require a decoder");
            for (const auto& entry : hooks->entries_)
                if (!entry.name.empty() && !observables.contains(entry.name))
                    throw std::invalid_argument("TFI graph: no hook point named " + entry.name);
        }
        Frame frame(program, device, record);
        for (auto id : program.inputs) {
            const auto& v = program.values[id];
            const auto& input = lookup(inputs, v.name);
            if (v.integer != std::holds_alternative<IntTensor>(input))
                throw std::invalid_argument("TFI graph: wrong dtype for " + v.name);
            if (v.integer) frame.slots[id].ids = &std::get<IntTensor>(input);
            else frame.slots[id].data = std::get<Tensor>(input);
        }
        for (const auto& [name, id] : program.states) frame.slots[id].data = lookup(state, name);
        if (inputs.size() != program.inputs.size() || state.size() != program.states.size())
            throw std::invalid_argument("TFI graph: unexpected input or state");
        for (const auto& [name, id] : program.parameters) frame.slots[id].weight = &weights.at(name);
        return frame;
    }
};

Program Program::from_json(const std::string& text, std::map<std::string, Tensor> weights, WeightFormat format) {
    auto impl = std::make_shared<Impl>(detail::bind_ir(json::parse(text)));
    for (auto& [name, t] : weights) {
        const auto id = lookup(impl->program.parameters, name);
        if (t.shape != impl->program.values[id].shape || shape_numel(t.shape) != t.numel())
            throw std::invalid_argument("TFI graph: invalid parameter " + name);
        impl->weights.emplace(name, detail::make_weight(std::move(t), format));
    }
    impl->check_parameters();
    return Program(std::move(impl));
}

TransformerModel TransformerModel::load_program(const std::string& path, const std::string& program,
                                                WeightFormat format) {
    return std::get<TransformerModel>(Program::bind(path, read_program(program), format, Program::Interface::decoder));
}

Program Program::load(const std::string& checkpoint, const std::string& program, WeightFormat format) {
    std::optional<std::string> text;
    if (!program.empty()) text = read_program(program);
    return std::get<Program>(bind(checkpoint, std::move(text), format, Interface::tensors));
}

std::variant<TransformerModel, Program> Program::bind(const std::string& checkpoint, std::optional<std::string> text,
                                                     WeightFormat format, Interface requested) {
    if (!text) {
        text = detail::inspect_checkpoint(checkpoint).graph;
        if (text->empty()) {
            if (requested == Interface::tensors)
                throw std::invalid_argument(checkpoint + " has no embedded MDL graph");
            return TransformerModel::load(checkpoint, format);
        }
    }
    const auto root = json::parse(*text);
    if (root.at("version").as_int() == 1) {
        if (requested == Interface::tensors)
            throw std::invalid_argument("version 1 requires the decoder interface");
        const auto decoder = detail::parse_program(root);
        return TransformerModel::load_weights(checkpoint, format, &decoder);
    }
    auto ir = detail::bind_ir(root, nullptr, requested != Interface::tensors);
    if (ir.transformer && requested != Interface::tensors)
        return TransformerModel::load_weights(checkpoint, format, nullptr, &ir);
    if (requested == Interface::decoder)
        throw std::invalid_argument("no compatible transformer regions; use Program");
    auto impl = std::make_shared<Impl>(std::move(ir));
    auto header = detail::load_weights(checkpoint, format, impl->weights);
    if (!header.int_tensors.empty()) throw std::invalid_argument("TFI graph: unexpected integer parameter");
    impl->check_parameters();
    return Program(std::move(impl));
}

ActivationCache Program::initial_state() const {
    ActivationCache result;
    for (const auto& [name, id] : impl_->program.states) {
        Shape shape = impl_->program.values[id].shape;
        for (auto& d : shape)
            if (d < 0) d = 0;
        result.emplace(name, Tensor(shape, 0.f));
    }
    return result;
}

std::vector<std::string> Program::hook_names() const {
    std::vector<std::string> names;
    for (const auto& value : impl_->program.values)
        if (impl_->observables.contains(value.name)) names.push_back(value.name);
    return names;
}

HalfCounts Program::half_counts() const {
    const auto& context = impl_->device;
    std::scoped_lock lock(context.mutex);
    return context.gpu ? context.gpu->half_counts() : HalfCounts{};
}

ProgramResult Program::forward(const ProgramInputs& inputs, const ActivationCache& state, const Hooks* hooks) const {
    auto frame = impl_->prepare(inputs, state, hooks, false);
    frame.run(hooks);
    ProgramResult result;
    for (const auto& [name, id] : impl_->program.outputs) result.outputs.emplace(name, frame.slots[id].tensor());
    for (const auto& [name, id] : impl_->program.updates) result.state.emplace(name, frame.slots[id].tensor());
    return result;
}

ActivationCache Program::gradients(const ProgramInputs& inputs, const ActivationCache& seeds,
                                     const ActivationCache& state, const Hooks* hooks) const {
    auto frame = impl_->prepare(inputs, state, hooks, true);
    frame.run(hooks, &seeds);
    frame.reverse();
    ActivationCache result;
    for (int64_t id = 0; id < std::ssize(impl_->program.values); ++id) {
        const auto& value = impl_->program.values[id];
        if (!value.name.empty() && !value.integer) result.emplace(value.name, std::move(frame.grad(id)));
    }
    return result;
}

}  // namespace tfi
