// One portable emitter for native and offline lowering. Preserve the SSA
// and mathematical attributes, replacing only the verified implementation.
#include "model/program/program.h"

#include <format>

#include "model/transformer/recognition.h"
#include "tfi/program.h"

namespace tfi::detail {
namespace {

std::string array(const auto& values, const auto& emit) {
    std::string s = "[";
    for (const auto& v : values) {
        if (s.size() > 1) s += ',';
        s += emit(v);
    }
    return s + ']';
}

std::string ids(const Shape& v) {
    return array(v, [](auto i) { return std::to_string(i); });
}

std::string ports(const Ports& values) {
    std::string s = "{";
    for (const auto& [key, id] : values) {
        if (s.size() > 1) s += ',';
        s += json::quote(key) + ':' + std::to_string(id);
    }
    return s + '}';
}

// Attributes other than regions are scalars and arrays of scalars.
std::string attribute(const json::Value& v) {
    if (v.is_string()) return json::quote(v.string);
    if (v.is_number()) return std::format("{}", v.number);
    if (v.is_bool()) return v.boolean ? "true" : "false";
    if (v.is_array()) return array(v.array, attribute);
    throw std::logic_error("unsupported program attribute");
}

std::string emit(const json::Value& src, ProgramIR& graph, const Lowering& lower, bool top) {
    if (lower) lower(graph);
    else if (top) graph.transformer = recognize_decoder(graph);
    const auto& values = src.at("values").array;
    std::string out = R"({"format":"tfi.program","version":3,"values":[)";
    for (size_t i = 0; i < values.size(); ++i) {
        const auto& v = graph.values[i];
        const auto& attrs = values[i].at("attrs");
        if (i) out += ',';
        out += R"({"op":)" + json::quote(v.op) + R"(,"name":)" + json::quote(v.name) +
               R"(,"inputs":)" + ids(v.inputs) + R"(,"shape":)" + ids(v.shape) +
               R"(,"dtype":")" + (v.integer ? "i64" : "f32") + R"(","attrs":{)";
        for (size_t a = 0; a < attrs.keys.size(); ++a) {
            const auto& key = attrs.keys[a];
            if (a) out += ',';
            out += json::quote(key) + ':';
            if (key == "body" || key == "then" || key == "else") {
                auto region = key == "else" ? *v.otherwise : *v.body;
                out += emit(attrs.values[a], region, lower, false);
            } else out += attribute(attrs.values[a]);
        }
        out += "}}";
    }
    out += R"(],"outputs":)" + ports(graph.outputs) + R"(,"state":)" + ports(graph.updates);
    out += R"(,"schedule":{"last_use":)" + array(graph.values, [](const auto& v) { return std::to_string(v.last_use); });
    out += R"(,"groups":)" + array(graph.values, [](const auto& v) { return std::to_string(v.group); });
    out += R"(,"kernels":)" + array(graph.values, [](const auto& v) {
        return json::quote(v.view ? "view" : v.glu ? "glu" : v.op);
    }) + '}';
    out += R"(,"reverse":{"last_use":)" + ids(graph.reverse.last_use);
    out += R"(,"steps":)" + array(graph.reverse.steps, [](const Adjoint& step) {
        return R"({"op":)" + json::quote(step.op) + R"(,"id":)" + std::to_string(step.id) +
               R"(,"targets":)" + ids(step.targets) + R"(,"reads":)" + ids(step.reads) + '}';
    }) + '}';
    if (const auto& decoder = graph.transformer; top && decoder && can_bind_decoder(graph, *decoder)) {
        out += R"(,"transformer":{"ports":)" + ports(decoder->ports);
        out += R"(,"layers":)" + array(decoder->layers, [](const auto& layer) { return ports(layer.ports); }) + '}';
    }
    return out + '}';
}

}  // namespace

std::string emit_program(const json::Value& root, ProgramIR graph, const Lowering& lower) {
    auto result = emit(root, graph, lower, true);
    verify_program(json::parse(result));
    return result;
}

}  // namespace tfi::detail

std::string tfi::lower_program(const std::string& text) {
    const auto root = json::parse(text);
    return detail::emit_program(root, detail::bind_ir(root));
}
