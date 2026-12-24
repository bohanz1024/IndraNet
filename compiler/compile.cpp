// Build a portable program using the checkpoint's schema. No tensor data is needed.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include "lowering.h"
#include "model/loading.h"

namespace {

// Keep the verified logical graph intact, including symbolic dimensions and
// all the mathematical attributes. Only schedules change during compilation.
llvm::json::Value portable(const tfi::json::Value& value) {
    if (value.is_bool()) return value.boolean;
    if (value.is_string()) return value.string;
    if (value.is_number()) return value.number;
    if (value.is_array()) {
        llvm::json::Array items;
        for (const auto& item : value.array) items.push_back(portable(item));
        return items;
    }
    llvm::json::Object object;
    for (size_t i = 0; i < value.keys.size(); ++i) object[value.keys[i]] = portable(value.values[i]);
    return object;
}

void schedule(llvm::json::Object& out, const tfi::detail::GraphProgram& graph, bool dump) {
    llvm::json::Array groups, last, kernels;
    const auto choices = tfi::compiler::lower(graph, dump);
    auto& values = *out.getArray("values");
    for (size_t i = 0; i < choices.size(); ++i) {
        const auto& v = graph.values[i];
        if (v.body) {
            auto& attrs = *values[i].getAsObject()->getObject("attrs");
            schedule(*attrs.getObject(v.otherwise ? "then" : "body"), *v.body, dump);
            if (v.otherwise) schedule(*attrs.getObject("else"), *v.otherwise, dump);
        }
        groups.push_back(choices[i].group);
        last.push_back(choices[i].last_use);
        kernels.push_back(choices[i].kernel);
    }
    out["schedule"] = llvm::json::Object{{"last_use", std::move(last)}, {"groups", std::move(groups)},
                                         {"kernels", std::move(kernels)}};
}

std::string compile(const std::string& path, const std::string& source, bool dump) {
    const auto schema = tfi::detail::inspect_checkpoint(path);
    std::string text;
    if (!source.empty()) {
        std::ifstream file(source);
        if (!file) throw std::runtime_error("cannot open graph " + source);
        text.assign(std::istreambuf_iterator<char>(file), {});
        const auto root = tfi::json::parse(text);
        if (root.at("version").as_number() != 1) {
            const auto graph = tfi::detail::bind_graph(root);
            for (const auto& [key, i] : graph.parameters) {
                const auto w = schema.weights.find(key);
                if (w == schema.weights.end()) throw std::runtime_error("missing parameter " + key);
                if (w->second != graph.values[i].shape) throw std::runtime_error("wrong shape for " + key);
            }
            if (schema.integer_weights || schema.weights.size() != graph.parameters.size())
                throw std::runtime_error("unexpected parameter in graph checkpoint");
            auto output = portable(root);
            schedule(*output.getAsObject(), graph, dump);
            auto result = llvm::formatv("{0}", output).str();
            tfi::detail::verify_graph_program(tfi::json::parse(result));
            return result;
        }
    }
    if (schema.config.empty()) throw std::runtime_error(path + " has no IndraNet model config");
    const auto cfg = tfi::ModelConfig::from_json(schema.config);
    auto program = tfi::detail::decoder_graph(schema, cfg, text);
    tfi::compiler::lower(program, cfg, dump);
    tfi::detail::verify_program(program, cfg, schema.weights.contains("unembed.weight"));
    return tfi::detail::program_json(program);
}

}  // namespace

int main(int argc, char** argv) {
    std::string source, output;
    bool dump = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--dump-mlir" && !dump) dump = true;
        else if (arg == "--graph" && source.empty() && i + 1 < argc) source = argv[++i];
        else if (arg == "-o" && output.empty() && i + 1 < argc) output = argv[++i];
        else {
            output.clear();
            break;
        }
    }
    if (output.empty()) {
        std::cerr << "usage: tfi_compile MODEL.safetensors [--graph MODEL.json] -o MODEL.tfi [--dump-mlir]\n";
        return 2;
    }
    try {
        if (std::filesystem::exists(output) && (std::filesystem::equivalent(argv[1], output) ||
                                                (!source.empty() && std::filesystem::equivalent(source, output))))
            throw std::runtime_error("output would overwrite an input");
        const auto text = compile(argv[1], source, dump);
        auto err = llvm::writeToOutput(output, [&](llvm::raw_ostream& out) {
            out << text << '\n';
            return llvm::Error::success();
        });
        if (err) throw std::runtime_error(llvm::toString(std::move(err)));
    } catch (const std::exception& e) {
        std::cerr << "tfi_compile: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
