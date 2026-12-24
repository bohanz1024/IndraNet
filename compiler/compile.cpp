// Build a portable program using the checkpoint's schema. No tensor data is needed.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include "lowering.h"
#include "model/loading.h"

namespace {

std::string compile(const std::string& path, const std::string& source, bool dump) {
    const auto schema = tfi::detail::inspect_checkpoint(path);
    std::string text = schema.graph;
    if (!source.empty()) {
        std::ifstream file(source);
        if (!file) throw std::runtime_error("cannot open graph " + source);
        text.assign(std::istreambuf_iterator<char>(file), {});
        if (text.empty()) throw std::runtime_error("empty graph " + source);
    }
    if (!text.empty()) {
        const auto root = tfi::json::parse(text);
        if (root.at("version").as_number() != 1) {
            return tfi::detail::emit_program(root, tfi::detail::bind_ir(root, &schema),
                                             [dump](auto& graph) { tfi::compiler::lower(graph, dump); });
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
