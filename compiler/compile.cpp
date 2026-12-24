// Compile a decoder definition or a checkpoint header without reading tensor values.
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include "lowering.h"
#include "mdl.h"
#include "model/loading.h"

namespace {

using namespace tfi;

// Exporters know the shapes before writing a potentially multi-GB file.
// Run the same MLIR pipeline and weight checks used for checkpoint headers.
detail::CheckpointSchema read_schema(std::istream& in) {
    const auto root = json::parse({std::istreambuf_iterator<char>(in), {}});
    detail::CheckpointSchema schema;
    schema.config = root.at("config").as_string();
    const auto& weights = root.at("weights");
    if (!weights.is_object()) throw std::invalid_argument("expected a weight table");
    for (size_t i = 0; i < weights.keys.size(); ++i) {
        const auto& dims = weights.values[i];
        if (!dims.is_array()) throw std::invalid_argument("expected a weight shape");
        Shape shape;
        for (const auto& d : dims.array) shape.push_back(d.as_int());
        if (!schema.weights.emplace(weights.keys[i], std::move(shape)).second)
            throw std::invalid_argument("duplicate weight " + weights.keys[i]);
    }
    return schema;
}

std::string compile(const std::string& path, const std::string& source, int64_t limit, bool dump, bool from_stdin) {
    detail::CheckpointSchema schema;
    if (from_stdin) schema = read_schema(std::cin);
    else if (!path.empty()) schema = detail::inspect_checkpoint(path);
    detail::DecoderProgram program;
    ModelConfig cfg;
    if (!schema.program.empty()) {
        program = detail::parse_program(schema.program);
        cfg = ModelConfig::from_json(program.config);
        detail::verify_program(program, cfg, program.weights.contains("unembed.weight"));
    } else if (!schema.config.empty()) {
        cfg = ModelConfig::from_json(schema.config);
    }
    if (!source.empty()) {
        std::ifstream file(source);
        if (!file) throw std::runtime_error("cannot open MDL source " + source);
        auto graph = compiler::parse_mdl(json::parse({std::istreambuf_iterator<char>(file), {}}));
        auto decoder = compiler::lower_mdl(std::move(graph), limit ? limit : cfg.max_seq_len, dump);
        if (!schema.program.empty()) decoder.check_layout(program);
        if (!schema.config.empty() || !schema.program.empty()) decoder.check_config(cfg);
        cfg = ModelConfig::from_json(decoder.config);
        program = std::move(decoder);
    } else if (schema.program.empty()) {
        if (schema.config.empty()) throw std::runtime_error("expected a decoder checkpoint or --graph MDL.json");
        program = detail::decoder_graph(cfg, schema.weights.contains("unembed.weight"));
        program.config = schema.config;
    }
    if (from_stdin || !path.empty()) {
        if ((from_stdin || !source.empty()) &&
            (schema.integer_weights || schema.weights.size() != program.weights.size()))
            throw std::invalid_argument("transformer parameter count mismatch");
        detail::verify_weights(program, [&](const std::string& key) -> const Shape* {
            auto binding = program.bindings.find(key);
            auto it = schema.weights.find(binding == program.bindings.end() ? key : binding->second);
            return it == schema.weights.end() ? nullptr : &it->second;
        });
    }
    // A compiled checkpoint is already reusable. Preserve its exact schedule
    // unless the caller supplied a new definition or requested the MLIR dump.
    if (schema.program.empty() || !source.empty() || dump) {
        compiler::lower(program, cfg, dump);
        detail::verify_program(program, cfg, program.weights.contains("unembed.weight"));
    }
    return detail::program_json(program);
}

}  // namespace

int main(int argc, char** argv) {
    std::string checkpoint, source, output;
    int64_t limit = 0;
    bool dump = false, from_stdin = false;
    auto usage = [] {
        std::cerr
            << "usage: tfi_compile [MODEL.safetensors | --schema] [--graph MDL.json] [--max-seq-len N] -o MODEL.tfi "
               "[--dump-mlir]\n";
        return 2;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--dump-mlir" && !dump) dump = true;
        else if (arg == "--schema" && !from_stdin) from_stdin = true;
        else if (arg == "--graph" && source.empty() && i + 1 < argc) source = argv[++i];
        else if (arg == "-o" && output.empty() && i + 1 < argc) output = argv[++i];
        else if (arg == "--max-seq-len" && !limit && i + 1 < argc) {
            const std::string_view value(argv[++i]);
            auto [end, ec] = std::from_chars(value.begin(), value.end(), limit);
            if (ec != std::errc{} || end != value.end() || limit < 1) return usage();
        } else if (checkpoint.empty() && !arg.starts_with('-')) checkpoint = arg;
        else return usage();
    }
    if (output.empty() || (from_stdin && (!checkpoint.empty() || !source.empty())) ||
        (source.empty() && ((!from_stdin && checkpoint.empty()) || limit)))
        return usage();
    try {
        for (const auto& input : {checkpoint, source})
            if (!input.empty() && std::filesystem::exists(output) && std::filesystem::equivalent(input, output))
                throw std::runtime_error("output would overwrite an input");
        const auto text = compile(checkpoint, source, limit, dump, from_stdin);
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
