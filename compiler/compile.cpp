// Compile MDL or extract a verified program without reading checkpoint tensor values.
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

std::string compile(const std::string& path, const std::string& source, int64_t limit, bool dump) {
    std::map<std::string, Shape> shapes;
    const auto header = path.empty() ? SafeTensors{} : detail::inspect_checkpoint(path, shapes);
    const auto embedded = header.metadata.find("tfi_program");
    const auto config = header.metadata.find("config");
    detail::DecoderProgram program;
    ModelConfig cfg;
    if (embedded != header.metadata.end()) {
        program = detail::parse_program(embedded->second);
        cfg = ModelConfig::from_json(program.config);
        detail::verify_program(program, cfg, program.weights.contains("unembed.weight"));
    }
    if (!source.empty()) {
        if (config != header.metadata.end()) cfg = ModelConfig::from_json(config->second);
        std::ifstream file;
        if (source != "-") {
            file.open(source);
            if (!file) throw std::runtime_error("cannot open MDL source " + source);
        }
        std::istream& in = source == "-" ? std::cin : file;
        auto graph = compiler::parse_mdl(json::parse({std::istreambuf_iterator<char>(in), {}}));
        auto decoder = compiler::lower_mdl(std::move(graph), limit ? limit : cfg.max_seq_len, dump);
        if (embedded != header.metadata.end()) decoder.check_layout(program);
        if (config != header.metadata.end() || embedded != header.metadata.end()) decoder.check_config(cfg);
        cfg = ModelConfig::from_json(decoder.config);
        program = std::move(decoder);
    } else if (embedded == header.metadata.end()) {
        throw std::runtime_error("no embedded transformer program. Supply --graph MDL.json");
    }
    if (!path.empty()) {
        if (!header.int_tensors.empty() || shapes.size() != program.weights.size())
            throw std::invalid_argument("transformer parameter count mismatch");
        detail::verify_weights(program, [&](const std::string& key) -> const Shape* {
            auto binding = program.bindings.find(key);
            auto it = shapes.find(binding == program.bindings.end() ? key : binding->second);
            return it == shapes.end() ? nullptr : &it->second;
        });
    }
    // Extraction preserves the verified schedule, even when inspecting MLIR.
    if (!source.empty()) {
        compiler::lower(program, cfg, dump);
        detail::verify_program(program, cfg, program.weights.contains("unembed.weight"));
    } else if (dump) {
        auto inspection = program;
        compiler::lower(inspection, cfg, true);
    }
    return detail::program_json(program);
}

}  // namespace

int main(int argc, char** argv) {
    std::string checkpoint, source, output;
    int64_t limit = 0;
    bool dump = false;
    auto usage = [] {
        std::cerr << "usage: tfi_compile [MODEL.safetensors] [--graph MDL.json] [--max-seq-len N] -o MODEL.tfi "
                     "[--dump-mlir]\n";
        return 2;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--dump-mlir" && !dump) dump = true;
        else if (arg == "--graph" && source.empty() && i + 1 < argc) source = argv[++i];
        else if (arg == "-o" && output.empty() && i + 1 < argc) output = argv[++i];
        else if (arg == "--max-seq-len" && !limit && i + 1 < argc) {
            const std::string_view value(argv[++i]);
            auto [end, ec] = std::from_chars(value.begin(), value.end(), limit);
            if (ec != std::errc{} || end != value.end() || limit < 1) return usage();
        } else if (checkpoint.empty() && !arg.starts_with('-')) checkpoint = arg;
        else return usage();
    }
    if (output.empty() || (source.empty() && (checkpoint.empty() || limit))) return usage();
    try {
        for (const auto& input : {checkpoint, source})
            if (!input.empty() && input != "-" && std::filesystem::exists(output) &&
                std::filesystem::equivalent(input, output))
                throw std::runtime_error("output would overwrite an input");
        const auto text = compile(checkpoint, source, limit, dump);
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
