// Build a portable program using the checkpoint's schema. No tensor data is needed.
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include "model/transformer/program.h"
#include "tfi/safetensors.h"

namespace tfi::compiler {
void lower(detail::Program& program, const ModelConfig& config, bool dump);
}

namespace {

std::string compile(const std::string& path, bool dump) {
    std::map<std::string, tfi::Shape> weights;
    const auto header = tfi::load_safetensors(path, {}, [&](const std::string& key, const tfi::RawTensor& raw) {
        if (!weights.emplace(key, raw.shape).second) throw std::runtime_error("duplicate weight " + key);
        return true;
    });
    const auto it = header.metadata.find("config");
    if (it == header.metadata.end()) throw std::runtime_error(path + " has no IndraNet model config");
    const auto cfg = tfi::ModelConfig::from_json(it->second);
    const bool unembed = weights.contains("unembed.weight");
    auto program = tfi::detail::build_program(cfg, unembed);
    program.config = it->second;
    tfi::detail::verify_weights(program, [&](const std::string& key) {
        const auto w = weights.find(key);
        return w == weights.end() ? nullptr : &w->second;
    });
    tfi::compiler::lower(program, cfg, dump);
    tfi::detail::verify_program(program, cfg, unembed);
    return tfi::detail::program_json(program);
}

}  // namespace

int main(int argc, char** argv) {
    const bool dump = argc == 5 && std::string_view(argv[4]) == "--dump-mlir";
    if ((argc != 4 && !dump) || std::string_view(argv[2]) != "-o") {
        std::cerr << "usage: tfi_compile MODEL.safetensors -o MODEL.tfi [--dump-mlir]\n";
        return 2;
    }
    try {
        if (std::filesystem::exists(argv[3]) && std::filesystem::equivalent(argv[1], argv[3]))
            throw std::runtime_error("output would overwrite input checkpoint");
        const auto text = compile(argv[1], dump);
        auto err = llvm::writeToOutput(argv[3], [&](llvm::raw_ostream& out) {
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
