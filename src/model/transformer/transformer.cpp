#include "tfi/transformer.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <mutex>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "backend/backend.h"
#include "model/loading.h"
#include "model/program/program.h"
#include "model/transformer/binding.h"
#include "model/transformer/execution.h"
#include "model/transformer/ops.h"
#include "model/transformer/placement.h"
#include "model/transformer/tensor_ops.h"
#include "support/half.h"
#include "support/parallel.h"
#include "support/settings.h"
#include "support/vmath.h"
#include "tfi/device.h"
#include "tfi/safetensors.h"

namespace tfi {

using detail::hook;
using detail::layer_prefix;
using namespace detail::names;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kSqrtHalf = std::numbers::sqrt2 / 2;  // exact: halving a double doesn't round

}  // namespace

namespace detail {

void activate_(Tensor& t, const std::string& act, const Tensor* up) {
    auto apply = [&](auto fn) {
        if (up) {
            if (up->shape != t.shape || up->numel() != t.numel())
                throw std::invalid_argument("GLU: gate and up projections must have the same shape");
            for (int64_t i = 0; i < t.numel(); ++i) t.data[i] = fn(t.data[i]) * up->data[i];
        } else {
            for (float& v : t.data) v = fn(v);
        }
    };
    if (act == "relu") {
        apply([](float v) { return v > 0 ? v : 0.f; });
    } else if (act == "gelu") {
        apply([](float v) { return 0.5f * v * (1.f + vm::erf(v * float(kSqrtHalf))); });
    } else if (act == "gelu_tanh") {
        const float k = std::sqrt(2.f / float(kPi));
        apply([k](float v) { return 0.5f * v * (1.f + vm::tanh(k * (v + 0.044715f * v * v * v))); });
    } else if (act == "silu") {
        apply([](float v) { return v / (1.f + vm::exp(-v)); });
    } else if (act == "sigmoid") {
        apply([](float v) { return 1.f / (1.f + vm::exp(-v)); });
    } else if (act == "tanh") {
        apply([](float v) { return vm::tanh(v); });
    } else if (act == "relu2") {
        apply([](float v) { return v > 0 ? v * v : 0.f; });
    } else {
        throw std::runtime_error("unsupported activation " + act);
    }
}

void activation_grad_(Tensor& t, const std::string& act) {
    if (act == "relu") {
        for (float& v : t.data) v = v > 0 ? 1.f : 0.f;
    } else if (act == "gelu") {  // Phi(x) + x phi(x)
        const float inv_sqrt_2pi = static_cast<float>(1.0 / std::sqrt(2.0 * kPi));
        for (float& v : t.data)
            v = 0.5f * (1.f + vm::erf(v * float(kSqrtHalf))) + v * inv_sqrt_2pi * vm::exp(-0.5f * v * v);
    } else if (act == "gelu_tanh") {
        const float k = std::sqrt(2.f / float(kPi));
        for (float& v : t.data) {
            const float th = vm::tanh(k * (v + 0.044715f * v * v * v));
            v = 0.5f * (1.f + th) + 0.5f * v * (1.f - th * th) * k * (1.f + 3.f * 0.044715f * v * v);
        }
    } else if (act == "silu") {
        for (float& v : t.data) {
            const float s = 1.f / (1.f + vm::exp(-v));
            v = s * (1.f + v * (1.f - s));
        }
    } else if (act == "sigmoid") {
        for (float& v : t.data) {
            const float s = 1.f / (1.f + vm::exp(-v));
            v = s * (1.f - s);
        }
    } else if (act == "tanh") {
        for (float& v : t.data) {
            const float th = vm::tanh(v);
            v = 1.f - th * th;
        }
    } else if (act == "relu2") {
        for (float& v : t.data) v = v > 0 ? 2.f * v : 0.f;
    } else {
        throw std::runtime_error("unsupported activation " + act);
    }
}

// (T, H*D) -> (H, T, D)
Tensor split_heads(const float* x, int64_t T, int64_t H, int64_t D) {
    Tensor out({H, T, D});
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < H; ++h)
            std::copy(x + (t * H + h) * D, x + (t * H + h + 1) * D, out.ptr() + (h * T + t) * D);
    return out;
}

Tensor split_heads(const Tensor& x, int64_t H, int64_t D) {
    if (x.dim() != 2 || x.shape[1] != H * D)
        throw std::invalid_argument(std::format("split_heads: expected (T, {}), got {}", H * D, shape_str(x.shape)));
    return split_heads(x.ptr(), x.shape[0], H, D);
}

Tensor merge_heads(const Tensor& x) {
    const int64_t H = x.shape[0], T = x.shape[1], D = x.shape[2];
    Tensor out({T, H * D});
    for (int64_t h = 0; h < H; ++h)
        for (int64_t t = 0; t < T; ++t)
            std::copy(x.ptr() + (h * T + t) * D, x.ptr() + (h * T + t + 1) * D, out.ptr() + t * H * D + h * D);
    return out;
}

RopeTable rope_table(const ModelConfig& c) {
    RopeTable t;
    t.rot = static_cast<int64_t>(c.head_dim() * c.rope_fraction);
    t.rot -= t.rot % 2;
    if (t.rot == 0) throw std::runtime_error("rope_fraction * head_dim leaves no dimensions to rotate");
    const int64_t half = t.rot / 2;
    const float rot = static_cast<float>(t.rot), theta = static_cast<float>(c.rope_theta);
    t.inv_freq.resize(half);
    for (int64_t i = 0; i < half; ++i) t.inv_freq[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / rot);
    if (!c.rope_scaling) return t;
    // Hugging Face transformers' formulas (modeling_rope_utils), in float32 as there; the same as
    // indranet.layers.positional.rope_frequencies.
    const RopeScaling& s = *c.rope_scaling;
    const double orig = static_cast<double>(s.original_max_position_embeddings);
    const float factor = s.factor ? static_cast<float>(*s.factor) : 0.f;
    std::vector<float>& inv = t.inv_freq;
    if (s.type == "linear") {
        for (float& f : inv) f /= factor;
    } else if (s.type == "dynamic") {
        t.max_len = s.original_max_position_embeddings;
    } else if (s.type == "llama3") {
        const float lo = static_cast<float>(s.low_freq_factor), hi = static_cast<float>(s.high_freq_factor);
        const float low_wavelen = static_cast<float>(orig / s.low_freq_factor),
                    high_wavelen = static_cast<float>(orig / s.high_freq_factor);
        for (float& f : inv) {
            const float wavelen = 2.f * static_cast<float>(kPi) / f;
            const float scaled = wavelen > low_wavelen ? f / factor : f;
            if (!(wavelen < high_wavelen) && !(wavelen > low_wavelen)) {  // medium: smoothed between the two
                const float smooth = (static_cast<float>(orig) / wavelen - lo) / (hi - lo);
                f = (1.f - smooth) * scaled / factor + smooth * scaled;
            } else {
                f = scaled;
            }
        }
    } else if (s.type == "yarn") {
        auto mscale = [](double scale, double m) { return scale <= 1 ? 1.0 : 0.1 * m * std::log(scale) + 1.0; };
        double attn;
        if (s.attention_factor) attn = *s.attention_factor;
        else if (s.mscale && *s.mscale && s.mscale_all_dim && *s.mscale_all_dim)
            attn = mscale(*s.factor, *s.mscale) / mscale(*s.factor, *s.mscale_all_dim);
        else attn = mscale(*s.factor, 1.0);
        t.factor = static_cast<float>(attn);
        auto correction_dim = [&](double n_rot) {
            return (double(t.rot) * std::log(orig / (n_rot * 2 * kPi))) / (2 * std::log(c.rope_theta));
        };
        double low = correction_dim(s.beta_fast), high = correction_dim(s.beta_slow);
        if (s.truncate) {
            low = std::floor(low);
            high = std::ceil(high);
        }
        low = std::max(low, 0.0);
        high = std::min(high, double(t.rot - 1));
        if (low == high) high += 0.001;
        for (int64_t i = 0; i < half; ++i) {
            const float ramp = std::clamp(
                (static_cast<float>(i) - static_cast<float>(low)) / static_cast<float>(high - low), 0.f, 1.f);
            const float pos_freq = std::pow(theta, static_cast<float>(2 * i) / rot), extrapolation = 1.f - ramp;
            inv[i] = (1.f / (factor * pos_freq)) * (1.f - extrapolation) + (1.f / pos_freq) * extrapolation;
        }
    } else if (s.type == "longrope") {
        if (std::ssize(s.short_factor) != half)
            throw std::runtime_error(
                std::format("rope_scaling 'longrope' has {} short factors, but RoPE rotates {} pairs",
                            s.short_factor.size(), half));
        double attn = 1.0;
        if (s.attention_factor) attn = *s.attention_factor;
        else if (s.factor && *s.factor > 1.0) attn = std::sqrt(1 + std::log(*s.factor) / std::log(orig));
        t.factor = static_cast<float>(attn);
        for (int64_t i = 0; i < half; ++i)
            inv[i] = 1.f / (static_cast<float>(s.short_factor[i]) * std::pow(theta, static_cast<float>(2 * i) / rot));
        t.max_len = s.original_max_position_embeddings;
    }
    return t;
}

void check_rope_length(const ModelConfig& c, const RopeTable& t, int64_t n_positions) {
    if (t.max_len && n_positions > t.max_len)
        throw std::runtime_error(
            std::format("RoPE scaling '{}' is implemented for sequences of up to original_max_position_embeddings={} "
                        "tokens; this one has {}, where its frequencies change",
                        c.rope_scaling->type, t.max_len, n_positions));
}

void apply_rope_(Tensor& x, const ModelConfig& c, bool inverse, const std::vector<int64_t>* positions, int64_t pairs) {
    const int64_t H = x.shape[0], T = x.shape[1], D = x.shape[2];
    const RopeTable table = rope_table(c);
    const int64_t rot = table.rot, half = rot / 2;
    if (pairs < 0 || pairs > half) throw std::invalid_argument("invalid number of rotary pairs");
    if (!pairs) pairs = half;
    if (rot > D) throw std::runtime_error("RoPE rotates more values than a head has");
    const std::vector<float>& inv_freq = table.inv_freq;
    if (T == 0) return;
    // Share angles across repeated positions in dense batches. With widely separated
    // prefixes use one angle row per input row instead of filling the gaps.
    int64_t lo = 0, hi = T - 1;
    if (positions) {
        lo = hi = (*positions)[0];
        for (int64_t p : *positions) {
            lo = std::min(lo, p);
            hi = std::max(hi, p);
        }
    }
    check_rope_length(c, table, hi + 1);
    const bool by_row = hi - lo + 1 > T;
    const int64_t n_pos = by_row ? T : hi - lo + 1;
    std::vector<float> cs(n_pos * pairs), sn(n_pos * pairs);
    for (int64_t t = 0; t < n_pos; ++t)
        for (int64_t i = 0; i < pairs; ++i) {
            const float a = static_cast<float>(by_row ? (*positions)[t] : lo + t) * inv_freq[i];
            float co = std::cos(a), si = std::sin(a);
            if (table.factor != 1.f) {
                co *= table.factor;
                si *= table.factor;
            }
            cs[t * pairs + i] = co;
            sn[t * pairs + i] = inverse ? -si : si;
        }
    for (int64_t t = 0; t < T; ++t) {
        const int64_t pt = by_row ? t : (positions ? (*positions)[t] : t) - lo;
        for (int64_t i = 0; i < pairs; ++i) {
            const float c_ = cs[pt * pairs + i], s_ = sn[pt * pairs + i];
            for (int64_t h = 0; h < H; ++h) {
                float* v = x.ptr() + (h * T + t) * D;
                const float x1 = v[i], x2 = v[i + half];
                v[i] = x1 * c_ - x2 * s_;
                v[i + half] = x2 * c_ + x1 * s_;
            }
        }
    }
}

std::vector<float> alibi_slopes(int64_t n) {
    auto pow2 = [](int64_t m) {
        std::vector<double> s(m);
        const double start = std::pow(2.0, -8.0 / double(m));
        for (int64_t i = 0; i < m; ++i) s[i] = std::pow(start, double(i + 1));
        return s;
    };
    std::vector<double> s;
    const double lg = std::log2(double(n));
    if (lg == std::floor(lg)) s = pow2(n);
    else {
        const int64_t closest = int64_t(1) << int64_t(std::floor(lg));
        s = pow2(closest);
        const std::vector<double> extra = pow2(2 * closest);
        for (int64_t i = 0; i < n - closest; ++i) s.push_back(extra[2 * i]);
    }
    return std::vector<float>(s.begin(), s.end());
}

}  // namespace detail

using detail::activate_;
using detail::alibi_slopes;
using detail::apply_rope_;
using detail::split_heads;

// --- model -----------------------------------------------------------------------

TransformerModel detail::DecoderProgram::bind(ModelConfig cfg, std::map<std::string, Weight> tensors,
                                              WeightFormat format) const {
    if (!bindings.empty()) {
        std::map<std::string, Weight> bound;
        for (const auto& [role, name] : bindings) {
            auto it = tensors.find(name);
            if (it == tensors.end()) throw std::invalid_argument("missing transformer parameter " + name);
            bound.emplace(role, std::move(it->second));
            tensors.erase(it);
        }
        if (!tensors.empty()) throw std::invalid_argument("unexpected transformer parameter");
        tensors = std::move(bound);
    }
    return TransformerModel(*this, std::move(cfg), std::move(tensors), format);
}

TransformerModel TransformerModel::load(const std::string& path, WeightFormat format) {
    return load_weights(path, {}, format);
}

TransformerModel TransformerModel::load_program(const std::string& path, const std::string& program,
                                                WeightFormat format) {
    if (program.empty()) throw std::invalid_argument("expected a compiled program path");
    return load_weights(path, program, format);
}

TransformerModel TransformerModel::load_weights(const std::string& path, const std::string& file, WeightFormat format) {
    std::map<std::string, Weight> weights;
    SafeTensors st = detail::load_weights(path, format, weights);
    const auto embedded = st.metadata.find("tfi_program");
    detail::DecoderProgram program;
    if (file.empty() && embedded != st.metadata.end()) {
        program = detail::parse_program(embedded->second);
    } else {
        const auto source = file.empty() ? std::filesystem::path(path).replace_extension(".tfi").string() : file;
        std::ifstream in(source, std::ios::binary);
        if (!in) {
            if (!file.empty()) throw std::runtime_error("cannot open " + source);
            throw std::runtime_error("missing compiled transformer program for " + path + ". Supply " + source +
                                     " or compile with tfi_compile " + path + " --graph MODEL.json -o " + source);
        }
        program = detail::parse_program(std::string(std::istreambuf_iterator<char>(in), {}));
        if (embedded != st.metadata.end()) {
            const auto original = detail::parse_program(embedded->second);
            program.check_layout(original);
            program.check_config(ModelConfig::from_json(original.config));
        } else if (const auto it = st.metadata.find("config"); it != st.metadata.end()) {
            program.check_config(ModelConfig::from_json(it->second));
        }
    }
    if (!program.bindings.empty() && !st.int_tensors.empty())
        throw std::invalid_argument("unexpected transformer parameter");
    auto m = program.bind(ModelConfig::from_json(program.config), std::move(weights), format);
    auto v = st.metadata.find("vocab");
    if (v != st.metadata.end()) {
        std::vector<std::string> vocab;
        for (const auto& s : json::parse(v->second).array) vocab.push_back(s.as_string());
        m.set_vocab(std::move(vocab));
    }
    if (auto tk = st.metadata.find("tokenizer"); tk != st.metadata.end()) m.set_tokenizer_json(std::move(tk->second));
    // A converted model's end-of-text tokens: eos_token_id of its Hugging Face config, an id or a list.
    if (auto hf = st.metadata.find("hf_config"); hf != st.metadata.end()) {
        const json::Value cfg = json::parse(hf->second);
        std::vector<int64_t> eos;
        if (const json::Value* e = cfg.find("eos_token_id")) {
            if (e->is_array())
                for (const json::Value& x : e->array) eos.push_back(x.as_int());
            else if (!e->is_null()) eos.push_back(e->as_int());
        }
        std::erase_if(eos, [&](int64_t id) { return id < 0 || id >= m.cfg().vocab_size; });
        m.set_eos_tokens(std::move(eos));
    }
    return m;
}

namespace detail {
struct TokenizerSlot {
    std::string json;
    std::once_flag once;
    std::unique_ptr<Tokenizer> tokenizer;
};
}  // namespace detail

bool TransformerModel::has_tokenizer() const { return tokenizer_ != nullptr; }

void TransformerModel::set_tokenizer_json(std::string tokenizer_json) {
    tokenizer_ = std::make_shared<detail::TokenizerSlot>();
    tokenizer_->json = std::move(tokenizer_json);
}

const Tokenizer& TransformerModel::tokenizer() const {
    if (!tokenizer_) throw std::runtime_error("this model file has no tokenizer");
    detail::TokenizerSlot& slot = *tokenizer_;
    std::call_once(slot.once, [&] {  // an exception leaves it unparsed, to throw again next time
        slot.tokenizer = std::make_unique<Tokenizer>(Tokenizer::from_json(slot.json));
        slot.json.clear();
        slot.json.shrink_to_fit();
    });
    return *slot.tokenizer;
}

void TransformerModel::set_vocab(std::vector<std::string> vocab) {
    if (!vocab.empty() && std::ssize(vocab) != cfg_.vocab_size)
        throw std::runtime_error(std::format("vocabulary has {} entries, model has {}", vocab.size(), cfg_.vocab_size));
    vocab_ = std::move(vocab);
}

std::string TransformerModel::token_str(int64_t id) const {
    if (id >= 0 && id < std::ssize(vocab_)) return vocab_[id];
    return std::to_string(id);
}

std::string TransformerModel::decode(const Tokens& ids, bool skip_special_tokens) const {
    if (tokenizer_) return tokenizer().decode(ids, skip_special_tokens);
    if (vocab_.empty())
        throw std::runtime_error("this model file has no vocabulary or tokenizer to decode tokens with");
    std::string out;
    for (int64_t id : ids) {
        if (id < 0 || id >= std::ssize(vocab_))
            throw std::out_of_range(std::format("token {} is outside the vocabulary", id));
        out += vocab_[id];
    }
    return out;
}

void TransformerModel::set_eos_tokens(std::vector<int64_t> ids) {
    for (int64_t id : ids)
        if (id < 0 || id >= cfg_.vocab_size)
            throw std::out_of_range(std::format("eos token {} is outside the vocabulary", id));
    eos_ = std::move(ids);
}

Tokens TransformerModel::tokenize(const std::string& text, bool add_special_tokens) const {
    if (tokenizer_) return tokenizer().encode(text, add_special_tokens);
    if (vocab_.empty()) throw std::runtime_error("this model file has no vocabulary; pass token ids instead");
    return tokenize_longest_match(vocab_, text);
}

std::vector<int64_t> tokenize_longest_match(const std::vector<std::string>& vocab, const std::string& text) {
    Tokens out;
    size_t i = 0;
    while (i < text.size()) {
        int64_t best = -1;
        size_t best_len = 0;
        for (size_t id = 0; id < vocab.size(); ++id) {
            const std::string& tok = vocab[id];
            if (tok.size() > best_len && text.compare(i, tok.size(), tok) == 0) {
                best = static_cast<int64_t>(id);
                best_len = tok.size();
            }
        }
        if (best < 0)
            throw std::runtime_error(
                std::format("no token matches the text at offset {}: '{}'", i, text.substr(i, 10)));
        out.push_back(best);
        i += best_len;
    }
    return out;
}

const Weight* TransformerModel::weight_or_null(const std::string& name) const {
    auto it = w_.find(name);
    return it == w_.end() ? nullptr : &it->second;
}

const Weight& TransformerModel::weight(const std::string& name) const {
    const Weight* t = weight_or_null(name);
    if (!t) throw std::runtime_error(std::format("model file is missing tensor '{}'", name));
    return *t;
}

const Weight& TransformerModel::unembed() const { return weight(program_->unembedding); }

int64_t TransformerModel::max_heads() const {
    int64_t h = 0;
    for (const auto& b : program_->blocks) h = std::max(h, b.heads);
    return h;
}

int64_t TransformerModel::num_parameters() const {
    int64_t n = 0;
    for (const auto& [name, w] : w_) n += w.numel();
    return n;
}

int64_t TransformerModel::weight_bytes() const {
    int64_t n = 0;
    for (const auto& [name, w] : w_) n += w.bytes();
    return n;
}

std::vector<std::string> TransformerModel::fp32_weights() const {
    std::vector<std::string> out;
    if (format_ == WeightFormat::fp16)
        for (const auto& [name, w] : w_)
            if (w.dim() == 2 && !w.is_fp16()) out.push_back(name);
    return out;
}

std::vector<std::string> TransformerModel::hook_names() const { return program_->hooks; }

const ModelConfig& TransformerModel::layer_cfg(int64_t layer) const { return program_->blocks.at(layer).config; }

const std::string& TransformerModel::hook_name(int64_t layer, int point) const {
    return program_->blocks[layer].hooks[point];
}

const std::string& TransformerModel::param_name(int64_t layer, int param, bool bias) const {
    return program_->blocks[layer].parameters[param * 2 + (bias ? 1 : 0)];
}

Tensor TransformerModel::norm(const std::string& prefix, const ModelConfig& c, const Tensor& x) const {
    if (!c.has_norm()) return x;
    return norm_named(prefix + ".weight", prefix + ".bias", c, x);
}

Tensor TransformerModel::norm_named(const std::string& weight_name, const std::string& bias_name, const ModelConfig& c,
                         const Tensor& x) const {
    if (!c.has_norm()) return x;
    const Tensor& w = weight(weight_name).f32();
    const Weight* b = weight_or_null(bias_name);
    if (w.numel() != x.size(-1)) throw std::runtime_error(weight_name + " does not match the normalized size");
    return detail::normalize(x, w, b ? &b->f32() : nullptr, c.layernorm(), static_cast<float>(c.norm_eps));
}

Tensor detail::normalize(const Tensor& x, const Tensor& w, const Tensor* b, bool layernorm, float eps) {
    const int64_t d = x.size(-1), n = x.numel() / d;
    Tensor y(x.shape);
    const float* wp = w.ptr();
    const float* bp = layernorm && b ? b->ptr() : nullptr;  // rmsnorm has no bias
    for (int64_t r = 0; r < n; ++r) {
        const std::span<const float> xi = x.row_view(r);
        float* yi = y.ptr() + r * d;
        // Two passes (mean, then squared deviations), each summed in 8 lanes (see vmath.h).
        const float mean = layernorm ? vm::sum(xi) / static_cast<float>(d) : 0.f;
        const float inv = 1.0f / std::sqrt(vm::sum_sq_dev(xi, mean) / static_cast<float>(d) + eps);
        if (bp)
            for (int64_t j = 0; j < d; ++j) yi[j] = (xi[j] - mean) * inv * wp[j] + bp[j];
        else
            for (int64_t j = 0; j < d; ++j) yi[j] = (xi[j] - mean) * inv * wp[j];
    }
    return y;
}

Tensor TransformerModel::positional_embedding(int64_t start, int64_t T) const {
    std::vector<int64_t> pos(static_cast<size_t>(T));
    for (int64_t t = 0; t < T; ++t) pos[t] = start + t;
    return positional_embedding_at(pos);
}

Tensor TransformerModel::positional_embedding_at(const std::vector<int64_t>& positions) const {
    const int64_t d = cfg_.d_model, T = std::ssize(positions);
    Tensor pe({T, d});
    if (program_->learned) {
        const Weight& P = weight("pos_embed.weight");
        for (int64_t t = 0; t < T; ++t) {
            if (positions[t] < 0 || positions[t] >= cfg_.max_seq_len)
                throw std::runtime_error(
                    std::format("sequence length {} exceeds max_seq_len {}", positions[t] + 1, cfg_.max_seq_len));
            P.read_rows(positions[t], positions[t] + 1, pe.ptr() + t * d);
        }
        return pe;
    }
    // sinusoidal: [sin(pos * f_i), cos(pos * f_i)], f_i = exp(-ln(10000) * i / half), zero-padded if d is odd
    const int64_t half = d / 2;
    for (int64_t i = 0; i < half; ++i) {
        const float f =
            std::exp(static_cast<float>(-std::log(10000.0)) * static_cast<float>(i) / static_cast<float>(half));
        for (int64_t t = 0; t < T; ++t) {
            const float a = static_cast<float>(positions[t]) * f;
            pe.data[t * d + i] = std::sin(a);
            pe.data[t * d + half + i] = std::cos(a);
        }
    }
    return pe;
}

// linear() with the weight named `weight_name` (and the bias `bias_name` if present); on the GPU for large batches.
Tensor detail::project(const TransformerModel& m, const Tensor& x, const std::string& weight_name,
                       const std::string& bias_name, const RowBatch* batch) {
    const Weight& W = m.weight(weight_name);
    const Weight* b = m.weight_or_null(bias_name);
    if (detail::linear_on_gpu(m, batch, x)) return batch->gpu->linear(x, W, b, batch->fp16);
    return linear(x, W, b);
}

using detail::project;
namespace {

// project() for several weights that read the same x; on the GPU they share one submission.
// (weight, bias) names: each pair as project()'s.
std::vector<Tensor> project_many(const TransformerModel& m, const Tensor& x,
                                 std::initializer_list<std::pair<const std::string*, const std::string*>> names,
                                 const detail::RowBatch* batch, bool grouped) {
    if (!grouped) {
        std::vector<Tensor> outputs;
        for (const auto& [w, b] : names) outputs.push_back(project(m, x, *w, *b, batch));
        return outputs;
    }
    std::vector<const Weight*> Ws, bs;
    for (const auto& [w, b] : names) {
        Ws.push_back(&m.weight(*w));
        bs.push_back(m.weight_or_null(*b));
    }
    if (detail::linear_on_gpu(m, batch, x)) return batch->gpu->linear_many(x, Ws, bs, batch->fp16);
    return linear_many(x, Ws, bs);  // few rows: one threaded pass over all the weights
}

// Earlier positions' keys or values of one head for HeadAttention, rows of D: float32, or fp16 bit patterns (a KV
// cache kept in fp16, read as it is).
struct Prefix {
    const float* f = nullptr;
    const uint16_t* h = nullptr;
};
// Head g's rows of a layer's earlier keys or values ((H, T, D)), from row `row` of the head.
Prefix prefix_of(const detail::KVRef* r, int64_t g, int64_t row = 0) {
    if (!r) return {};
    const int64_t at = (g * r->T + row) * r->D;
    return r->h ? Prefix{nullptr, r->h + at} : Prefix{r->f + at, nullptr};
}

// With fp16 earlier keys and values (a KV cache kept in fp16): up to direct_query_rows() query rows (a generated
// token's, a speculative step's) read them straight from the cache, widening 8 at a time in registers, so attention
// reads half the bytes; more rows (a chunk continuing a cache) widen tiles of prefix_tile() positions into a buffer
// that stays in the cache and multiply in the library. The settings cpu.direct_query_rows (16) and cpu.prefix_tile
// (512).
int64_t direct_query_rows() { return detail::knob_int(detail::Knob::direct_query_rows); }
int64_t prefix_tile() { return detail::knob_int(detail::Knob::prefix_tile); }
// ... and the key / value heads go side by side from this many cached keys (of one layer): M5 Pro, 0.9B model,
// 1500 positions: 14.0 ms a token against 15.6 for float32; under it waking the threads costs more than it saves.
// The setting cpu.kv_side_by_side (2^19).
int64_t side_by_side_values() { return detail::knob_int(detail::Knob::kv_side_by_side); }

float* prefix_buffer(int64_t floats) {
    thread_local std::vector<float> buf;
    if (std::ssize(buf) < floats) buf.resize(static_cast<size_t>(floats));
    return buf.data();
}

// probs[r * ld + j] = q_r . k_j for R query rows and the `first` fp16 keys k (rows of D).
template <int R>
void scores_half_rows(const float* q, int64_t first, int64_t D, const uint16_t* k, float* probs, int64_t ld) {
    for (int64_t j = 0; j < first; ++j) {
        const uint16_t* kj = k + j * D;
        float sum[R];
        int64_t d = 0;
#if defined(__aarch64__)
        float32x4_t acc[R][2];
        for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = vdupq_n_f32(0.f);
        for (; d + 8 <= D; d += 8) {
            const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(kj + d));
            const float32x4_t lo = vcvt_f32_f16(vget_low_f16(h)), hi = vcvt_high_f32_f16(h);
            for (int r = 0; r < R; ++r) {
                acc[r][0] = vfmaq_f32(acc[r][0], vld1q_f32(q + r * D + d), lo);
                acc[r][1] = vfmaq_f32(acc[r][1], vld1q_f32(q + r * D + d + 4), hi);
            }
        }
        for (int r = 0; r < R; ++r) sum[r] = vaddvq_f32(vaddq_f32(acc[r][0], acc[r][1]));
#else
        for (int r = 0; r < R; ++r) sum[r] = 0.f;
#endif
        for (; d < D; ++d) {
            const float kv = detail::half_to_float(kj[d]);
            for (int r = 0; r < R; ++r) sum[r] += q[r * D + d] * kv;
        }
        for (int r = 0; r < R; ++r) probs[r * ld + j] = sum[r];
    }
}

// out (R rows, stride ldo) = probs[:, :first] @ v for the `first` fp16 values v (rows of D).
template <int R>
void apply_half_rows(const float* probs, int64_t first, int64_t ld, int64_t D, const uint16_t* v, float* out,
                     int64_t ldo) {
    for (int r = 0; r < R; ++r) std::fill_n(out + r * ldo, D, 0.f);
    for (int64_t j = 0; j < first; ++j) {
        float p[R];
        bool any = false;
        for (int r = 0; r < R; ++r) any |= (p[r] = probs[r * ld + j]) != 0.f;
        if (!any) continue;  // masked for every row (or past the window)
        const uint16_t* vj = v + j * D;
        int64_t d = 0;
#if defined(__aarch64__)
        for (; d + 8 <= D; d += 8) {
            const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(vj + d));
            const float32x4_t lo = vcvt_f32_f16(vget_low_f16(h)), hi = vcvt_high_f32_f16(h);
            for (int r = 0; r < R; ++r) {
                float* o = out + r * ldo + d;
                vst1q_f32(o, vfmaq_n_f32(vld1q_f32(o), lo, p[r]));
                vst1q_f32(o + 4, vfmaq_n_f32(vld1q_f32(o + 4), hi, p[r]));
            }
        }
#endif
        for (; d < D; ++d) {
            const float vv = detail::half_to_float(vj[d]);
            for (int r = 0; r < R; ++r) out[r * ldo + d] += p[r] * vv;
        }
    }
}

using detail::side_by_side;

// R = 1..4 rows at a time over `rows` rows.
template <std::invocable<int64_t, std::integral_constant<int, 1>> F>
void in_row_groups(int64_t rows, F&& f) {
    for (int64_t r = 0; r < rows; r += 4) {
        switch (std::min<int64_t>(4, rows - r)) {
            case 1: f(r, std::integral_constant<int, 1>()); break;
            case 2: f(r, std::integral_constant<int, 2>()); break;
            case 3: f(r, std::integral_constant<int, 3>()); break;
            default: f(r, std::integral_constant<int, 4>()); break;
        }
    }
}

// probs[r * ld + j] = q_r . k_j for the `first` fp16 keys k (rows of D).
void scores_half(const float* q, int64_t rows, int64_t first, int64_t D, const uint16_t* k, float* probs, int64_t ld) {
    if (rows <= direct_query_rows()) {
        in_row_groups(rows, [&](int64_t r, auto n) {
            scores_half_rows<decltype(n)::value>(q + r * D, first, D, k, probs + r * ld, ld);
        });
        return;
    }
    float* wide = prefix_buffer(std::min(first, prefix_tile()) * D);
    for (int64_t j = 0; j < first; j += prefix_tile()) {
        const int64_t n = std::min(prefix_tile(), first - j);
        detail::halves_to_floats(k + j * D, wide, n * D);
        detail::gemm(/*trans_b=*/true, rows, n, D, q, D, wide, D, probs + j, ld);
    }
}

// out (rows, stride ldo) = probs[:, :first] @ v for the `first` fp16 values v (rows of D).
void apply_half(const float* probs, int64_t rows, int64_t first, int64_t ld, int64_t D, const uint16_t* v, float* out,
                int64_t ldo) {
    if (rows <= direct_query_rows()) {
        in_row_groups(rows, [&](int64_t r, auto n) {
            apply_half_rows<decltype(n)::value>(probs + r * ld, first, ld, D, v, out + r * ldo, ldo);
        });
        return;
    }
    float* wide = prefix_buffer(std::min(first, prefix_tile()) * D);
    for (int64_t j = 0; j < first; j += prefix_tile()) {
        const int64_t n = std::min(prefix_tile(), first - j);
        detail::halves_to_floats(v + j * D, wide, n * D);
        detail::gemm(/*trans_b=*/false, rows, D, n, probs + j, ld, wide, D, out, ldo, /*accumulate=*/j > 0);
    }
}

// Attention of n queries at positions first, first+1, ... over keys 0..first+n-1 for one head.
// Keys and values of positions before `first` come from (kp, vp), the rest from (kn, vn), all
// rows of D floats. `probs` (n rows, stride ld >= first + n) receives the attention pattern: each
// row is masked and softmaxed over the keys it may attend to (j <= its position, within the
// window); disallowed entries are exactly 0.
// Query rows per block on the CPU (TransformerModel::attend_into): the setting
// cpu.causal_block_rows (128).

struct HeadAttention {
    int64_t D;
    float scale, cap;  // cap 0 = no softcap
    float slope;       // ALiBi slope, 0 = none
    int64_t window;    // 0 = none

    void pattern(const float* q, int64_t n, int64_t first, Prefix kp, const float* kn, float* probs, int64_t ld) const {
        scores(q, n, first, n, kp, kn, probs, ld);
        for (int64_t r = 0; r < n; ++r) finish(probs + r * ld, first + r, first + n);
    }

    // Raw scores q . k of `rows` query rows (stride D) against keys 0..first-1 (kp) and the n_new keys
    // after them (kn) into probs (stride ld). Rows may be several heads' queries sharing these keys.
    void scores(const float* q, int64_t rows, int64_t first, int64_t n_new, Prefix kp, const float* kn, float* probs,
                int64_t ld) const {
        if (first && kp.h) scores_half(q, rows, first, D, kp.h, probs, ld);
        else if (first) detail::gemm(/*trans_b=*/true, rows, first, D, q, D, kp.f, D, probs, ld);
        detail::gemm(/*trans_b=*/true, rows, n_new, D, q, D, kn, D, probs + first, ld);
    }

    // One row of scores into attention weights for the query at position i, over keys 0..end-1: scaled,
    // softcapped, ALiBi'd (this->slope), masked to j <= i (and the window) and softmaxed; disallowed
    // entries exactly 0.
    void finish(float* rowp, int64_t i, int64_t end) const {
        const int64_t j0 = window ? std::max<int64_t>(0, i - window + 1) : 0;
        float* seg = rowp + j0;
        const int64_t m = i + 1 - j0;
        for (int64_t j = 0; j < m; ++j) seg[j] *= scale;
        if (cap)
            for (int64_t j = 0; j < m; ++j) seg[j] = cap * vm::tanh(seg[j] / cap);
        if (slope != 0.f)
            for (int64_t j = 0; j < m; ++j) seg[j] += -slope * static_cast<float>(i - j0 - j);
        vm::softmax(std::span(seg, m));
        std::fill(rowp, seg, 0.f);
        std::fill(rowp + i + 1, rowp + end, 0.f);
    }

    // out (n rows, stride ldo) = probs @ values.
    void apply(const float* probs, int64_t n, int64_t first, int64_t ld, Prefix vp, const float* vn, float* out,
               int64_t ldo) const {
        apply_rows(probs, n, first, n, ld, vp, vn, out, ldo);
    }

    // apply for `rows` rows of weights over keys 0..first-1 (vp) and the n_new after them (vn).
    void apply_rows(const float* probs, int64_t rows, int64_t first, int64_t n_new, int64_t ld, Prefix vp,
                    const float* vn, float* out, int64_t ldo) const {
        if (first && vp.h) apply_half(probs, rows, first, ld, D, vp.h, out, ldo);
        else if (first) detail::gemm(/*trans_b=*/false, rows, D, first, probs, ld, vp.f, D, out, ldo);
        detail::gemm(/*trans_b=*/false, rows, D, n_new, probs + first, ld, vn, D, out, ldo, /*accumulate=*/first > 0);
    }
};

}  // namespace

// Rows `rows` of a 2-D tensor, in that order.
static Tensor gather_rows(const Tensor& a, const std::vector<int64_t>& rows) {
    const int64_t w = a.shape[1];
    Tensor out({std::ssize(rows), w});
    for (size_t i = 0; i < rows.size(); ++i)
        std::copy_n(a.ptr() + rows[i] * w, w, out.ptr() + static_cast<int64_t>(i) * w);
    return out;
}

Tensor TransformerModel::attention(int64_t layer, const Tensor& x, const Hooks* hooks, const detail::RowBatch* batch,
                        const std::vector<int64_t>* keep) const {
    auto names = [&](int param) { return std::make_pair(&param_name(layer, param), &param_name(layer, param, true)); };
    const auto& b = program_->blocks[layer];
    Tensor z;
    if (b.source == layer) {
        std::vector<Tensor> qkv =
            project_many(*this, x, {names(kParamQ), names(kParamK), names(kParamV)}, batch, b.grouped_qkv);
        z = attend(layer, std::move(qkv[0]), std::move(qkv[1]), std::move(qkv[2]), hooks, batch);
    } else {
        const auto q = project(*this, x, param_name(layer, kParamQ), param_name(layer, kParamQ, true), batch);
        z = Tensor(q.shape);
        attend_into(layer, q.ptr(), nullptr, nullptr, q.shape[0], hooks, batch, z.ptr());
    }
    if (keep) z = gather_rows(z, *keep);
    else if (!b.merge_view) z = Tensor(z);
    return project(*this, z, param_name(layer, kParamO), param_name(layer, kParamO, true), batch);
}

Tensor TransformerModel::attend(int64_t layer, Tensor q2, Tensor k2, Tensor v2, const Hooks* hooks,
                     const detail::RowBatch* batch) const {
    const auto& b = program_->blocks[layer];
    const int64_t T = q2.shape[0], Hd = b.heads * b.width, KVd = b.kv_heads * b.width;
    if (q2.dim() != 2 || q2.shape[1] != Hd || k2.shape != Shape{T, KVd} || v2.shape != Shape{T, KVd})
        throw std::invalid_argument("attend: q, k, v must be (T, H*D), (T, Hkv*D), (T, Hkv*D)");
    Tensor z({T, Hd});
    attend_into(layer, q2.ptr(), k2.ptr(), v2.ptr(), T, hooks, batch, z.ptr());
    return z;
}

// Zeroes the weights masks knock out (detail::masked_keys) of head h's rows r0 .. r0 + n - 1 in probs (n, cols),
// column j being key lo + j.
static void zero_masked(const std::vector<detail::MaskedKeys>& masked, int64_t h, int64_t r0, int64_t n, int64_t lo,
                        float* probs, int64_t cols) {
    for (const detail::MaskedKeys& m : masked) {
        if (m.head != h || m.row < r0 || m.row >= r0 + n) continue;
        const int64_t k0 = std::max(m.k0, lo) - lo, k1 = std::min(m.k1 - lo, cols);
        if (k0 < k1) std::fill(probs + (m.row - r0) * cols + k0, probs + (m.row - r0) * cols + k1, 0.f);
    }
}

// The pattern rows wanted at this hook_pattern (Hooks::add_pattern_rows) for each segment of the pass
// (one, without a batch): the weights of the queries asked for over the segment's keys so far, masks applied, handed
// to their hooks. q (H, T, D) and k (Hkv, T, D) after RoPE and their hooks.
static void pattern_rows(int64_t source, const std::string& name, const ModelConfig& c, const Tensor& q,
                         const Tensor& k, int64_t T, const Hooks* hooks, const detail::RowBatch* batch,
                         const HeadAttention& ha, const std::vector<float>& slopes) {
    const std::vector<Hooks::PatternRowsStep> want = hooks->pattern_rows(name);
    if (want.empty()) return;
    const int64_t H = c.n_heads, D = c.head_dim(), rep = H / c.kv_heads();
    const int64_t S = batch ? std::ssize(batch->start) : 1;
    for (int64_t s = 0; s < S; ++s) {
        const int64_t first = batch ? batch->start[s] : 0, n = batch ? batch->len[s] : T,
                      off = batch ? batch->offset[s] : 0, nk = first + n;
        const detail::KVRef* pk =
            first ? &batch->state.at(s, source).k : nullptr;
        std::optional<std::vector<detail::MaskedKeys>> masked;
        for (const Hooks::PatternRowsStep& w : want) {
            if (w.segment >= 0 && w.segment != s) continue;
            std::vector<int64_t> at;  // the positions asked for that this pass runs
            for (int64_t p : *w.positions)
                if (p >= first && p < nk) at.push_back(p);
            if (!masked) masked = detail::masked_keys(hooks, name, s, first, n, H);
            const int64_t nq = std::ssize(at);
            Tensor P({H, nq, nk});
            side_by_side(H, [&](int64_t h) {
                HeadAttention hh = ha;
                hh.slope = slopes.empty() ? 0.f : slopes[h];
                const int64_t g = h / rep;
                for (int64_t i = 0; i < nq; ++i) {
                    const int64_t r = at[static_cast<size_t>(i)] - first;  // the query's row in the segment
                    float* row = P.ptr() + (h * nq + i) * nk;
                    hh.scores(q.ptr() + (h * T + off + r) * D, 1, first, r + 1, prefix_of(pk, g),
                              k.ptr() + (g * T + off) * D, row, nk);
                    hh.finish(row, first + r, nk);
                    zero_masked(*masked, h, r, 1, 0, row, nk);
                }
            });
            (*w.fn)(name, P);
        }
    }
}

void TransformerModel::attend_into(int64_t layer, const float* q2, const float* k2, const float* v2, int64_t T,
                                   const Hooks* hooks, const detail::RowBatch* batch, float* z_out) const {
    const auto& b = program_->blocks[layer];
    const auto& c = b.config;
    const int64_t H = b.heads, Hkv = b.kv_heads, D = b.width, rep = H / Hkv;
    const bool writer = b.source == layer;
    Tensor local_k, local_v;
    auto* dependencies = batch ? batch->decoder.get() : nullptr;
    if (!writer || b.shared) {
        if (!dependencies) throw std::invalid_argument("shared K/V requires a complete decoder pass");
        if (!writer) dependencies->extend(*this, *batch, b.source);
    }
    auto* shared = (!writer || b.shared) ? &dependencies->shared.at(b.source) : nullptr;
    Tensor& k = shared ? shared->first : local_k;
    Tensor& v = shared ? shared->second : local_v;
    if (batch && batch->whole) batch = nullptr;  // one whole sequence: as a single pass, hook_pattern included

    Tensor q = split_heads(q2, T, H, D);
    if (writer) {
        k = split_heads(k2, T, Hkv, D);
        v = split_heads(v2, T, Hkv, D);
        if (!b.value_norm.empty()) v = detail::normalize(v, b.value_norm, nullptr, false, c.norm_eps);
    }
    if (b.qk_norm) {
        ModelConfig qc = c;
        if (!qc.has_norm()) qc.norm = "rmsnorm";
        q = norm_named(param_name(layer, kParamQNorm), param_name(layer, kParamQNorm, true), qc, q);
        if (writer) k = norm_named(param_name(layer, kParamKNorm), param_name(layer, kParamKNorm, true), qc, k);
    }
    if (b.rotary) {
        std::vector<int64_t> positions;
        if (batch)
            for (size_t s = 0; s < batch->start.size(); ++s)
                for (int64_t r = 0; r < batch->len[s]; ++r) positions.push_back(batch->start[s] + r);
        apply_rope_(q, c, false, batch ? &positions : nullptr, b.pairs);
        if (writer) apply_rope_(k, c, false, batch ? &positions : nullptr, b.pairs);
    }
    hook(hooks, hook_name(layer, kHookQ), q);
    if (writer) {
        hook(hooks, hook_name(layer, kHookK), k);
        hook(hooks, hook_name(layer, kHookV), v);
    }
    // Attention reads T rows of each: a hook that resized one would make it read past the end.
    if (q.shape != Shape{H, T, D} || k.shape != Shape{Hkv, T, D} || v.shape != Shape{Hkv, T, D})
        throw std::runtime_error(layer_prefix(layer) +
                                 "attn.hook_q / hook_k / hook_v: a hook changed the activation's shape");

    const std::vector<float> slopes = c.alibi() ? alibi_slopes(H) : std::vector<float>();
    HeadAttention ha{D, static_cast<float>(c.attn_scale ? *c.attn_scale : 1.0 / std::sqrt(double(D))),
                     c.attn_logit_softcap ? static_cast<float>(*c.attn_logit_softcap) : 0.f, 0.f, b.window};
    // z goes straight to z_out, unless a hook needs it as a tensor first.
    const bool hook_z = hooks && hooks->matches(hook_name(layer, kHookZ));
    Tensor zt = hook_z ? Tensor({T, H, D}) : Tensor();
    float* z = hook_z ? zt.ptr() : z_out;
    const std::string pattern_name = hook_name(layer, kHookPattern);
    // Masks (Intervention::mask) are made here on the weights, unless the pattern goes to a hook (then with it).
    const bool masks = hooks && !hooks->masks(pattern_name).empty();
    if (hooks) pattern_rows(b.source, pattern_name, c, q, k, T, hooks, batch, ha, slopes);
    const bool want = (!batch || batch->cached) && hooks && hooks->matches_unmasked(pattern_name);
    if (!batch && want) {  // the whole pattern, for its hook
        Tensor pattern({H, T, T});
        for (int64_t h = 0; h < H; ++h) {
            ha.slope = slopes.empty() ? 0.f : slopes[h];
            const float* kh = k.ptr() + (h / rep) * T * D;
            ha.pattern(q.ptr() + h * T * D, T, 0, Prefix{}, kh, pattern.ptr() + h * T * T, T);
        }
        hook(hooks, hook_name(layer, kHookPattern), pattern);
        for (int64_t h = 0; h < H; ++h) {
            const float* vh = v.ptr() + (h / rep) * T * D;
            ha.apply(pattern.ptr() + h * T * T, T, 0, T, Prefix{}, vh, z + h * D, H * D);
        }
    } else if (want) {
        // A cached continuation's pattern hook sees every key. Each KV head is
        // shared by rep adjacent query heads, contiguous in q (H, T, D).
        const int64_t first = batch->start.at(0), nk = first + T, GR = rep * T;
        const detail::KVRef* pk = first ? &batch->state.at(0, b.source).k : nullptr;
        const detail::KVRef* pv = first ? &batch->state.at(0, b.source).v : nullptr;
        Tensor pattern({H, T, nk});
        for (int64_t g = 0; g < Hkv; ++g) {
            float* P = pattern.ptr() + g * GR * nk;
            ha.scores(q.ptr() + g * GR * D, GR, first, T, prefix_of(pk, g), k.ptr() + g * T * D, P, nk);
            for (int64_t j = 0; j < rep; ++j) {
                ha.slope = slopes.empty() ? 0.f : slopes[g * rep + j];
                for (int64_t r = 0; r < T; ++r) ha.finish(P + (j * T + r) * nk, first + r, nk);
            }
        }
        hook(hooks, pattern_name, pattern);
        std::vector<float> out(GR * D);
        for (int64_t g = 0; g < Hkv; ++g) {
            ha.apply_rows(pattern.ptr() + g * GR * nk, GR, first, T, nk, prefix_of(pv, g), v.ptr() + g * T * D,
                          out.data(), D);
            for (int64_t j = 0; j < rep; ++j)
                for (int64_t r = 0; r < T; ++r)
                    std::copy_n(out.data() + (j * T + r) * D, D, z + (r * H + g * rep + j) * D);
        }
    } else {
        // Only keys through a block's last query can contribute. Keep its weights,
        // skipping the upper triangle and keys before the first query's window.
        // For cached decode, process a KV head's queries as a group to read its
        // prefix once. One position across the group is the smallest block.
        const int64_t group = batch && batch->cached ? rep : 1;
        const int64_t BQ = std::max<int64_t>(1, detail::knob_int(detail::Knob::causal_block_rows) / group);
        struct Scratch {
            std::vector<float> probs, queries, out;
        };
        Scratch shared;
        for (size_t s = 0; s < (batch ? batch->start.size() : 1); ++s) {
            const int64_t first = batch ? batch->start[s] : 0, len = batch ? batch->len[s] : T;
            const int64_t off = batch ? batch->offset[s] : 0;
            const detail::KVRef* pk = first ? &batch->state.at(s, b.source).k : nullptr;
            const detail::KVRef* pv = first ? &batch->state.at(s, b.source).v : nullptr;
            const std::vector<detail::MaskedKeys> masked =
                masks ? detail::masked_keys(hooks, pattern_name, static_cast<int64_t>(s), first, len, H)
                      : std::vector<detail::MaskedKeys>();
            auto run = [&](int64_t h, Scratch& buf) {
                HeadAttention hh = ha;
                const int64_t g = h / rep, block = std::min(BQ, len);
                const float* kh = k.ptr() + (g * T + off) * D;
                const float* vh = v.ptr() + (g * T + off) * D;
                const int64_t cols = hh.window ? std::min(first + len - block, hh.window - 1) + block : first + len;
                buf.probs.resize(group * block * cols);
                if (group > 1) {
                    buf.out.resize(group * block * D);
                    if (block < len) buf.queries.resize(group * block * D);
                }
                for (int64_t r0 = 0; r0 < len; r0 += BQ) {
                    const int64_t n = std::min(BQ, len - r0), pos = first + r0;
                    const int64_t lo = hh.window ? std::max<int64_t>(0, pos + 1 - hh.window) : 0;
                    // Split [lo, pos+n) at the cached prefix boundary (possibly
                    // fp16). Without a cache use preceding rows as a float prefix.
                    const int64_t split = first ? std::max(lo, first) : pos;
                    const int64_t past = split - lo, fresh = pos + n - split, ld = past + fresh;
                    const Prefix kp = first ? prefix_of(pk, g, std::min(lo, first)) : Prefix{kh + lo * D};
                    const Prefix vp = first ? prefix_of(pv, g, std::min(lo, first)) : Prefix{vh + lo * D};
                    const float* queries = q.ptr() + (h * T + off + r0) * D;
                    if (group > 1 && n < len) {
                        // A short continuation already has all heads contiguous.
                        for (int64_t j = 0; j < group; ++j)
                            std::copy_n(queries + j * T * D, n * D, buf.queries.data() + j * n * D);
                        queries = buf.queries.data();
                    }
                    float* P = buf.probs.data();
                    hh.scores(queries, group * n, past, fresh, kp, kh + (split - first) * D, P, ld);
                    for (int64_t j = 0; j < group; ++j) {
                        hh.slope = slopes.empty() ? 0.f : slopes[h + j];
                        float* head = P + j * n * ld;
                        for (int64_t r = 0; r < n; ++r) hh.finish(head + r * ld, pos + r - lo, ld);
                        if (!masked.empty()) zero_masked(masked, h + j, r0, n, lo, head, ld);
                    }
                    float* dst = z + ((off + r0) * H + h) * D;
                    hh.apply_rows(P, group * n, past, fresh, ld, vp, vh + (split - first) * D,
                                  group == 1 ? dst : buf.out.data(), group == 1 ? H * D : D);
                    if (group > 1)
                        for (int64_t j = 0; j < group; ++j)
                            for (int64_t r = 0; r < n; ++r)
                                std::copy_n(buf.out.data() + (j * n + r) * D, D, dst + (r * H + j) * D);
                }
            };
            // Whole prompts run heads side by side. A long fp16 cache benefits
            // from parallel KV heads because each direct kernel uses one core.
            if (!batch ||
                (batch->cached && pk && pk->h && first * D * Hkv >= side_by_side_values() && masked.empty())) {
                side_by_side(H / group, [&](int64_t i) {
                    Scratch local;
                    run(i * group, local);
                });
            } else {
                for (int64_t h = 0; h < H; h += group) run(h, shared);
            }
        }
    }
    if (hook_z) {
        hook(hooks, hook_name(layer, kHookZ), zt);
        std::copy_n(zt.ptr(), T * H * D, z_out);
    }
}

Tensor TransformerModel::mlp(int64_t layer, const Tensor& x, const Hooks* hooks, const detail::RowBatch* batch) const {
    const auto& b = program_->blocks[layer];
    const auto& act = b.activation;
    Tensor post;
    if (!b.gated) {
        Tensor pre = project(*this, x, param_name(layer, kParamUp), param_name(layer, kParamUp, true), batch);
        hook(hooks, hook_name(layer, kHookPre), pre);
        post = std::move(pre);
        activate_(post, act);
    } else {  // glu, swiglu, geglu: down(act(gate(x)) * up(x))
        auto names = [&](int param) {
            return std::make_pair(&param_name(layer, param), &param_name(layer, param, true));
        };
        std::vector<Tensor> gate_up = project_many(*this, x, {names(kParamGate), names(kParamUp)}, batch, b.grouped_up);
        hook(hooks, hook_name(layer, kHookPre), gate_up[0]);
        hook(hooks, hook_name(layer, kHookUp), gate_up[1]);
        post = std::move(gate_up[0]);
        activate_(post, act, b.glu ? &gate_up[1] : nullptr);
        if (!b.glu) post = mul(post, gate_up[1]);
    }
    hook(hooks, hook_name(layer, kHookPost), post);
    return project(*this, post, param_name(layer, kParamDown), param_name(layer, kParamDown, true), batch);
}

Tensor TransformerModel::block(int64_t layer, Tensor x, const Hooks* hooks, const detail::RowBatch* batch,
                    const std::vector<int64_t>* keep) const {
    using detail::Step;
    const auto& b = program_->blocks[layer];
    std::array<Tensor, detail::BlockProgram::slots> fixed;
    std::vector<Tensor> scratch;
    std::vector<const Tensor*> args;
    Tensor* slots = fixed.data();
    if (!b.tensors.empty()) {
        auto& values = batch->tape ? batch->tape->at(layer) : scratch;
        values.resize(b.tensors.size());
        slots = values.data();
    }
    slots[0] = std::move(x);
    hook(hooks, b.hooks[kHookResidPre], slots[0]);
    if (!b.tensors.empty() && slots[0].shape != Shape{batch->rows(), cfg_.d_model})
        throw std::runtime_error("residual hook changed the input shape");
    for (const auto& step : b.steps) {
        const Tensor& src = slots[step.src];
        Tensor& dst = slots[step.dst];
        switch (step.op) {
            case Step::alias:
            case Step::copy:
                if (step.src != step.dst) dst = src;
                break;
            case Step::normalize:
                dst = norm_named(param_name(layer, step.parameter), param_name(layer, step.parameter, true), b.config,
                                 src);
                break;
            case Step::attention:
                dst = attention(layer, src, hooks, batch, keep);
                if (keep) slots[0] = gather_rows(slots[0], *keep);
                break;
            case Step::mlp: dst = mlp(layer, src, hooks, batch); break;
            case Step::add:
                if (step.src != step.dst) dst = src;
                add_(dst, slots[step.rhs]);
                break;
            case Step::side:
                if (!batch || !batch->decoder) throw std::invalid_argument("missing per-layer decoder inputs");
                batch->decoder->apply(*this, *batch, layer, dst, hooks);
                break;
            case Step::tensor: {
                const auto& v = b.tensors[step.dst];
                const auto& op = v.tensor.op;
                args.clear();
                for (auto i : v.inputs) args.push_back(&slots[i]);
                Shape shape = v.shape;
                for (auto& d : shape) {
                    if (d == -1) d = batch->rows();
                    if (d == -2) d = batch->keys();
                }
                if (op == "attention") {
                    dst = attend(layer, detail::merge_heads(*args[0]), detail::merge_heads(*args[1]),
                                 detail::merge_heads(*args[2]), hooks, batch)
                              .reshape(shape);
                } else if (op == "history_k" || op == "history_v") {
                    dst = detail::history(*args[0], *batch, layer, op == "history_v");
                } else dst = detail::evaluate(v.tensor, args, shape, *this, v.weights, batch);
                if (v.port == b.hooks[kHookPattern]) detail::pattern(dst, v.port, *batch, hooks);
                else if (!v.port.empty()) hook(hooks, v.port, dst);
                if (dst.shape != shape) throw std::runtime_error(op + ": unexpected tensor or hook shape");
                // Fused attention saves the observed operands through the
                // canonical Q/K/V points. The unedited inputs can die here.
                if (!batch->tape || op == "attention")
                    for (auto i : v.inputs)
                        if (b.tensors[i].last_use == step.dst) slots[i] = {};
                break;
            }
        }
        if (step.point != kHookPoints) hook(hooks, b.hooks[step.point], dst);
    }
    if (!b.tensors.empty() && slots[b.result].shape != Shape{batch->rows(), cfg_.d_model})
        throw std::runtime_error("residual hook changed the output shape");
    return std::move(slots[b.result]);
}

Tensor TransformerModel::final_norm(const Tensor& resid) const {
    if (!program_->final_norm) return resid;  // post-norm blocks already end in a norm
    return norm("ln_final", cfg_, resid);
}

Weight detail::select_unembedding(const Weight& w, const Tokens& tokens) {
    Tensor rows({std::ssize(tokens), w.shape[1]});
    for (int64_t i = 0; i < rows.shape[0]; ++i)
        w.read_rows(tokens[i], tokens[i] + 1, rows.ptr() + i * rows.shape[1]);
    return w.is_fp16() ? Weight::fp16(rows) : Weight(std::move(rows));
}

Tensor TransformerModel::logits_from_final(const Tensor& normed) const { return logits_from_final(normed, nullptr); }

Tensor TransformerModel::logits_from_final(const Tensor& normed, const detail::RowBatch* batch) const {
    return detail::project_logits(*this, normed, batch, 0);
}

Tensor detail::project_logits(const TransformerModel& m, const Tensor& normed, const RowBatch* batch,
                              int64_t full_rows) {
    Tensor logits;
    if (unembed_on_gpu(m, batch, normed, full_rows))
        logits = batch->gpu->linear(normed, m.unembed(), nullptr, batch->fp16);
    else {
        const bool gemm = full_rows && full_rows > knob_int(Knob::direct_max_rows);
        logits = unembed_cpu(normed, m.unembed(), gemm ? Unembed::gemm : Unembed::automatic);
    }
    final_softcap_(m.cfg(), logits);
    return logits;
}

Tensor TransformerModel::embed(const Tokens& tokens, const Hooks* hooks, int64_t start) const {
    if (start < 0) throw std::invalid_argument("embed: negative start position");
    std::vector<int64_t> pos(tokens.size());
    for (size_t t = 0; t < tokens.size(); ++t) pos[t] = start + static_cast<int64_t>(t);
    return embed_at(tokens, pos, hooks);
}

Tensor TransformerModel::embed_at(const Tokens& tokens, const std::vector<int64_t>& positions,
                                  const Hooks* hooks) const {
    const int64_t T = std::ssize(tokens), d = cfg_.d_model;
    if (T == 0) throw std::invalid_argument("forward needs at least one token");
    const Weight& E = weight(program_->embedding);
    Tensor x({T, d});
    for (int64_t t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= cfg_.vocab_size)
            throw std::out_of_range(std::format("token {} is outside the vocabulary", tokens[t]));
        E.read_rows(tokens[t], tokens[t] + 1, x.ptr() + t * d);
    }
    if (program_->scale) x = scale(x, static_cast<float>(std::sqrt(double(d))));
    hook(hooks, "hook_embed", x);
    if (program_->position) {
        Tensor pe = positional_embedding_at(positions);
        hook(hooks, "hook_pos_embed", pe);
        add_(x, pe);
    }
    return x;
}

namespace {
std::mutex g_gpu_mutex;  // guards each model's one-time GPU context creation; Gpu itself is thread-safe
}  // namespace

detail::Gpu* TransformerModel::gpu() const {
    std::scoped_lock lock(g_gpu_mutex);
    if (!gpu_.checked) {
        gpu_.gpu = detail::Gpu::create();
        gpu_.checked = true;
    }
    return gpu_.gpu.get();
}

bool TransformerModel::has_gpu() const {
    std::scoped_lock lock(g_gpu_mutex);
    return gpu_.gpu != nullptr;
}

HalfCounts TransformerModel::half_counts() const {
    std::scoped_lock lock(g_gpu_mutex);
    if (gpu_.gpu) return gpu_.gpu->half_counts();
    return {};
}

}  // namespace tfi
