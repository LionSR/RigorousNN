// Apply a measured prefix-read error to the first-layer head outputs of a native Qwen3 decoder.
#include "llama.h"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

template<class T> std::vector<T> load(const fs::path &path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("missing file " + path.string());
    auto bytes = static_cast<std::size_t>(stream.tellg());
    if (bytes % sizeof(T)) throw std::runtime_error("incomplete binary element");
    std::vector<T> result(bytes / sizeof(T));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char *>(result.data()), bytes)) throw std::runtime_error("failed input read");
    return result;
}

struct Intervention { std::vector<float> delta; int applied = 0; bool valid = true; };

bool modify_head(ggml_tensor *t, bool ask, void *state) {
    auto &intervention = *static_cast<Intervention *>(state);
    if (ask) return !intervention.delta.empty() && std::string_view(ggml_get_name(t)) == "kqv_out-0";
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != 2048 ||
        ggml_nelements(t) != static_cast<int64_t>(intervention.delta.size())) {
        intervention.valid = false;
        return false;
    }
    std::vector<float> values(intervention.delta.size());
    ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
    for (std::size_t i = 0; i < values.size(); ++i) values[i] += intervention.delta[i];
    ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
    ++intervention.applied;
    return true;
}

void evaluate(llama_context *ctx, const std::vector<llama_token> &tokens, int start, int count,
              bool all_logits) {
    auto b = llama_batch_init(count, 0, 1);
    b.n_tokens = count;
    for (int i = 0; i < count; ++i) {
        b.token[i] = tokens[start + i];
        b.pos[i] = start + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = all_logits || i == count - 1;
    }
    auto status = llama_decode(ctx, b);
    llama_batch_free(b);
    if (status != 0) throw std::runtime_error("decoder status " + std::to_string(status));
}

int main(int argc, char **argv) {
    static_assert(sizeof(llama_token) == 4 && std::endian::native == std::endian::little);
    if (argc < 6) {
        std::cerr << "usage: intervene model.gguf tokens.i32 prefix-length output-dir method=delta.f32 [method=delta.f32 ...]\n";
        return 2;
    }
    const int prefix = std::stoi(argv[3]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context *ctx = nullptr;
    int result = 1;
    try {
        auto tokens = load<llama_token>(argv[2]);
        const int suffix = static_cast<int>(tokens.size()) - prefix;
        if (prefix <= 0 || suffix < 2 || suffix > 96) throw std::runtime_error("invalid prefix or suffix length");
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        for (int t : tokens) if (t < 0 || t >= vocab) throw std::runtime_error("token outside vocabulary");
        fs::path out_dir(argv[4]);
        std::vector<std::pair<std::string, fs::path>> branches{{"dense", {}}};
        for (int i = 5; i < argc; ++i) {
            std::string option(argv[i]);
            const auto split = option.find('=');
            if (split == std::string::npos) throw std::runtime_error("expected method=path");
            auto name = option.substr(0, split);
            if (name.empty() || name == "zero" || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos ||
                std::any_of(branches.begin(), branches.end(), [&](const auto &entry) { return name == entry.first; }))
                throw std::runtime_error("invalid or repeated method name");
            branches.emplace_back(name, option.substr(split + 1));
        }
        branches.emplace_back("zero", fs::path{});
        fs::create_directories(out_dir);
        Intervention intervention;
        auto cp = llama_context_default_params();
        cp.n_ctx = tokens.size() + 1;
        cp.n_batch = 256;
        cp.n_ubatch = 96;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.flash_attn = true;
        cp.offload_kqv = false;
        cp.cb_eval = modify_head;
        cp.cb_eval_user_data = &intervention;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("context creation failed");
        for (int start = 0; start < prefix; start += cp.n_batch) {
            evaluate(ctx, tokens, start, std::min<int>(cp.n_batch, prefix - start), false);
            std::cerr << "prefix " << std::min<int>(start + cp.n_batch, prefix) << '/' << prefix << '\n';
        }
        for (const auto &[mode, path] : branches) {
            if (!llama_kv_self_seq_rm(ctx, 0, prefix, -1)) throw std::runtime_error("KV rewind failed");
            if (mode == "zero") intervention.delta.assign(suffix * 2048, 0);
            if (!path.empty()) {
                intervention.delta = load<float>(path);
                if (intervention.delta.size() != static_cast<unsigned>(suffix * 2048))
                    throw std::runtime_error("wrong delta shape");
            }
            intervention.applied = 0;
            evaluate(ctx, tokens, prefix, suffix, true);
            if (!intervention.valid || intervention.applied != static_cast<int>(mode != "dense"))
                throw std::runtime_error("first-layer intervention did not run exactly once");
            std::ofstream logits(out_dir / (mode + ".f32"), std::ios::binary);
            for (int i = 0; i < suffix; ++i) {
                auto *row = llama_get_logits_ith(ctx, i);
                if (!row) throw std::runtime_error("missing logits");
                logits.write(reinterpret_cast<const char *>(row), vocab * sizeof(float));
            }
            logits.close();
            if (!logits) throw std::runtime_error("unable to write logits");
            std::cerr << "completed " << mode << '\n';
        }
        result = 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
    }
    if (ctx) llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return result;
}
