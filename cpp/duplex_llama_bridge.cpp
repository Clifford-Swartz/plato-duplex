// Plato-v3 Full-Duplex llama.cpp cb_eval Bridge
// Inspired by @dnhkng/platos-key-rwkv-poc — zero llama.cpp fork required!
//
// Protocol (little-endian binary over stdin/stdout for <0.2 ms IPC latency):
//   Startup prints: "READY <hidden_size> <vocab_size> <pad_id>\n" on stderr (stdout is pure binary).
//   Request:
//     uint32_t op:
//       1 = STEP_BATCH: uint32_t n_slots, int32_t ple_ids[n_slots], float32 fused_embeds[n_slots * H]
//           (if n_slots > 0, feeds ple_ids for Qwen4's 20B PLE lookup while replacing `inp_embd`
//            with `fused_embeds`, then returns the last slot's argmax token + logits + `result_norm`!)
//       2 = RESET_KV: clears KV/recurrent cache for a new voice session
//       0 = QUIT
//   Response (for op == 1):
//     int32_t  argmax_token_id
//     float32  argmax_logit
//     float32  pad_logit
//     float32  last_hidden[H]
//
// Build against any llama.cpp checkout (Vulkan / ROCm / CUDA):
//   cmake -B build -DLLAMA_CPP_DIR=/path/to/llama.cpp && cmake --build build --config Release

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

struct DuplexHookState {
    std::string embed_tensor_name = "inp_embd";
    std::string norm_tensor_name  = "result_norm";
    int hidden_size = 2048;
    int n_slots = 0;
    bool list_tensors = false;
    bool injected = false;
    bool captured = false;
    std::vector<float> inject_embeds;   // [n_slots * hidden_size]
    std::vector<float> captured_hidden; // [hidden_size] (last slot)
};

static bool duplex_cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<DuplexHookState *>(user_data);
    const std::string name = t->name ? t->name : "";

    if (st->list_tensors && ask) {
        std::cerr << "[tensor] " << name << " type=" << t->type
                  << " ne=(" << t->ne[0] << "," << t->ne[1] << "," << t->ne[2] << ")\n";
        return false;
    }

    const bool is_emb  = (name == st->embed_tensor_name) && !st->injected && !st->inject_embeds.empty();
    const bool is_norm = (name == st->norm_tensor_name)  && !st->captured;
    if (!is_emb && !is_norm) return false;
    if (ask) return true;

    const size_t row_bytes = static_cast<size_t>(st->hidden_size) * sizeof(float);
    if (is_emb) {
        if (t->type == GGML_TYPE_F32 && t->ne[0] == st->hidden_size && t->ne[1] == st->n_slots) {
            ggml_backend_tensor_set(t, st->inject_embeds.data(), 0, static_cast<size_t>(st->n_slots) * row_bytes);
            st->injected = true;
        } else {
            std::cerr << "[warn] inp_embd shape/type mismatch: type=" << t->type
                      << " ne=(" << t->ne[0] << "," << t->ne[1] << ") expected=("
                      << st->hidden_size << "," << st->n_slots << ")\n";
        }
    }
    if (is_norm) {
        if (t->type == GGML_TYPE_F32 && t->ne[0] == st->hidden_size && t->ne[1] >= 1) {
            const size_t last_row = static_cast<size_t>(t->ne[1] - 1);
            const size_t offset   = last_row * t->nb[1];
            st->captured_hidden.resize(st->hidden_size);
            ggml_backend_tensor_get(t, st->captured_hidden.data(), offset, row_bytes);
            st->captured = true;
        }
    }
    return true;
}

static bool read_exact(void * dst, size_t n) {
    return static_cast<bool>(std::cin.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(n)));
}

static void write_exact(const void * src, size_t n) {
    std::cout.write(reinterpret_cast<const char *>(src), static_cast<std::streamsize>(n));
}

int main(int argc, char ** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::string model_path;
    int n_ctx = 8192;
    int n_gpu_layers = 999;
    int n_threads = 8;
    int pad_id = 248044;
    DuplexHookState hook;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ctx" && i + 1 < argc) n_ctx = std::stoi(argv[++i]);
        else if (a == "--ngl" && i + 1 < argc) n_gpu_layers = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (a == "--pad-id" && i + 1 < argc) pad_id = std::stoi(argv[++i]);
        else if (a == "--embed-tensor" && i + 1 < argc) hook.embed_tensor_name = argv[++i];
        else if (a == "--norm-tensor" && i + 1 < argc) hook.norm_tensor_name = argv[++i];
        else if (a == "--list-tensors") hook.list_tensors = true;
    }
    if (model_path.empty()) {
        std::cerr << "Usage: duplex_llama_bridge --model <gguf> [--ctx 8192] [--ngl 999] [--list-tensors]\n";
        return 2;
    }

    ggml_backend_load_all();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::cerr << "Failed to load GGUF model: " << model_path << "\n";
        return 3;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    hook.hidden_size = llama_model_n_embd(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    auto cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = 1024;
    cparams.n_ubatch = 512;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval = duplex_cb_eval;
    cparams.cb_eval_user_data = &hook;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::cerr << "Failed to create llama_context\n";
        llama_model_free(model);
        return 4;
    }

    if (hook.list_tensors) {
        llama_token tok = pad_id;
        llama_decode(ctx, llama_batch_get_one(&tok, 1));
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }

    std::cerr << "READY " << hook.hidden_size << " " << n_vocab << " " << pad_id << std::endl;

    int32_t pos = 0;
    llama_batch batch = llama_batch_init(1024, 0, 1);

    uint32_t op = 0;
    while (read_exact(&op, sizeof(op))) {
        if (op == 0) break;
        if (op == 2) {
            llama_memory_clear(llama_get_memory(ctx), true);
            pos = 0;
            uint32_t ok = 1;
            write_exact(&ok, sizeof(ok));
            std::cout.flush();
            continue;
        }
        if (op == 1) {
            uint32_t n_slots = 0;
            if (!read_exact(&n_slots, sizeof(n_slots)) || n_slots == 0 || n_slots > 1024) break;
            std::vector<int32_t> ple_ids(n_slots);
            hook.n_slots = static_cast<int>(n_slots);
            hook.inject_embeds.resize(static_cast<size_t>(n_slots) * hook.hidden_size);
            if (!read_exact(ple_ids.data(), n_slots * sizeof(int32_t))) break;
            if (!read_exact(hook.inject_embeds.data(), hook.inject_embeds.size() * sizeof(float))) break;

            batch.n_tokens = static_cast<int32_t>(n_slots);
            for (uint32_t i = 0; i < n_slots; ++i) {
                batch.token[i]     = static_cast<llama_token>(ple_ids[i]);
                batch.pos[i]       = pos++;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = (i + 1 == n_slots) ? 1 : 0;
            }

            hook.injected = false;
            hook.captured = false;
            hook.captured_hidden.assign(hook.hidden_size, 0.0f);

            if (llama_decode(ctx, batch) != 0) {
                std::cerr << "[error] llama_decode failed at pos=" << pos << "\n";
                break;
            }

            const float * logits = llama_get_logits_ith(ctx, static_cast<int32_t>(n_slots - 1));
            int32_t best_id = 0;
            float best_val = logits[0];
            for (int v = 1; v < n_vocab; ++v) {
                if (logits[v] > best_val) {
                    best_val = logits[v];
                    best_id = v;
                }
            }
            float pad_val = (pad_id >= 0 && pad_id < n_vocab) ? logits[pad_id] : -1e9f;

            write_exact(&best_id, sizeof(best_id));
            write_exact(&best_val, sizeof(best_val));
            write_exact(&pad_val, sizeof(pad_val));
            write_exact(hook.captured_hidden.data(), static_cast<size_t>(hook.hidden_size) * sizeof(float));
            std::cout.flush();
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
