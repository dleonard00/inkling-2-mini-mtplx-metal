// ============================================================================
// inkling2-mtplx-http — Native C++20 Bare-Metal HTTP/1.1 + SSE Server for Inkling-2-Mini-MTPLX
// Zero Python / Zero GIL / Zero ctypes in hot decode & SSE loop!
// O(1) Native ByteLevel BPE Detokenizer + Dedicated QOS_CLASS_USER_INTERACTIVE
// C++ GPU worker thread overlapped with per-connection TCP_NODELAY SSE threads.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health)
// and Anthropic (/v1/messages NS+SSE) compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"
#include "mm_sidecar_client.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace ink2;

static constexpr uint32_t TOK_USER             = 200000u;
static constexpr uint32_t TOK_MODEL            = 200001u;
static constexpr uint32_t TOK_SYSTEM           = 200002u;
static constexpr uint32_t TOK_CONTENT_TEXT     = 200004u;
static constexpr uint32_t TOK_EOS              = 200006u;
static constexpr uint32_t TOK_CONTENT_THINK    = 200008u;
static constexpr uint32_t TOK_END_MESSAGE      = 200010u;
static constexpr uint32_t TOK_INVOKE_TOOL_JSON = 200049u;
static constexpr uint32_t TOK_INVOKE_TOOL_TEXT = 200057u;

static inline bool is_stop_id(uint32_t t) {
    return t == TOK_EOS;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<uint32_t> ids;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    bool had_explicit_seed = false;
    std::vector<std::string> stop_strings;
    std::string model;
};

class TokenizerWorker {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerWorker() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        fcntl(p_in[0],  F_SETFD, FD_CLOEXEC);
        fcntl(p_in[1],  F_SETFD, FD_CLOEXEC);
        fcntl(p_out[0], F_SETFD, FD_CLOEXEC);
        fcntl(p_out[1], F_SETFD, FD_CLOEXEC);

        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, p_in[0], STDIN_FILENO);
        posix_spawn_file_actions_adddup2(&fa, p_out[1], STDOUT_FILENO);

        pid_t pid = -1;
        char* const argv[] = {
            const_cast<char*>(py_bin.c_str()),
            const_cast<char*>(helper_script.c_str()),
            const_cast<char*>(model_dir.c_str()),
            nullptr
        };
        int rc = posix_spawn(&pid, py_bin.c_str(), &fa, nullptr, argv, environ);
        posix_spawn_file_actions_destroy(&fa);
        close(p_in[0]);
        close(p_out[1]);
        if (rc != 0 || pid <= 0) {
            close(p_in[1]);
            close(p_out[0]);
            return false;
        }
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            return false;
        }
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    bool roundtrip_locked(const std::string& line, std::string& resp) {
        if (to_child_ < 0 || !from_fp_) return false;
        if (!write_all(to_child_, line.data(), line.size())) return false;
        char* lbuf = nullptr;
        size_t cap = 0;
        ssize_t n = getline(&lbuf, &cap, from_fp_);
        if (n > 0) resp.assign(lbuf, (size_t)n);
        free(lbuf);
        return !resp.empty();
    }
};

// Move 37 R10: 8-Worker Pre-Warmed TokenizerPool + 64-Entry C++ Exact-Body LRU Cache (0.01 ms hit, 8x burst parallelism!)
class TokenizerClient {
public:
    static constexpr int MAX_WORKERS = 8;
    static constexpr size_t CACHE_CAP = 64;
    static constexpr size_t CACHE_MAX_BYTES = 32ull << 20; // 32 MiB total LRU cap
    TokenizerWorker workers_[MAX_WORKERS];
    std::atomic<uint32_t> rr_{0};
    int n_workers_ = 8;
    std::mutex cache_mu_;
    std::list<std::pair<std::string, ParsedPrompt>> cache_lru_;
    size_t cache_bytes_ = 0;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int want = 8;
        if (const char* ew = getenv("INK_TOK_WORKERS"); ew && ew[0]) {
            want = std::clamp(atoi(ew), 1, MAX_WORKERS);
        }
        n_workers_ = want;
        std::atomic<bool> ok[MAX_WORKERS];
        std::thread ths[MAX_WORKERS];
        for (int i = 0; i < n_workers_; ++i) {
            ok[i].store(false);
            ths[i] = std::thread([&, i]() {
                ok[i].store(workers_[i].start(py_bin, helper_script, model_dir));
            });
        }
        int good = 0;
        for (int i = 0; i < n_workers_; ++i) {
            ths[i].join();
            if (ok[i].load()) ++good;
        }
        if (good != n_workers_) {
            fprintf(stderr, "[http] TokenizerPool started %d/%d workers\n", good, n_workers_);
            return false;
        }
        fprintf(stderr, "[http] Prompt TokenizerPool READY (%d pre-warmed workers + C++ LRU)\n", n_workers_);
        return true;
    }

    void stop() {
        for (int i = 0; i < n_workers_; ++i) workers_[i].stop();
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        std::string ckey;
        ckey.reserve(raw_body.size() + 16);
        ckey.append(endpoint);
        ckey.push_back('\0');
        ckey.append(raw_body);
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            for (auto it = cache_lru_.begin(); it != cache_lru_.end(); ++it) {
                if (it->first == ckey) {
                    ParsedPrompt hit = it->second;
                    if (it != cache_lru_.begin()) cache_lru_.splice(cache_lru_.begin(), cache_lru_, it);
                    if (!hit.had_explicit_seed && hit.temperature > 1e-6f) {
                        hit.seed = (uint64_t)(std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull);
                    }
                    return hit;
                }
            }
        }

        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 48);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        uint32_t start_w = rr_.fetch_add(1u, std::memory_order_relaxed) % (uint32_t)n_workers_;
        int picked = -1;
        for (int k = 0; k < n_workers_; ++k) {
            int idx = (int)((start_w + (uint32_t)k) % (uint32_t)n_workers_);
            if (workers_[idx].mu_.try_lock()) {
                picked = idx;
                break;
            }
        }
        if (picked < 0) {
            picked = (int)start_w;
            workers_[picked].mu_.lock();
        }
        bool rt_ok = workers_[picked].roundtrip_locked(line, resp);
        workers_[picked].mu_.unlock();
        if (!rt_ok || resp.empty()) { res.error = "empty tokenizer response"; return res; }

        if (resp.find("\"error\"") != std::string::npos) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            unsigned long v = std::strtoul(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((uint32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("include_usage")) != std::string::npos) res.include_usage = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
            res.had_explicit_seed = true;
        } else {
            res.had_explicit_seed = false;
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("had_seed")) != std::string::npos) {
            res.had_explicit_seed = (resp.compare(p, 4, "true") == 0);
        }
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            BpeDetokenizer::parse_json_string(resp, p, res.model);
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        if (res.ok && ckey.size() <= (2u << 20)) {
            size_t entry_bytes = ckey.size() + res.ids.size() * sizeof(uint32_t);
            std::lock_guard<std::mutex> lk(cache_mu_);
            cache_bytes_ += entry_bytes;
            cache_lru_.emplace_front(std::move(ckey), res);
            while (cache_lru_.size() > CACHE_CAP || (cache_bytes_ > CACHE_MAX_BYTES && cache_lru_.size() > 1)) {
                size_t back_bytes = cache_lru_.back().first.size() + cache_lru_.back().second.ids.size() * sizeof(uint32_t);
                cache_bytes_ = (cache_bytes_ > back_bytes) ? (cache_bytes_ - back_bytes) : 0;
                cache_lru_.pop_back();
            }
        }
        return res;
    }
};

// ============================================================================
// Inkling-2 O(1) Token-ID State Machine (Thinking / Text / Tool Call JSON)
// ============================================================================
struct InklingTokenState {
    enum Mode { IDLE, HEADER, THINKING, TEXT, TOOL_JSON, TOOL_TEXT };
    Mode mode = IDLE;
    StreamDetok think_detok;
    StreamDetok text_detok;
    StreamDetok tool_detok;
    std::string tool_buf;
    std::vector<std::string> completed_tool_jsons;

    // Feeds 1 token ID; appends any incremental thinking or text delta to out_think / out_text.
    void feed(uint32_t tid, const BpeDetokenizer& detok, std::string& out_think, std::string& out_text) {
        if (tid == TOK_MODEL) {
            flush_current(out_think, out_text);
            mode = HEADER; // Suppress pre-channel tool name until <|content_text|>/<|content_thinking|>/<|content_invoke_tool_json|>
            return;
        }
        if (tid == TOK_CONTENT_THINK) {
            flush_current(out_think, out_text);
            mode = THINKING;
            return;
        }
        if (tid == TOK_CONTENT_TEXT) {
            flush_current(out_think, out_text);
            mode = TEXT;
            return;
        }
        if (tid == TOK_INVOKE_TOOL_JSON) {
            flush_current(out_think, out_text);
            tool_buf.clear();
            tool_detok.clear();
            mode = TOOL_JSON;
            return;
        }
        if (tid == TOK_INVOKE_TOOL_TEXT) {
            flush_current(out_think, out_text);
            tool_buf.clear();
            tool_detok.clear();
            mode = TOOL_TEXT;
            return;
        }
        if (tid == TOK_END_MESSAGE) {
            flush_current(out_think, out_text);
            if (mode == TOOL_JSON && !tool_buf.empty()) {
                completed_tool_jsons.push_back(tool_buf);
                tool_buf.clear();
            }
            mode = IDLE;
            return;
        }
        if (tid >= 200000u) return;
        if (mode == HEADER) return;

        const std::string& raw = detok.bytes_of(tid);
        if (mode == THINKING) {
            out_think.append(think_detok.push_bytes(raw));
        } else if (mode == TOOL_JSON || mode == TOOL_TEXT) {
            tool_buf.append(tool_detok.push_bytes(raw));
        } else {
            if (mode == IDLE) mode = TEXT;
            out_text.append(text_detok.push_bytes(raw));
        }
    }

    void flush_current(std::string& out_think, std::string& out_text) {
        if (mode == THINKING) {
            out_think.append(think_detok.flush());
            think_detok.clear();
        } else if (mode == TEXT) {
            out_text.append(text_detok.flush());
            text_detok.clear();
        } else if (mode == TOOL_JSON || mode == TOOL_TEXT) {
            tool_buf.append(tool_detok.flush());
            tool_detok.clear();
        }
    }

    void finalize(std::string& out_think, std::string& out_text) {
        flush_current(out_think, out_text);
        if (mode == TOOL_JSON && !tool_buf.empty()) {
            completed_tool_jsons.push_back(tool_buf);
            tool_buf.clear();
        }
        mode = IDLE;
    }
};

// ============================================================================
// Request / Event Queue between HTTP I/O Threads and C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    uint32_t toks[128] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<uint32_t> prompt_ids;
    std::vector<int32_t> mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    uint32_t num_mm_tokens = 0u;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    // Returns 1 if an event was popped, 0 on timeout (for SSE keepalives during long prefills!)
    int pop_event_timeout(StreamEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return 0;
        }
        out = q.front();
        q.pop_front();
        return 1;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    uint32_t span = 1;
    uint32_t kv_limit = 0;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    uint32_t last_tok = 0;
    bool dspark_ready = true;
};

class NativeEngineWorker {
public:
    static constexpr uint32_t MAX_ACTIVE_CAP = Inkling2Engine::MAX_SLOTS;
    uint32_t max_active = 8;
    uint32_t prefix_slot = 7;
    uint32_t prefix_span = 0;
    uint32_t prefix_cache_max = 131072u; // Cap duplicate prefix-copy cache at 128K (4 GiB max); exact-repeat works up to 1M at 0 extra RSS!

    Inkling2Engine* eng = nullptr;
    bool enable_dspark = true;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};
    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<uint32_t> open_conns{0};

    std::map<uint32_t, ActiveSlot> active;
    std::vector<uint32_t> prefix_tokens;
    // Move 37 R10: Zero-RSS Deferred Post-TTFT Exact-Repeat Cache (tracks owner_slot KV + 3.66 MiB conv + 4.6 KiB final_h + Post-Step-1 greedy snapshot!)
    std::vector<uint32_t> exact_tokens;
    std::vector<uint32_t> exact_step1_toks;
    uint32_t exact_owner_slot = 0u;
    uint32_t exact_owner_span = 0u;
    uint32_t exact_first_tok = 0u;
    uint32_t exact_step1_pos = 0u;
    bool exact_valid = false;
    bool exact_step1_valid = false;
    std::thread worker_thread;

    // Lock-free atomic stats snapshots for /health
    std::atomic<double> st_total_ms{0.0}, st_bank0_ms{0.0}, st_bank1_ms{0.0}, st_prop_ms{0.0};
    std::atomic<uint64_t> st_acc{0}, st_prop{0}, st_emitted{0}, st_cycles{0};

    void start(Inkling2Engine* e, bool dspark) {
        eng = e;
        enable_dspark = dspark;
        max_active = std::clamp(e->n_slots, 2u, MAX_ACTIVE_CAP);
        prefix_slot = max_active - 1u;
        prefix_span = 0u;
        if (const char* epc = getenv("INK_PREFIX_CACHE_MAX"); epc && epc[0]) {
            prefix_cache_max = (uint32_t)std::clamp(atoi(epc), 0, (int)e->max_global_ctx);
        }
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void begin_tokenize() { inflight_tok.fetch_add(1u, std::memory_order_acq_rel); }
    void end_tokenize() {
        if (inflight_tok.fetch_sub(1u, std::memory_order_acq_rel) == 1u) pend_cv.notify_one();
    }
    void on_conn_open()  { open_conns.fetch_add(1u, std::memory_order_acq_rel); }
    void on_conn_close() {
        open_conns.fetch_sub(1u, std::memory_order_acq_rel);
        pend_cv.notify_one();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        st_total_ms.store(eng->stats.total_ms, std::memory_order_relaxed);
        st_bank0_ms.store(eng->stats.bank0_ms, std::memory_order_relaxed);
        st_bank1_ms.store(eng->stats.bank1_ms, std::memory_order_relaxed);
        st_prop_ms.store(eng->stats.dspark_prop_ms, std::memory_order_relaxed);
        st_acc.store(eng->stats.draft_accepted, std::memory_order_relaxed);
        st_prop.store(eng->stats.draft_proposed, std::memory_order_relaxed);
        st_emitted.store(eng->stats.tokens_emitted, std::memory_order_relaxed);
        st_cycles.store(eng->stats.spec_cycles, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const uint32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            uint32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            sl.last_tok = t;
            ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens ||
                (sl.kv_limit > 0u && sl.prompt_tokens + sl.gen_tokens >= sl.kv_limit)) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    static inline uint64_t span_mask(uint32_t base, uint32_t span) {
        if (span == 0u || base >= 64u) return 0ull;
        uint32_t s = std::min(span, 64u - base);
        uint64_t m = (s >= 64u) ? ~0ull : ((1ull << s) - 1ull);
        return m << base;
    }

    uint32_t req_span(uint32_t plen, int max_tok) const {
        if (!eng || !eng->use_elastic_global) return 1u;
        uint64_t tot = (uint64_t)plen + (uint64_t)std::max(0, max_tok) + 128ull;
        uint32_t u = std::max(1024u, eng->unit_global_ctx);
        uint32_t max_sp = std::max(1u, std::min(max_active, (eng->max_global_ctx + u - 1u) / u));
        uint64_t sp = (tot + u - 1u) / u;
        return (uint32_t)std::clamp<uint64_t>(sp, 1ull, (uint64_t)max_sp);
    }

    uint32_t span_kv_limit(uint32_t span) const {
        if (!eng) return 0u;
        if (!eng->use_elastic_global) return eng->max_global_ctx;
        uint64_t cap = (uint64_t)span * eng->unit_global_ctx;
        return (uint32_t)std::min<uint64_t>(cap, eng->max_global_ctx);
    }

    uint64_t active_mask() const {
        uint64_t m = 0ull;
        for (const auto& kv : active) m |= span_mask(kv.first, kv.second.span);
        return m;
    }

    void invalidate_exact_if_overlaps(uint64_t smask) {
        if (exact_valid && exact_owner_span > 0u) {
            if (span_mask(exact_owner_slot, exact_owner_span) & smask) {
                exact_valid = false;
                exact_step1_valid = false;
                exact_owner_span = 0u;
                exact_tokens.clear();
                exact_step1_toks.clear();
            }
        }
    }

    int find_free_span(uint32_t span, uint64_t extra_used = 0ull, bool avoid_prefix = true) const {
        uint64_t used = active_mask() | extra_used;
        uint64_t pm = (!prefix_tokens.empty() && prefix_span > 0u) ? span_mask(prefix_slot, prefix_span) : 0ull;
        uint64_t em = (exact_valid && exact_owner_span > 0u) ? span_mask(exact_owner_slot, exact_owner_span) : 0ull;
        if (avoid_prefix && (pm | em) != 0ull) {
            for (uint32_t s = 0u; s + span <= max_active; ++s) {
                uint64_t sm = span_mask(s, span);
                if (((used | pm | em) & sm) == 0ull) return (int)s;
            }
        }
        if (avoid_prefix && pm != 0ull) {
            for (uint32_t s = 0u; s + span <= max_active; ++s) {
                uint64_t sm = span_mask(s, span);
                if (((used | pm) & sm) == 0ull) return (int)s;
            }
        }
        for (uint32_t s = 0u; s + span <= max_active; ++s) {
            uint64_t sm = span_mask(s, span);
            if ((used & sm) == 0ull) return (int)s;
        }
        return -1;
    }

    void admit_pending() {
        while (active.size() < max_active) {
            std::vector<std::shared_ptr<GenRequest>> batch;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty() && pending.empty() && !stop_flag.load()) {
                    // 10 ms P-core spin-then-wait: eliminates OS thread wakeup jitter on c4/c8 & warm bursts!
                    lk.unlock();
                    auto spin_t0 = std::chrono::steady_clock::now();
                    while (!stop_flag.load()) {
                        {
                            std::lock_guard<std::mutex> slk(pend_mu);
                            if (!pending.empty()) break;
                        }
                        if (std::chrono::steady_clock::now() - spin_t0 > std::chrono::milliseconds(10)) break;
                        std::this_thread::yield();
                    }
                    lk.lock();
                    if (pending.empty() && !stop_flag.load()) {
                        pend_cv.wait_for(lk, std::chrono::milliseconds(20), [&]() {
                            return !pending.empty() || stop_flag.load();
                        });
                    }
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Move 37 R10: Atomic accept()->TokGuard handoff + 3ms Quiet-Burst Grace (0.000ms c1 penalty; 100% single-wave c8..c64!)
                uint32_t free_cnt = max_active - (uint32_t)__builtin_popcountll(active_mask());
                if (pending.size() < free_cnt &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && pending.size() >= 2u))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(active.empty() ? 120 : 12);
                    while (!stop_flag.load() && pending.size() < free_cnt && std::chrono::steady_clock::now() < deadline) {
                        uint32_t itok = inflight_tok.load(std::memory_order_acquire);
                        if (itok > 0u) {
                            size_t prev_p = pending.size();
                            pend_cv.wait_until(lk, deadline, [&]() {
                                return stop_flag.load() || pending.size() > prev_p || inflight_tok.load(std::memory_order_acquire) == 0u;
                            });
                        } else if (active.empty() && pending.size() >= 2u) {
                            size_t prev_p = pending.size();
                            auto q_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(3));
                            bool woke = pend_cv.wait_until(lk, q_dl, [&]() {
                                return stop_flag.load() || pending.size() > prev_p || inflight_tok.load(std::memory_order_acquire) > 0u;
                            });
                            if (!woke) break;
                        } else {
                            break;
                        }
                    }
                }
                if (stop_flag.load()) return;

                uint32_t avail = max_active - (uint32_t)__builtin_popcountll(active_mask());
                uint32_t sum_toks = 0u;
                while (!pending.empty() && batch.size() < avail) {
                    auto cand = pending.front();
                    if (cand->cancelled.load(std::memory_order_relaxed)) {
                        pending.pop_front();
                        continue;
                    }
                    uint32_t plen = (uint32_t)cand->prompt_ids.size();
                    uint32_t sp = req_span(plen, cand->max_tokens);
                    bool is_mm_cand = (cand->num_mm_tokens > 0u);
                    if (batch.empty()) {
                        pending.pop_front();
                        batch.push_back(std::move(cand));
                        sum_toks += plen;
                        // Long prompt (>=512), multi-span, or multimodal request -> process solo
                        if (plen >= 512u || sp > 1u || is_mm_cand) break;
                    } else {
                        // Only batch additional short single-span text-only prompts (<512 tok) keeping total <= MAX_M
                        if (plen >= 512u || sp > 1u || is_mm_cand || sum_toks + plen > Inkling2Engine::MAX_M) break;
                        pending.pop_front();
                        batch.push_back(std::move(cand));
                        sum_toks += plen;
                    }
                }
            }
            if (batch.empty()) break;

            if (batch.size() >= 2u) {
                // Move 37 R5/R9: Multi-Slot Batched Prefill (1x weight read for up to 64 concurrent prompts!)
                uint32_t n_b = (uint32_t)batch.size();
                uint32_t sids[MAX_ACTIVE_CAP] = {};
                const uint32_t* ptrs[MAX_ACTIVE_CAP] = {};
                uint32_t lens[MAX_ACTIVE_CAP] = {};
                uint32_t cached_arr[MAX_ACTIVE_CAP] = {};
                float temps[MAX_ACTIVE_CAP] = {};
                float topps[MAX_ACTIVE_CAP] = {};
                int topks[MAX_ACTIVE_CAP] = {};
                uint32_t first_toks[MAX_ACTIVE_CAP] = {};

                uint64_t reserved_mask = 0ull;
                uint64_t pmask = (!prefix_tokens.empty() && prefix_span > 0u) ? span_mask(prefix_slot, prefix_span) : 0ull;
                for (uint32_t r = 0u; r < n_b; ++r) {
                    int fsid = find_free_span(1u, reserved_mask, true);
                    if (fsid < 0) break;
                    uint32_t sid = (uint32_t)fsid;
                    reserved_mask |= span_mask(sid, 1u);
                    sids[r] = sid;
                    invalidate_exact_if_overlaps(span_mask(sid, 1u));
                    if (pmask & span_mask(sid, 1u)) {
                        prefix_tokens.clear();
                        prefix_span = 0u;
                        pmask = 0ull;
                    }
                    const auto& pids = batch[r]->prompt_ids;
                    uint32_t plen = (uint32_t)pids.size();
                    if (!prefix_tokens.empty() && prefix_span > 0u &&
                        !(pmask & span_mask(sid, 1u)) &&
                        plen > (uint32_t)prefix_tokens.size() &&
                        std::memcmp(pids.data(), prefix_tokens.data(), prefix_tokens.size() * sizeof(uint32_t)) == 0) {
                        cached_arr[r] = (uint32_t)prefix_tokens.size();
                        eng->copy_slot_state(prefix_slot, sid, cached_arr[r]);
                        ptrs[r] = pids.data() + cached_arr[r];
                        lens[r] = plen - cached_arr[r];
                    } else {
                        eng->reset_slot(sid);
                        cached_arr[r] = 0u;
                        ptrs[r] = pids.data();
                        lens[r] = plen;
                    }
                    eng->set_slot_seed(sid, batch[r]->seed);
                    eng->slot_kv_limit[sid] = span_kv_limit(1u);
                    if (batch[r]->temperature > 0.0f) eng->rng.seed((uint32_t)batch[r]->seed);
                    temps[r] = batch[r]->temperature;
                    topps[r] = batch[r]->top_p;
                    topks[r] = batch[r]->top_k;
                }

                eng->prefill_batch(sids, ptrs, lens, n_b, temps, topps, topks, enable_dspark, first_toks);

                for (uint32_t r = 0u; r < n_b; ++r) {
                    ActiveSlot sl;
                    sl.slot_id = sids[r];
                    sl.span = 1u;
                    sl.kv_limit = span_kv_limit(1u);
                    sl.req = batch[r];
                    sl.prompt_tokens = (uint32_t)batch[r]->prompt_ids.size();
                    sl.cached_tokens = cached_arr[r];
                    sl.gen_tokens = 0;
                    sl.last_tok = first_toks[r];
                    sl.dspark_ready = enable_dspark;
                    bool done_now = handle_tokens(sl, &first_toks[r], 1);
                    if (!done_now) active[sids[r]] = std::move(sl);
                }
                sync_stats();
                continue;
            }

            // Solo prompt path (c1, long >=512 prompt, or multimodal prompt!)
            auto req = std::move(batch[0]);
            const auto& pids = req->prompt_ids;
            uint32_t plen = (uint32_t)pids.size();
            uint32_t sp = req_span(plen, req->max_tokens);
            const bool is_mm = (req->num_mm_tokens > 0u);

            // Move 37 R10: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache Hit (<1.5 ms 4K/16K warm TTFT, 0.00 MiB extra KV!)
            // Bypassed whenever req->num_mm_tokens > 0 so image placeholder IDs NEVER collide!
            if (!is_mm && exact_valid && eng->exact_snap_valid && plen >= 512u &&
                pids.size() == exact_tokens.size() &&
                std::memcmp(pids.data(), exact_tokens.data(), plen * sizeof(uint32_t)) == 0 &&
                eng->slot_pos[exact_owner_slot] < plen + (SWA_RING - SWA_WIN - 128u)) {
                uint64_t emask = span_mask(exact_owner_slot, std::max(sp, exact_owner_span));
                bool owner_idle = ((active_mask() & emask) == 0ull) && (exact_owner_slot + sp <= max_active);
                uint64_t pmask_cur = (!prefix_tokens.empty() && prefix_span > 0u) ? span_mask(prefix_slot, prefix_span) : 0ull;
                if (owner_idle && (emask & pmask_cur) == 0ull) {
                    // ZERO-COPY IN-PLACE REUSE OF OWNER SLOT (0.00 ms KV copy!)
                    uint32_t sid = exact_owner_slot;
                    uint32_t eff_span = std::max(sp, exact_owner_span);
                    uint32_t kv_lim = span_kv_limit(eff_span);
                    eng->set_slot_seed(sid, req->seed);
                    eng->slot_kv_limit[sid] = kv_lim;
                    if (req->temperature > 0.0f) eng->rng.seed((uint32_t)req->seed);
                    if (req->temperature <= 0.0f && req->stop_strings.empty() &&
                        exact_step1_valid && eng->exact_step1_snap_valid && !exact_step1_toks.empty() &&
                        eng->slot_pos[sid] < exact_step1_pos + (SWA_RING - SWA_WIN - 128u)) {
                        // Post-Step-1 Greedy Exact Snapshot Hit: emits Token 0 + Step-1 visible tokens in <1.5 ms!
                        bool df2_ok = (eng->slot_pos[sid] < exact_step1_pos + 120u);
                        eng->restore_exact_step1_conv_only(sid, exact_step1_pos, df2_ok, pids, exact_step1_toks);
                        ActiveSlot sl;
                        sl.slot_id = sid;
                        sl.span = eff_span;
                        sl.kv_limit = kv_lim;
                        sl.req = req;
                        sl.prompt_tokens = plen;
                        sl.cached_tokens = plen;
                        sl.gen_tokens = 0;
                        sl.last_tok = exact_step1_toks.back();
                        sl.dspark_ready = enable_dspark;
                        bool done_now = handle_tokens(sl, exact_step1_toks.data(), (int)exact_step1_toks.size());
                        sync_stats();
                        if (!done_now) active[sid] = std::move(sl);
                        continue;
                    }
                    bool df2_ok = (eng->slot_pos[sid] < plen + 120u);
                    eng->restore_exact_conv_only(sid, plen, df2_ok, pids);
                    uint32_t first_tok = (req->temperature <= 0.0f)
                        ? exact_first_tok
                        : eng->sample_from_exact_h(sid, plen - 1u, req->temperature, req->top_p, req->top_k);
                    eng->hist_append(sid, &first_tok, 1u);
                    ActiveSlot sl;
                    sl.slot_id = sid;
                    sl.span = eff_span;
                    sl.kv_limit = kv_lim;
                    sl.req = req;
                    sl.prompt_tokens = plen;
                    sl.cached_tokens = plen;
                    sl.gen_tokens = 0;
                    sl.last_tok = first_tok;
                    sl.dspark_ready = enable_dspark;
                    bool done_now = handle_tokens(sl, &first_tok, 1);
                    sync_stats();
                    if (!done_now) active[sid] = std::move(sl);
                    continue;
                } else {
                    int free_slot_ex = find_free_span(sp, span_mask(exact_owner_slot, exact_owner_span), true);
                    if (free_slot_ex >= 0) {
                        uint32_t sid = (uint32_t)free_slot_ex;
                        uint32_t kv_lim = span_kv_limit(sp);
                        uint64_t smask_ex = span_mask(sid, sp);
                        if (pmask_cur & smask_ex) { prefix_tokens.clear(); prefix_span = 0u; }
                        bool df2_ok = (eng->slot_pos[exact_owner_slot] < plen + 120u);
                        eng->set_slot_seed(sid, req->seed);
                        eng->slot_kv_limit[sid] = kv_lim;
                        if (req->temperature > 0.0f) eng->rng.seed((uint32_t)req->seed);
                        uint32_t first_tok = (req->temperature <= 0.0f)
                            ? exact_first_tok
                            : eng->sample_from_exact_h(sid, plen - 1u, req->temperature, req->top_p, req->top_k);
                        ActiveSlot sl;
                        sl.slot_id = sid;
                        sl.span = sp;
                        sl.kv_limit = kv_lim;
                        sl.req = req;
                        sl.prompt_tokens = plen;
                        sl.cached_tokens = plen;
                        sl.gen_tokens = 0;
                        sl.last_tok = first_tok;
                        sl.dspark_ready = enable_dspark;
                        bool done_now = handle_tokens(sl, &first_tok, 1);
                        if (!done_now) {
                            eng->copy_slot_state_exact(exact_owner_slot, sid, plen, df2_ok, pids);
                            eng->slot_kv_limit[sid] = kv_lim;
                            eng->hist_append(sid, &first_tok, 1u);
                            active[sid] = std::move(sl);
                        }
                        sync_stats();
                        continue;
                    }
                }
            }

            int free_slot = find_free_span(sp, 0ull, true);
            if (free_slot < 0) {
                std::lock_guard<std::mutex> lk(pend_mu);
                pending.push_front(req);
                break;
            }
            uint32_t sid = (uint32_t)free_slot;
            uint32_t kv_lim = span_kv_limit(sp);
            uint64_t smask = span_mask(sid, sp);
            invalidate_exact_if_overlaps(smask);
            uint64_t pmask = (!prefix_tokens.empty() && prefix_span > 0u) ? span_mask(prefix_slot, prefix_span) : 0ull;
            if (pmask & smask) {
                prefix_tokens.clear();
                prefix_span = 0u;
                pmask = 0ull;
            }

            uint32_t cached = 0;
            const uint32_t* rem_ptr = pids.data();
            uint32_t rem_len = plen;

            if (!is_mm && !prefix_tokens.empty() && prefix_span > 0u &&
                !(pmask & smask) &&
                plen > (uint32_t)prefix_tokens.size() &&
                std::memcmp(pids.data(), prefix_tokens.data(), prefix_tokens.size() * sizeof(uint32_t)) == 0) {
                cached = (uint32_t)prefix_tokens.size();
                eng->copy_slot_state(prefix_slot, sid, cached);
                rem_ptr = pids.data() + cached;
                rem_len = plen - cached;
            } else {
                eng->reset_slot(sid);
            }

            eng->set_slot_seed(sid, req->seed);
            eng->slot_kv_limit[sid] = kv_lim;
            if (req->temperature > 0.0f) {
                eng->rng.seed((uint32_t)req->seed);
            }

            // Move 37 R9: Zero-Extra-Pass Inline Prefix Checkpoint!
            // Captures 48-visit conv states INLINE inside the single prefill() pass at exact turn boundary
            // (<|end_message|><|message_user|><|content_text|> or plen-32), emits token 0 FIRST, then commits prefix!
            // Bypassed for multimodal prompts (num_mm_tokens > 0) and capped at prefix_cache_max (128K) to keep peak RSS lean!
            uint32_t save_len = 0u;
            uint32_t save_span = 0u;
            uint32_t save_pbase = 0u;
            uint32_t ckpt_local = 0u;
            if (!is_mm && rem_len >= 512u && plen >= 512u && plen <= prefix_cache_max) {
                uint32_t cand_save = plen - 32u;
                // Prefer exact <|end_message|> (200010) boundary inside [plen - 120 .. plen - 8] (keeps plen - save_len <= 120 < 128 SWA/DF2 margin!)
                uint32_t lo_scan = (plen > 120u) ? std::max(cached, plen - 120u) : cached;
                for (uint32_t idx = plen - 8u; idx > lo_scan; --idx) {
                    if (pids[idx - 1u] == TOK_END_MESSAGE) {
                        cand_save = idx;
                        if (idx + 2u < plen && pids[idx] == TOK_USER && pids[idx + 1u] == TOK_CONTENT_TEXT) {
                            cand_save = idx + 2u;
                        }
                        break;
                    }
                }
                uint32_t delta_save = (cand_save > cached) ? (cand_save - cached) : 0u;
                uint32_t sp_save = req_span(cand_save, 0);
                if (delta_save >= 256u && sp_save <= max_active) {
                    uint32_t pbase = max_active - sp_save;
                    uint64_t cand_pmask = span_mask(pbase, sp_save);
                    if (((active_mask() | smask) & cand_pmask) == 0ull) {
                        save_len   = cand_save;
                        save_span  = sp_save;
                        save_pbase = pbase;
                        ckpt_local = delta_save;
                    }
                }
            }

            uint32_t first_tok = is_mm
                ? eng->prefill_embeds(
                    sid, pids.data(), plen,
                    req->mm_positions.data(), req->mm_embeds_bf16.data(), req->num_mm_tokens,
                    req->temperature, req->top_p, req->top_k,
                    enable_dspark, nullptr, &req->cancelled)
                : eng->prefill(
                    sid, rem_ptr, rem_len,
                    req->temperature, req->top_p, req->top_k,
                    enable_dspark, nullptr, ckpt_local, &req->cancelled);

            // Reclaim multimodal BF16 embedding host buffer immediately after prefill!
            if (is_mm) {
                std::vector<uint16_t>().swap(req->mm_embeds_bf16);
                std::vector<int32_t>().swap(req->mm_positions);
            }

            if (req->cancelled.load(std::memory_order_relaxed)) {
                StreamEvent done;
                done.type = StreamEvent::DONE;
                done.prompt_tokens = plen;
                done.cached_tokens = cached;
                done.gen_tokens = 0;
                done.finish_length = false;
                req->push_event(done);
                sync_stats();
                continue;
            }

            ActiveSlot sl;
            sl.slot_id = sid;
            sl.span = sp;
            sl.kv_limit = kv_lim;
            sl.req = req;
            sl.prompt_tokens = plen;
            sl.cached_tokens = cached;
            sl.gen_tokens = 0;
            sl.last_tok = first_tok;
            sl.dspark_ready = enable_dspark;

            // Emit token 0 to SSE BEFORE committing prefix/exact checkpoints -> zero TTFT tax!
            bool done_now = handle_tokens(sl, &first_tok, 1);
            if (!is_mm && ckpt_local > 0u) {
                invalidate_exact_if_overlaps(span_mask(save_pbase, save_span));
                eng->commit_prefix_checkpoint(sid, save_pbase, save_len);
                prefix_slot = save_pbase;
                prefix_span = save_span;
                prefix_tokens.assign(pids.begin(), pids.begin() + save_len);
            }
            if (!is_mm && plen >= 512u) {
                eng->save_exact_snapshot(sid);
                exact_tokens = pids;
                exact_owner_slot = sid;
                exact_owner_span = sp;
                exact_first_tok = (req->temperature <= 0.0f) ? first_tok : ((const uint32_t*)eng->argmax_buf.cpu_ptr)[0];
                exact_valid = true;
                exact_step1_valid = false;
                exact_step1_toks.clear();
            }
            sync_stats();
            if (!done_now) {
                active[sid] = std::move(sl);
            }
        }
    }

    void run() {
        // Pin the C++ GPU worker thread directly to Apple Silicon P-Core USER_INTERACTIVE QoS!
        mm_set_qos_interactive();
        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            // Reap cancelled streams
            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) active.erase(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                ActiveSlot& sl = it->second;
                if (sl.kv_limit > 0u && eng->slot_pos[sid] + 16u >= sl.kv_limit) {
                    sl.dspark_ready = false;
                }
                bool capture_step1 = (exact_valid && !exact_step1_valid &&
                                      sid == exact_owner_slot && sl.gen_tokens == 1u &&
                                      sl.req->temperature <= 0.0f && sl.req->stop_strings.empty());
                if (enable_dspark && sl.dspark_ready) {
                    auto em = eng->decode_step_dspark(
                        sid, sl.last_tok, sl.req->temperature, sl.req->top_p, sl.req->top_k
                    );
                    sync_stats();
                    bool done_now = (em.empty() || handle_tokens(sl, em.data(), (int)em.size()));
                    if (capture_step1 && !em.empty()) {
                        eng->save_exact_step1_snapshot(sid);
                        exact_step1_toks.clear();
                        exact_step1_toks.push_back(exact_first_tok);
                        exact_step1_toks.insert(exact_step1_toks.end(), em.begin(), em.end());
                        exact_step1_pos = eng->slot_pos[sid];
                        exact_step1_valid = true;
                    }
                    if (done_now) {
                        active.erase(sid);
                    }
                } else {
                    uint32_t nt = eng->decode_step_ar(
                        sid, sl.last_tok, sl.req->temperature, sl.req->top_p, sl.req->top_k, false
                    );
                    sync_stats();
                    bool done_now = handle_tokens(sl, &nt, 1);
                    if (capture_step1) {
                        eng->save_exact_step1_snapshot(sid);
                        exact_step1_toks = {exact_first_tok, nt};
                        exact_step1_pos = eng->slot_pos[sid];
                        exact_step1_valid = true;
                    }
                    if (done_now) {
                        active.erase(sid);
                    }
                }
            } else {
                uint32_t sids[MAX_ACTIVE_CAP], toks[MAX_ACTIVE_CAP];
                float temps[MAX_ACTIVE_CAP], topps[MAX_ACTIVE_CAP];
                int topks[MAX_ACTIVE_CAP];
                uint32_t n_act = 0;
                bool all_dsp = enable_dspark;
                for (auto& kv : active) {
                    if (n_act >= max_active) break;
                    if (kv.second.kv_limit > 0u && eng->slot_pos[kv.first] + 16u >= kv.second.kv_limit) {
                        kv.second.dspark_ready = false;
                    }
                    sids[n_act]  = kv.first;
                    toks[n_act]  = kv.second.last_tok;
                    temps[n_act] = kv.second.req->temperature;
                    topps[n_act] = kv.second.req->top_p;
                    topks[n_act] = kv.second.req->top_k;
                    if (!kv.second.dspark_ready) all_dsp = false;
                    n_act++;
                }
                if (all_dsp) {
                    uint32_t em[MAX_ACTIVE_CAP][8] = {};
                    uint32_t cnt[MAX_ACTIVE_CAP] = {};
                    eng->decode_step_dspark_batch(sids, toks, n_act, temps, topps, topks, em, cnt);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = sids[i];
                        auto& sl = active[sid];
                        if (handle_tokens(sl, em[i], (int)cnt[i])) {
                            active.erase(sid);
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < n_act; ++i) active[sids[i]].dspark_ready = false;
                    uint32_t out_toks[MAX_ACTIVE_CAP] = {};
                    eng->decode_step_batch(sids, toks, n_act, temps, topps, topks, out_toks);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = sids[i];
                        auto& sl = active[sid];
                        if (handle_tokens(sl, &out_toks[i], 1)) {
                            active.erase(sid);
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Inkling2Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    std::unique_ptr<mm_sidecar::Client> mm_client;
    std::string model_id = "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality";
    bool enable_dspark = true;
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

static constexpr size_t MAX_HTTP_BODY_BYTES = 256ull * 1024ull * 1024ull; // 256 MiB (>= 128 MiB for multi-image + 1M prompts!)

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
    bool payload_too_large = false;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    req.payload_too_large = false;
    size_t hdr_end = std::string::npos;
    std::vector<char> tmp(65536);
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
        if (r <= 0) return false;
        buf.append(tmp.data(), (size_t)r);
        if (buf.size() > 256 * 1024) return false; // 256 KiB header cap
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return false;
                buf.append(tmp.data(), (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                    if (r <= 0) return false;
                    buf.append(tmp.data(), (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (req.body.size() + csz > MAX_HTTP_BODY_BYTES) {
                req.payload_too_large = true;
                req.keep_alive = false;
                return true;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return false;
                buf.append(tmp.data(), (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY_BYTES) {
            req.payload_too_large = true;
            req.keep_alive = false;
            return true;
        }
        req.body.reserve(content_length);
        if (!buf.empty()) {
            size_t take = std::min(buf.size(), content_length);
            req.body.append(buf, 0, take);
            buf.erase(0, take);
        }
        while (req.body.size() < content_length) {
            size_t want = std::min(tmp.size(), content_length - req.body.size());
            ssize_t r = ::recv(fd, tmp.data(), want, 0);
            if (r <= 0) return false;
            req.body.append(tmp.data(), (size_t)r);
        }
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc) {
    double tot_ms = sc->worker->st_total_ms.load(std::memory_order_relaxed);
    double b0_ms  = sc->worker->st_bank0_ms.load(std::memory_order_relaxed);
    double b1_ms  = sc->worker->st_bank1_ms.load(std::memory_order_relaxed);
    double pr_ms  = sc->worker->st_prop_ms.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_acc.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_prop.load(std::memory_order_relaxed);
    double pct    = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    bool mm_up    = sc->mm_client && sc->mm_client->is_running();
    char buf[1024];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"model\":\"%s\",\"engine\":\"inkling-2-mini-mtplx-metal\","
        "\"drafter\":\"%s\",\"max_ctx\":%u,\"unit_global_ctx\":%u,\"pool_pos\":%u,\"max_slots\":%u,"
        "\"dspark\":%s,\"multimodal\":true,\"inputs\":[\"text\",\"image\"],\"mm_sidecar_running\":%s,"
        "\"stats\":{\"total_ms\":%.2f,\"bank0_ms\":%.2f,\"bank1_ms\":%.2f,"
        "\"dspark_prop_ms\":%.2f,\"draft_accepted\":%llu,\"draft_proposed\":%llu,\"accept_pct\":%.2f}}",
        json_escape(sc->model_id).c_str(),
        sc->eng->drafter_name(), sc->eng->max_global_ctx, sc->eng->unit_global_ctx,
        sc->eng->global_pool_pos, sc->eng->n_slots,
        sc->enable_dspark ? "true" : "false",
        mm_up ? "true" : "false",
        tot_ms, b0_ms, b1_ms, pr_ms, (unsigned long long)acc, (unsigned long long)prop, pct);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[512];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"inkling-2-mini-mtplx-metal\"}]}",
        json_escape(sc->model_id).c_str(), now);
    return std::string(buf);
}

static bool check_stop_hit(const std::string& tail, const std::vector<std::string>& stops) {
    for (const auto& st : stops) {
        if (tail.size() >= st.size() && tail.compare(tail.size() - st.size(), st.size(), st) == 0) {
            return true;
        }
    }
    return false;
}

// Parse tool call JSON produced by Inkling-2: {"name":"...","args":{...}}
// Also handles prefix-leaked form: func_name{"name":"func_name","args":{...}}
static void extract_fallback_inkling_tool_calls(std::string& content, std::vector<std::string>& out_calls) {
    if (!out_calls.empty() || content.empty()) return;
    size_t pos = 0;
    std::string cleaned;
    bool found_any = false;
    while (pos < content.size()) {
        size_t lb = content.find("{\"name\"", pos);
        if (lb == std::string::npos) {
            cleaned.append(content, pos, std::string::npos);
            break;
        }
        int depth = 0;
        bool in_s = false;
        size_t end = lb;
        while (end < content.size()) {
            char c = content[end++];
            if (in_s) {
                if (c == '\\' && end < content.size()) ++end;
                else if (c == '"') in_s = false;
            } else {
                if (c == '"') in_s = true;
                else if (c == '{') ++depth;
                else if (c == '}' && --depth == 0) break;
            }
        }
        if (depth != 0) {
            cleaned.append(content, pos, std::string::npos);
            break;
        }
        std::string obj = content.substr(lb, end - lb);
        if (obj.find("\"args\"") == std::string::npos && obj.find("\"arguments\"") == std::string::npos) {
            cleaned.append(content, pos, end - pos);
            pos = end;
            continue;
        }
        // Check if immediately preceded by tool name identifier (e.g. get_weather{"name":"get_weather",...})
        size_t cut_start = lb;
        std::string fn_name;
        size_t np = obj.find("\"name\"");
        if (np != std::string::npos) {
            size_t col = obj.find(':', np);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(obj, p);
                BpeDetokenizer::parse_json_string(obj, p, fn_name);
            }
        }
        if (!fn_name.empty() && lb >= pos + fn_name.size() &&
            content.compare(lb - fn_name.size(), fn_name.size(), fn_name) == 0) {
            cut_start = lb - fn_name.size();
        }
        cleaned.append(content, pos, cut_start - pos);
        out_calls.push_back(std::move(obj));
        found_any = true;
        pos = end;
    }
    if (found_any) content = std::move(cleaned);
}

static std::string format_tool_calls_json(const std::vector<std::string>& raw_calls, bool is_stream = false) {
    std::string out = "[";
    for (size_t i = 0; i < raw_calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        const std::string& rc = raw_calls[i];
        std::string name;
        std::string args = "{}";
        size_t np = rc.find("\"name\"");
        if (np != std::string::npos) {
            size_t col = rc.find(':', np);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(rc, p);
                BpeDetokenizer::parse_json_string(rc, p, name);
            }
        }
        size_t ap = rc.find("\"args\"");
        if (ap == std::string::npos) ap = rc.find("\"arguments\"");
        if (ap != std::string::npos) {
            size_t col = rc.find(':', ap);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(rc, p);
                if (p < rc.size() && rc[p] == '{') {
                    int depth = 0;
                    bool in_s = false;
                    size_t end = p;
                    while (end < rc.size()) {
                        char c = rc[end++];
                        if (in_s) {
                            if (c == '\\' && end < rc.size()) ++end;
                            else if (c == '"') in_s = false;
                        } else {
                            if (c == '"') in_s = true;
                            else if (c == '{') ++depth;
                            else if (c == '}' && --depth == 0) break;
                        }
                    }
                    args = rc.substr(p, end - p);
                }
            }
        }
        out.append("{");
        if (is_stream) out.append("\"index\":").append(std::to_string(i)).append(",");
        out.append("\"id\":\"").append(gen_hex_id("call_", 12))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(name)).append("\",\"arguments\":\"")
           .append(json_escape(args)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct TokGuard {
    NativeEngineWorker* w;
    bool active = true;
    explicit TokGuard(NativeEngineWorker* wk, bool already_counted = false) : w(wk) {
        if (!already_counted) w->begin_tokenize();
    }
    void done() { if (active) { active = false; w->end_tokenize(); } }
    ~TokGuard() { done(); }
};

static bool parse_include_usage_flag(const std::string& raw_body) {
    size_t p = raw_body.find("\"include_usage\"");
    if (p == std::string::npos) return false;
    p = raw_body.find(':', p + 15);
    if (p == std::string::npos) return false;
    ++p;
    BpeDetokenizer::skip_ws(raw_body, p);
    return p + 4 <= raw_body.size() && raw_body.compare(p, 4, "true") == 0;
}

static bool has_json_key(const std::string& body, const char* key) {
    std::string needle;
    needle.reserve(std::strlen(key) + 2);
    needle.push_back('"');
    needle.append(key);
    needle.push_back('"');
    size_t pos = 0;
    while ((pos = body.find(needle, pos)) != std::string::npos) {
        if (pos > 0 && body[pos - 1] == '\\') { pos += needle.size(); continue; }
        size_t p = pos + needle.size();
        BpeDetokenizer::skip_ws(body, p);
        if (p < body.size() && body[p] == ':') return true;
        pos += needle.size();
    }
    return false;
}

// Match text-only tokenizer_helper.py contract on /v1/chat/completions & /v1/messages:
// Inkling-2's chat_template.jinja defaults to reasoning_effort=0.9 (high thinking) when omitted,
// which can burn small max_tokens budgets inside <|content_thinking|> and return empty content.
// Unless the caller explicitly sets thinking/enable_thinking/reasoning_effort/reasoning,
// inject "enable_thinking":false so mm-sidecar renders reasoning_effort="none".
static std::string_view maybe_inject_mm_default_thinking_off(const std::string& raw_body, std::string& scratch) {
    if (has_json_key(raw_body, "thinking") ||
        has_json_key(raw_body, "enable_thinking") ||
        has_json_key(raw_body, "reasoning_effort") ||
        has_json_key(raw_body, "reasoning")) {
        return raw_body;
    }
    size_t lb = raw_body.find('{');
    if (lb == std::string::npos) return raw_body;
    scratch.clear();
    scratch.reserve(raw_body.size() + 28);
    scratch.append(raw_body, 0, lb + 1);
    scratch.append("\"enable_thinking\":false,");
    scratch.append(raw_body, lb + 1, std::string::npos);
    return scratch;
}

static bool send_ctx_limit_400(int fd, uint32_t prompt_len, uint32_t max_ctx, bool keep_alive) {
    char msg[256];
    snprintf(msg, sizeof(msg),
        "{\"error\":{\"message\":\"Prompt length (%u tokens) exceeds or equals model max_ctx (%u tokens).\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
        prompt_len, max_ctx);
    return send_http_json(fd, 400, "Bad Request", msg, keep_alive);
}

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req, bool has_tok = false) {
    TokGuard tg(sc->worker, has_tok);
    auto greq = std::make_shared<GenRequest>();
    bool stream = false;
    bool include_usage = false;
    std::string req_model;

    if (mm_sidecar::has_multimodal_content(req.body)) {
        // Release text-only TokenizerPool batching guard immediately so vision encoding never stalls text bursts!
        tg.done();
        if (!sc->mm_client) {
            return send_http_json(fd, 500, "Internal Server Error",
                "{\"error\":{\"message\":\"multimodal sidecar client not initialized\",\"type\":\"server_error\"}}",
                req.keep_alive);
        }
        std::string mm_body_scratch;
        std::string_view mm_send_body = maybe_inject_mm_default_thinking_off(req.body, mm_body_scratch);
        mm_sidecar::MMResult mm = sc->mm_client->encode_raw_request(mm_send_body, "/v1/chat/completions");
        if (!mm.ok) {
            return send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"" + json_escape(mm.error) + "\",\"type\":\"invalid_request_error\"}}",
                req.keep_alive);
        }
        if (mm.seq_len == 0u) {
            return send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"multimodal encoder returned empty prompt\",\"type\":\"invalid_request_error\"}}",
                req.keep_alive);
        }
        if (mm.num_mm_tokens > 0u && mm.hidden_size != ink2::H) {
            return send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"multimodal hidden_size mismatch\",\"type\":\"invalid_request_error\"}}",
                req.keep_alive);
        }
        if (mm.seq_len >= sc->eng->max_global_ctx) {
            return send_ctx_limit_400(fd, mm.seq_len, sc->eng->max_global_ctx, req.keep_alive);
        }
        greq->prompt_ids.resize(mm.seq_len);
        for (uint32_t i = 0u; i < mm.seq_len; ++i) {
            greq->prompt_ids[i] = (mm.input_ids[i] >= 0) ? (uint32_t)mm.input_ids[i] : 0u;
        }
        greq->mm_positions   = std::move(mm.mm_positions);
        greq->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
        greq->num_mm_tokens  = mm.num_mm_tokens;
        stream        = mm.parsed.stream;
        include_usage = parse_include_usage_flag(req.body);
        req_model     = std::move(mm.parsed.model);
        int max_avail = (int)(sc->eng->max_global_ctx - mm.seq_len);
        greq->max_tokens   = std::clamp(mm.parsed.max_tokens, 1, max_avail);
        greq->temperature  = mm.parsed.temperature;
        greq->top_p        = mm.parsed.top_p;
        greq->top_k        = mm.parsed.top_k;
        greq->seed         = mm.parsed.has_seed
            ? mm.parsed.seed
            : ((mm.parsed.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull);
        greq->stop_strings = std::move(mm.parsed.stop_strings);
    } else {
        ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "openai");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
        }
        if (pp.ids.size() >= sc->eng->max_global_ctx) {
            return send_ctx_limit_400(fd, (uint32_t)pp.ids.size(), sc->eng->max_global_ctx, req.keep_alive);
        }
        int max_avail = (int)(sc->eng->max_global_ctx - (uint32_t)pp.ids.size());
        greq->prompt_ids   = std::move(pp.ids);
        greq->max_tokens   = std::clamp(pp.max_tokens, 1, max_avail);
        greq->temperature  = pp.temperature;
        greq->top_p        = pp.top_p;
        greq->top_k        = pp.top_k;
        greq->seed         = pp.seed;
        greq->stop_strings = std::move(pp.stop_strings);
        stream             = pp.stream;
        include_usage      = pp.include_usage;
        req_model          = std::move(pp.model);
    }
    sc->worker->submit(greq);
    tg.done();

    std::string req_id = gen_hex_id("chatcmpl-", 16);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_id : req_model);

    InklingTokenState tstate;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string content_tail;
        bool first_delta = true;
        StreamEvent ev;
        while (true) {
            int rc = greq->pop_event_timeout(ev, 10000);
            if (rc == 0) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string dt, dc;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    dt.clear(); dc.clear();
                    tstate.feed(ev.toks[i], *sc->detok, dt, dc);
                    if (!dt.empty() || !dc.empty()) {
                        sse_batch.append("data: {\"id\":\"").append(req_id)
                                 .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
                                 .append(std::to_string(created)).append(",\"model\":\"")
                                 .append(esc_model).append("\",\"choices\":[{\"index\":0,\"delta\":{");
                        bool need_comma = false;
                        if (first_delta) {
                            sse_batch.append("\"role\":\"assistant\"");
                            need_comma = true;
                            first_delta = false;
                        }
                        if (!dt.empty()) {
                            if (need_comma) sse_batch.push_back(',');
                            sse_batch.append("\"reasoning_content\":\"").append(json_escape(dt)).append("\"");
                            need_comma = true;
                        }
                        if (!dc.empty()) {
                            if (need_comma) sse_batch.push_back(',');
                            sse_batch.append("\"content\":\"").append(json_escape(dc)).append("\"");
                        }
                        sse_batch.append("},\"finish_reason\":null}]}\n\n");
                        if (!dc.empty() && !greq->stop_strings.empty()) {
                            content_tail.append(dc);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            if (check_stop_hit(content_tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string dt, dc;
                tstate.finalize(dt, dc);
                if (!dt.empty() || !dc.empty()) {
                    std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model + "\",\"choices\":[{\"index\":0,\"delta\":{";
                    if (!dt.empty()) f.append("\"reasoning_content\":\"").append(json_escape(dt)).append("\"");
                    if (!dt.empty() && !dc.empty()) f.push_back(',');
                    if (!dc.empty()) f.append("\"content\":\"").append(json_escape(dc)).append("\"");
                    f.append("},\"finish_reason\":null}]}\n\n");
                    if (!send_chunk(fd, f)) return false;
                }
                break;
            }
        }
        if (!tstate.completed_tool_jsons.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" +
                format_tool_calls_json(tstate.completed_tool_jsons, true) + "},\"finish_reason\":null}]}\n\n";
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        std::string fin;
        fin.reserve(384);
        fin.append("data: {\"id\":\"").append(req_id)
           .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
           .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
           .append("\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"")
           .append(finish_reason).append("\"}]");
        if (include_usage) {
            fin.append(",\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
               .append(",\"completion_tokens\":").append(std::to_string(gt))
               .append(",\"total_tokens\":").append(std::to_string(pt + gt))
               .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}");
        }
        fin.append("}\n\ndata: [DONE]\n\n");
        if (!send_chunk(fd, fin)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming OpenAI
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                tstate.feed(ev.toks[i], *sc->detok, reasoning_acc, content_acc);
                if (!greq->stop_strings.empty() && check_stop_hit(content_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            tstate.finalize(reasoning_acc, content_acc);
            break;
        }
    }
    extract_fallback_inkling_tool_calls(content_acc, tstate.completed_tool_jsons);
    if (!tstate.completed_tool_jsons.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!tstate.completed_tool_jsons.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(tstate.completed_tool_jsons));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req, bool has_tok = false) {
    TokGuard tg(sc->worker, has_tok);
    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "completions");
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (pp.ids.size() >= sc->eng->max_global_ctx) {
        return send_ctx_limit_400(fd, (uint32_t)pp.ids.size(), sc->eng->max_global_ctx, req.keep_alive);
    }
    int max_avail = (int)(sc->eng->max_global_ctx - (uint32_t)pp.ids.size());

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = std::clamp(pp.max_tokens, 1, max_avail);
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);
    tg.done();

    std::string req_id = gen_hex_id("cmpl-", 16);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.model.empty() ? sc->model_id : pp.model);

    StreamDetok detok;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string tail;
        StreamEvent ev;
        while (true) {
            int rc = greq->pop_event_timeout(ev, 10000);
            if (rc == 0) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    if (ev.toks[i] >= 200000u) continue;
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        sse_batch.append("data: {\"id\":\"").append(req_id)
                                 .append("\",\"object\":\"text_completion\",\"created\":")
                                 .append(std::to_string(created)).append(",\"model\":\"")
                                 .append(esc_model).append("\",\"choices\":[{\"index\":0,\"text\":\"")
                                 .append(json_escape(d)).append("\",\"finish_reason\":null}]}\n\n");
                        if (!greq->stop_strings.empty()) {
                            tail.append(d);
                            if (tail.size() > 256) tail.erase(0, tail.size() - 256);
                            if (check_stop_hit(tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty() && !send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                break;
            }
        }
        std::string fin = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + esc_model +
            "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + finish_reason +
            "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
            ",\"completion_tokens\":" + std::to_string(gt) +
            ",\"total_tokens\":" + std::to_string(pt + gt) + "}}\n\ndata: [DONE]\n\n";
        if (!send_chunk(fd, fin)) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                if (ev.toks[i] >= 200000u) continue;
                text_acc.append(detok.push_bytes(sc->detok->bytes_of(ev.toks[i])));
                if (!greq->stop_strings.empty() && check_stop_hit(text_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body = "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
        std::to_string(created) + ",\"model\":\"" + esc_model +
        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(text_acc) +
        "\",\"finish_reason\":\"" + finish_reason +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
        ",\"completion_tokens\":" + std::to_string(gt) +
        ",\"total_tokens\":" + std::to_string(pt + gt) + "}}";
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req, bool has_tok = false) {
    TokGuard tg(sc->worker, has_tok);
    auto greq = std::make_shared<GenRequest>();
    bool stream = false;
    std::string req_model;

    if (mm_sidecar::has_multimodal_content(req.body)) {
        tg.done();
        if (!sc->mm_client) {
            return send_http_json(fd, 500, "Internal Server Error",
                "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"multimodal sidecar client not initialized\"}}",
                req.keep_alive);
        }
        std::string mm_body_scratch;
        std::string_view mm_send_body = maybe_inject_mm_default_thinking_off(req.body, mm_body_scratch);
        mm_sidecar::MMResult mm = sc->mm_client->encode_raw_request(mm_send_body, "/v1/messages");
        if (!mm.ok) {
            return send_http_json(fd, 400, "Bad Request",
                "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + json_escape(mm.error) + "\"}}",
                req.keep_alive);
        }
        if (mm.seq_len == 0u || (mm.num_mm_tokens > 0u && mm.hidden_size != ink2::H)) {
            return send_http_json(fd, 400, "Bad Request",
                "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"invalid multimodal prompt or hidden_size\"}}",
                req.keep_alive);
        }
        if (mm.seq_len >= sc->eng->max_global_ctx) {
            return send_ctx_limit_400(fd, mm.seq_len, sc->eng->max_global_ctx, req.keep_alive);
        }
        greq->prompt_ids.resize(mm.seq_len);
        for (uint32_t i = 0u; i < mm.seq_len; ++i) {
            greq->prompt_ids[i] = (mm.input_ids[i] >= 0) ? (uint32_t)mm.input_ids[i] : 0u;
        }
        greq->mm_positions   = std::move(mm.mm_positions);
        greq->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
        greq->num_mm_tokens  = mm.num_mm_tokens;
        stream    = mm.parsed.stream;
        req_model = std::move(mm.parsed.model);
        int max_avail = (int)(sc->eng->max_global_ctx - mm.seq_len);
        greq->max_tokens   = std::clamp(mm.parsed.max_tokens, 1, max_avail);
        greq->temperature  = mm.parsed.temperature;
        greq->top_p        = mm.parsed.top_p;
        greq->top_k        = mm.parsed.top_k;
        greq->seed         = mm.parsed.has_seed
            ? mm.parsed.seed
            : ((mm.parsed.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull);
        greq->stop_strings = std::move(mm.parsed.stop_strings);
    } else {
        ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic");
        if (!pp.ok) {
            return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
        }
        if (pp.ids.size() >= sc->eng->max_global_ctx) {
            return send_ctx_limit_400(fd, (uint32_t)pp.ids.size(), sc->eng->max_global_ctx, req.keep_alive);
        }
        int max_avail = (int)(sc->eng->max_global_ctx - (uint32_t)pp.ids.size());
        greq->prompt_ids   = std::move(pp.ids);
        greq->max_tokens   = std::clamp(pp.max_tokens, 1, max_avail);
        greq->temperature  = pp.temperature;
        greq->top_p        = pp.top_p;
        greq->top_k        = pp.top_k;
        greq->seed         = pp.seed;
        greq->stop_strings = std::move(pp.stop_strings);
        stream             = pp.stream;
        req_model          = std::move(pp.model);
    }
    sc->worker->submit(greq);
    tg.done();

    std::string msg_id = gen_hex_id("msg_", 16);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_id : req_model);

    InklingTokenState tstate;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
            std::to_string(pt) + ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1; // 0 = thinking, 1 = text
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            int rc = greq->pop_event_timeout(ev, 10000);
            if (rc == 0) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                auto emit_block = [&](int btype, const std::string& delta_str) {
                    if (delta_str.empty()) return;
                    if (btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(delta_str)).append("\"}}\n\n");
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string dt, dc;
                    tstate.feed(ev.toks[i], *sc->detok, dt, dc);
                    if (!dt.empty()) emit_block(0, dt);
                    if (!dc.empty()) {
                        emit_block(1, dc);
                        if (!greq->stop_strings.empty()) {
                            content_tail.append(dc);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            if (check_stop_hit(content_tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming Anthropic
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                tstate.feed(ev.toks[i], *sc->detok, reasoning_acc, content_acc);
                if (!greq->stop_strings.empty() && check_stop_hit(content_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            tstate.flush_current(reasoning_acc, content_acc);
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc, bool has_accept_tok) {
    struct AcceptTokGuard {
        NativeEngineWorker* w;
        bool owns;
        bool take() { bool v = owns; owns = false; return v; }
        void release() { if (owns) { owns = false; w->end_tokenize(); } }
        ~AcceptTokGuard() { release(); }
    } atg{sc->worker, has_accept_tok};
    sc->worker->on_conn_open();
    struct ConnGuard { NativeEngineWorker* w; ~ConnGuard() { w->on_conn_close(); } } cg{sc->worker};
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        if (req.payload_too_large) {
            atg.release();
            send_http_json(fd, 413, "Payload Too Large",
                "{\"error\":{\"message\":\"Request body exceeds 256 MiB limit.\",\"type\":\"invalid_request_error\"}}",
                false);
            break;
        }
        bool ok = false;
        if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
            atg.release();
            ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            atg.release();
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req, atg.take());
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req, atg.take());
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req, atg.take());
        } else {
            atg.release();
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    const char* env_model = getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = getenv("INK2_MODEL_DIR");
    std::string model_dir = env_model ? std::string(env_model)
        : (std::string(getenv("HOME") ? getenv("HOME") : ".") + "/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality");
    const char* env_mid = getenv("MODEL_ID");
    if (!env_mid || !env_mid[0]) env_mid = getenv("INK2_MODEL_ID");
    std::string model_id = env_mid ? std::string(env_mid) : "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality";
    const char* env_host = getenv("HOST");
    if (!env_host || !env_host[0]) env_host = getenv("INK2_HOST");
    std::string host = env_host ? std::string(env_host) : "0.0.0.0";
    const char* env_port = getenv("PORT");
    if (!env_port || !env_port[0]) env_port = getenv("INK2_PORT");
    int port = env_port ? atoi(env_port) : 8120;
    const char* env_k = getenv("DRAFT_K");
    if (!env_k || !env_k[0]) env_k = getenv("INK2_DRAFT_K");
    int draft_k = env_k ? atoi(env_k) : 7;
    bool enable_dspark = !(getenv("INK2_NO_DSPARK") && atoi(getenv("INK2_NO_DSPARK")) != 0);
    bool use_q4_head   = !(getenv("INK2_BF16_HEAD") && atoi(getenv("INK2_BF16_HEAD")) != 0);
    bool use_bayes_pruner = true;
    bool use_q4_markov = false;
    std::string repo_dir = ".";
    std::string metallib;
    std::string py_bin_arg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--model-id" || a == "--model-name") model_id = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--draft-k") draft_k = atoi(next().c_str());
        else if (a == "--no-dspark") enable_dspark = false;
        else if (a == "--bf16-head") use_q4_head = false;
        else if (a == "--no-bayes-pruner") use_bayes_pruner = false;
        else if (a == "--q4-markov") use_q4_markov = true;
        else if (a == "--q4-df2-head") setenv("INK_DF2_BF16_HEAD", "0", 1);
        else if (a == "--drafter") setenv("INK_DRAFTER", next().c_str(), 1);
        else if (a == "--dflash2-dir") setenv("INK_DFLASH2_DIR", next().c_str(), 1);
        else if (a == "--max-ctx") setenv("INK_MAX_CTX", next().c_str(), 1);
        else if (a == "--metallib") metallib = next();
        else if (a == "--repo-dir") repo_dir = next();
        else if (a == "--python") py_bin_arg = next();
        else if (a == "--max-tree-br") setenv("INK_MAX_TREE_BR", next().c_str(), 1);
        else if (a == "--max-tree-b") setenv("INK_MAX_TREE_B", next().c_str(), 1);
        else if (a == "--c4-max-m") setenv("INK_C4_MAX_M", next().c_str(), 1);
        else if (a == "--c8-max-m") setenv("INK_C8_MAX_M", next().c_str(), 1);
        else if (a == "--no-ngram") setenv("INK_NGRAM", "0", 1);
        else if (a == "--tree-penalty-ms") setenv("INK_TREE_PENALTY_MS", next().c_str(), 1);
    }

    if (metallib.empty()) {
        metallib = repo_dir + "/metal/kernels_inkling2.metal";
    }

    auto t0 = std::chrono::steady_clock::now();

    // Parallel Cold Start: start tokenizer_helper.py + load native BpeDetokenizer concurrently with GPU weight load!
    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::string py_bin = py_bin_arg.empty() ? (repo_dir + "/.venv/bin/python") : py_bin_arg;
    std::string helper_py = repo_dir + "/tokenizer_helper.py";
    std::atomic<bool> detok_ok{false}, tok_ok{false};
    std::thread tok_thr([&]() {
        tok_ok.store(tok_client.start(py_bin, helper_py, model_dir));
    });
    std::thread detok_thr([&]() {
        detok_ok.store(detok.load(model_dir + "/tokenizer.json"));
    });

    Inkling2Engine eng;
    bool eng_ok = eng.init(model_dir, metallib, enable_dspark);
    detok_thr.join();
    tok_thr.join();
    if (!detok_ok.load()) {
        fprintf(stderr, "[http] FATAL: failed to load tokenizer.json from %s\n", model_dir.c_str());
        return 1;
    }
    if (!tok_ok.load()) {
        fprintf(stderr, "[http] FATAL: failed to start tokenizer_helper.py\n");
        return 1;
    }
    if (!eng_ok) {
        fprintf(stderr, "[http] FATAL: engine init failed\n");
        return 1;
    }
    eng.draft_k = draft_k;
    eng.use_q4_draft_head = use_q4_head;
    eng.use_bayes_pruner = use_bayes_pruner;
    eng.use_q4_markov = use_q4_markov;

    NativeEngineWorker worker;
    worker.start(&eng, enable_dspark);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    {
        // Lazy persistent MLX vision sidecar (spawns ONLY on first multimodal request -> +0 ms boot, +0 GiB RSS!)
        mm_sidecar::Config mm_cfg;
        mm_cfg.model_dir = model_dir;
        sc.mm_client = std::make_unique<mm_sidecar::Client>(mm_cfg);
    }
    sc.model_id = model_id;
    sc.enable_dspark = enable_dspark;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 256) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[inkling2-mtplx-http] Ready on http://%s:%d in %.2fs (drafter=%s, max_ctx=%u, unit_ctx=%u, max_slots=%u, draft_k=%d, vision=lazy-mm-sidecar)\n",
            host.c_str(), port, ready_s, eng.drafter_name(), eng.max_global_ctx, eng.unit_global_ctx, eng.n_slots, draft_k);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        worker.inflight_tok.fetch_add(1u, std::memory_order_acq_rel);
        std::thread(handle_client, cfd, &sc, true).detach();
    }

    worker.shutdown();
    sc.mm_client.reset();
    tok_client.stop();
    eng.shutdown();
    return 0;
}
