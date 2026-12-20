#pragma once

// src/server/server_internal.hpp — Internal HTTP/1.1 + SSE & OpenAI router declarations.

#include "armature/engine.hpp"
#include "armature/server.hpp"
#include "armature/tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace armature::server {

using ParserFactory = StreamParserFactory;

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
    bool        keep_alive = true;
};

struct HttpResponse {
    int         status       = 200;
    std::string content_type = "application/json; charset=utf-8";
    std::string body;
    std::vector<std::pair<std::string, std::string>> extra_headers;
};

class SseWriter {
public:
    SseWriter(int fd, std::shared_ptr<std::atomic<bool>> cancel_flag, bool keep_alive);

    bool begin_sse();
    bool write_sse_data(std::string_view json_payload);
    bool write_raw_chunks(std::string_view raw_chunked_wire, bool marks_finished = false);

    static void append_sse_chunk(std::string_view json_payload, std::string* out_wire);
    static void append_sse_chunk3(std::string_view head, std::string_view mid, std::string_view tail,
                                  std::string* out_wire);
    static void append_done_chunk(std::string* out_wire);

    bool finish_sse();
    bool send_plain_response(const HttpResponse& resp);

    bool headers_sent() const noexcept { return headers_sent_.load(std::memory_order_acquire); }
    bool disconnected() const noexcept { return disconnected_.load(std::memory_order_acquire); }
    std::shared_ptr<std::atomic<bool>> cancel_flag() const noexcept { return cancel_flag_; }

private:
    bool send_all_locked(const char* data, size_t len);

    int                                fd_ = -1;
    std::shared_ptr<std::atomic<bool>> cancel_flag_;
    bool                               keep_alive_ = true;
    std::atomic<bool>                  headers_sent_{false};
    std::atomic<bool>                  finished_{false};
    std::atomic<bool>                  disconnected_{false};
    mutable std::mutex                 write_mu_;
};

bool     http_fast_path_enabled() noexcept;
uint32_t http_reading_requests() noexcept;
int64_t  http_last_activity_ns() noexcept;

using RequestHandler = std::function<void(const HttpRequest& req,
                                          SseWriter* writer,
                                          HttpResponse* out_resp,
                                          bool* handled_via_writer)>;

class HttpServer {
public:
    HttpServer(HttpServerConfig cfg, RequestHandler handler);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    Status   start();
    void     stop();
    uint16_t bound_port() const noexcept;
    bool     is_running() const noexcept;
    uint32_t active_connections() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class OpenAiApiHandler {
public:
    OpenAiApiHandler(Engine& engine,
                     const Tokenizer& tokenizer,
                     const ChatTemplateRenderer& chat_template,
                     ParserFactory parser_factory,
                     ServerLaunchMeta launch_meta = {});

    void set_active_connections_source(std::function<uint32_t()> fn) {
        active_conns_fn_ = std::move(fn);
    }

    void handle(const HttpRequest& req,
                SseWriter* writer,
                HttpResponse* out_resp,
                bool* handled_via_writer);

private:
    struct BurstScopeGuard;
    struct CoalescedSubmitItem;
    void handle_health(HttpResponse* resp);
    void handle_models(HttpResponse* resp);
    void handle_metrics(HttpResponse* resp);
    void handle_slots(HttpResponse* resp);
    void handle_server_info(HttpResponse* resp);
    void handle_props(HttpResponse* resp);
    void handle_version(HttpResponse* resp);
    void handle_chat_completions(const HttpRequest& req,
                                 SseWriter* writer,
                                 HttpResponse* resp,
                                 bool* handled_via_writer);
    void handle_completions(const HttpRequest& req,
                            SseWriter* writer,
                            HttpResponse* resp,
                            bool* handled_via_writer);

    std::unique_ptr<StreamDeltaParser> make_parser(bool starts_in_reasoning) const;
    std::string                        resolved_model_family(const ServerInfo& info) const;
    uint32_t                           resolved_bundle_format_version(const ServerInfo& info) const;

    Engine&                     engine_;
    const Tokenizer&            tokenizer_;
    const ChatTemplateRenderer& chat_template_;
    ParserFactory               parser_factory_;
    ServerLaunchMeta            launch_meta_;
    std::atomic<uint64_t>       next_req_id_{1};
    int64_t                     created_epoch_ = 0;

    std::function<uint32_t()>         active_conns_fn_;
    std::atomic<uint32_t>             active_generations_{0};
    std::atomic<uint32_t>             tokenizing_requests_{0};
    std::atomic<int64_t>              last_arrival_ns_{0};
    std::mutex                        admit_mu_;
    std::condition_variable           admit_cv_;
    std::vector<CoalescedSubmitItem*> coalesced_queue_;
};

} // namespace armature::server
