// src/server/openai_server.cpp — Public `armature::OpenAiServer` facade wiring HttpServer + OpenAiApiHandler.

#include "armature/server.hpp"
#include "server_internal.hpp"

#include <memory>
#include <utility>

namespace armature {

struct OpenAiServer::Impl {
    std::unique_ptr<server::OpenAiApiHandler> api;
    std::unique_ptr<server::HttpServer>       http;
};

OpenAiServer::OpenAiServer(HttpServerConfig http_cfg,
                           Engine* engine,
                           const Tokenizer* tokenizer,
                           const ChatTemplateRenderer* chat_template,
                           ServerLaunchMeta launch_meta,
                           StreamParserFactory parser_factory)
    : impl_(std::make_unique<Impl>()) {
    if (!engine || !tokenizer || !chat_template) return;

    impl_->api = std::make_unique<server::OpenAiApiHandler>(
        *engine, *tokenizer, *chat_template, std::move(parser_factory), std::move(launch_meta));

    server::OpenAiApiHandler* api_ptr = impl_->api.get();
    impl_->http = std::make_unique<server::HttpServer>(
        std::move(http_cfg),
        [api_ptr](const server::HttpRequest& req,
                  server::SseWriter* writer,
                  server::HttpResponse* out_resp,
                  bool* handled_via_writer) {
            api_ptr->handle(req, writer, out_resp, handled_via_writer);
        });

    server::HttpServer* http_ptr = impl_->http.get();
    impl_->api->set_active_connections_source([http_ptr]() {
        return http_ptr->active_connections();
    });
}

OpenAiServer::~OpenAiServer() { stop(); }

Status OpenAiServer::start() {
    if (!impl_->http) {
        return Status::Err(ErrorCode::InvalidArgument, "OpenAiServer initialized with null engine/tokenizer/template");
    }
    return impl_->http->start();
}

void OpenAiServer::stop() {
    if (impl_->http) impl_->http->stop();
}

uint16_t OpenAiServer::bound_port() const noexcept {
    return impl_->http ? impl_->http->bound_port() : 0;
}

bool OpenAiServer::is_running() const noexcept {
    return impl_->http && impl_->http->is_running();
}

uint32_t OpenAiServer::active_connections() const noexcept {
    return impl_->http ? impl_->http->active_connections() : 0;
}

} // namespace armature
