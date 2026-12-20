#pragma once

// include/armature/registry.hpp — String-keyed open registries for GPU ModelBackends,
// custom Tokenizers, ChatTemplateRenderers, and StreamDeltaParsers.
// Zero closed enums: external GPU engines can add new model families without touching Armature.

#include "armature/engine.hpp"
#include "armature/tokenizer.hpp"

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace armature {

class ModelBackend {
public:
    virtual ~ModelBackend() = default;

    virtual std::string family_name() const = 0;
    virtual std::string backend_name() const = 0; // e.g. "magneto" | "dynamo" | "stator" | "reference"

    // Returns true if this backend recognizes the checkpoint at `model_path`.
    virtual bool can_load(std::string_view model_path) const = 0;

    virtual Status create_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out) const = 0;

    virtual Status create_tokenizer(const EngineConfig& cfg, std::unique_ptr<Tokenizer>* out) const = 0;

    virtual Status create_chat_template(const Tokenizer& tokenizer,
                                        std::unique_ptr<ChatTemplateRenderer>* out) const = 0;

    virtual std::unique_ptr<StreamDeltaParser> create_stream_parser(
        const Tokenizer& tokenizer,
        bool starts_in_reasoning) const {
        return StreamDeltaParser::create(tokenizer, starts_in_reasoning);
    }
};

class ModelRegistry {
public:
    static ModelRegistry& instance();

    // Register a backend instance (replaces any prior registration with the same family+backend key).
    void register_backend(std::shared_ptr<const ModelBackend> backend);

    // Resolve by explicit family name (if non-empty) or auto-detect via `can_load(model_path)`.
    Status resolve(std::string_view family_hint,
                   std::string_view model_path,
                   std::shared_ptr<const ModelBackend>* out) const;

    std::vector<std::string> registered_families() const;
    void                     clear();

private:
    ModelRegistry();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Open registration for external tokenizer kinds, chat templates, and stream parsers.
using TokenizerFactory = std::function<Status(const TokenizerLoadSpec&, std::unique_ptr<Tokenizer>*)>;
using TemplateFactory  = std::function<Status(const Tokenizer&, std::unique_ptr<ChatTemplateRenderer>*)>;
using ParserFactoryFn  = std::function<std::unique_ptr<StreamDeltaParser>(const Tokenizer&, bool)>;

void register_tokenizer_kind(std::string kind, TokenizerFactory factory);
void register_chat_template(std::string family, TemplateFactory factory);
void register_stream_parser(std::string tokenizer_kind, ParserFactoryFn factory);

} // namespace armature
