#pragma once

#include <functional>
#include <memory>
#include <string>

namespace tyloi::text::grammar {

template <class Value> std::string json_schema_to_grammar(const Value& schema, bool force_gbnf = false);

class common_schema_converter;

// Probes a JSON schema to extract information about its structure and type constraints.
class common_schema_info {
    std::unique_ptr<common_schema_converter> impl_;

  public:
    common_schema_info();
    ~common_schema_info();

    common_schema_info(const common_schema_info&) = delete;
    common_schema_info& operator=(const common_schema_info&) = delete;
    common_schema_info(common_schema_info&&) noexcept;
    common_schema_info& operator=(common_schema_info&&) noexcept;

    template <class Value> void resolve_refs(Value& schema);
    template <class Value> bool resolves_to_string(const Value& schema);
};

struct common_grammar_builder {
    common_schema_converter& converter;
    std::string add_rule(const std::string& name, const std::string& rule) const;
    template <class Value> std::string add_schema(const std::string& name, const Value& schema) const;
    template <class Value> void resolve_refs(Value& schema) const;
};

struct common_grammar_options {
    bool dotall = false;
};

std::string gbnf_format_literal(const std::string& literal);

std::string build_grammar(const std::function<void(const common_grammar_builder&)>& cb,
                          const common_grammar_options& options = {});

} // namespace tyloi::text::grammar
