#include "handlers.h"
#include "http.h"
#include "instance.h"
#include "storage/sqlite.h"
#include "storage/storage.h"
#include <charconv>
#include <cstdint>
#include <limits>

namespace tyloi::server {
namespace {
using json = nlohmann::json;
std::int64_t history_number(const httplib::Request& request, const char* name,
        std::int64_t fallback, std::int64_t maximum) {
    if (!request.has_param(name)) return fallback;
    const auto text = request.get_param_value(name);
    std::int64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < 0 || value > maximum)
        throw ApiError(400, "invalid_request", "invalid history cursor or limit");
    return value;
}
json parsed_column(const sqlite::Statement& row, int column) {
    const auto value = row.column(column);
    return value.is_null() ? value : json::parse(value.get<std::string>());
}
}

void runtime_logs(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto limit = history_number(request, "limit", 200, 2000);
    const auto after = history_number(request, "after", 0, std::numeric_limits<std::int64_t>::max());
    const auto instance = request.get_param_value("instance_id");
    const auto level = request.get_param_value("level");
    if (!level.empty() && level != "debug" && level != "info" && level != "warning" && level != "error")
        throw ApiError(400, "invalid_request", "invalid log level");
    auto access = services.storage.access();
    sqlite::Statement query(access.database,
        "SELECT sequence,instance_id,level,message,fields_json,created_at FROM runtime_logs "
        "WHERE sequence>? AND (?='' OR instance_id=?) AND (?='' OR level=?) ORDER BY sequence DESC LIMIT ?");
    query.bind(1, std::to_string(after)); query.bind(2, instance); query.bind(3, instance);
    query.bind(4, level); query.bind(5, level); query.bind(6, std::to_string(limit));
    auto data = json::array();
    while (query.step()) data.push_back({{"sequence", parsed_column(query, 0)}, {"instance_id", query.column(1)},
        {"level", query.column(2)}, {"message", query.column(3)}, {"fields", parsed_column(query, 4)},
        {"created_at", query.column(5)}});
    set_json(response, {{"data", std::move(data)}});
}

void runtime_metrics(const Services& services, const httplib::Request& request, httplib::Response& response) {
    const auto limit = history_number(request, "limit", 200, 2000);
    const auto instance = request.get_param_value("instance_id");
    const auto since = request.get_param_value("since");
    auto access = services.storage.access();
    if (!since.empty()) {
        sqlite::Statement date(access.database, "SELECT julianday(?)");
        date.bind(1, since); date.step();
        if (date.column(0).is_null()) throw ApiError(400, "invalid_request", "since must be a timestamp");
    }
    sqlite::Statement query(access.database,
        "SELECT rowid,instance,model,request_id,completed_at,prompt_tokens,prefill_tokens,completion_tokens,"
        "cached_tokens,prefill_ms,decode_ms,ttft_ms,decode_tokens,"
        "strftime('%Y-%m-%dT%H:%M:%f+00:00',completed_at,'unixepoch') FROM serving_requests "
        "WHERE (?='' OR instance=?) AND (?='' OR completed_at >= (julianday(?)-2440587.5)*86400.0) "
        "ORDER BY completed_at DESC,rowid DESC LIMIT ?");
    query.bind(1, instance); query.bind(2, instance); query.bind(3, since); query.bind(4, since);
    query.bind(5, std::to_string(limit));
    auto data = json::array();
    while (query.step()) {
        json metrics{{"id", query.column(3)}, {"completed_at", parsed_column(query, 4)},
            {"prompt_tokens", parsed_column(query, 5)}, {"prefill_tokens", parsed_column(query, 6)},
            {"completion_tokens", parsed_column(query, 7)}, {"cached_tokens", parsed_column(query, 8)},
            {"prefill_ms", parsed_column(query, 9)}, {"decode_ms", parsed_column(query, 10)},
            {"ttft_ms", parsed_column(query, 11)}};
        const auto prefill_ms = metrics.at("prefill_ms").get<double>();
        const auto decode_ms = metrics.at("decode_ms").get<double>();
        metrics["prefill_tps"] = prefill_ms > 0 ? json(metrics.at("prefill_tokens").get<double>() * 1000 / prefill_ms) : json(nullptr);
        metrics["decode_tps"] = decode_ms > 0 ? json(parsed_column(query, 12).get<double>() * 1000 / decode_ms) : json(nullptr);
        data.push_back({{"sequence", parsed_column(query, 0)}, {"instance_id", query.column(1)},
            {"model", query.column(2)}, {"captured_at", query.column(13)}, {"values", {{"last_request", std::move(metrics)}}}});
    }
    set_json(response, {{"data", std::move(data)}});
}
}
