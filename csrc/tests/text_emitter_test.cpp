#include "tests/support/check.h"
#include "engine/requests/pipeline/output.h"
#include <string>

using test_check::require;
namespace {
std::string emit_all(const std::string& text) {
    tyloi::engine::TextEmitter emitter({});
    require(emitter.append(text));
    require(emitter.flush());
    return emitter.take();
}
} // namespace
int main() {
    const std::string bad = "\xEF\xBF\xBD";
    tyloi::engine::TextEmitter stop({"STOP", ""});
    require(stop.append("hello ST"));
    require(stop.take() == "hello ");
    require(!stop.append("OP ignored"));
    require(stop.stopped());
    stop.flush();
    require(stop.take().empty());
    require(!stop.append("more"));
    require(stop.take().empty());
    tyloi::engine::TextEmitter utf8({});
    require(utf8.append("\xE4\xB8"));
    require(utf8.take().empty());
    require(utf8.append("\xAD"));
    require(utf8.take() == "\xE4\xB8\xAD");
    require(utf8.append("\xE4"));
    require(utf8.flush());
    require(utf8.take() == bad);

    tyloi::engine::TextEmitter invalid({});
    require(invalid.append("prefix \x80"));
    require(invalid.take() == "prefix " + bad);
    require(invalid.append(" ASCII suffix"));
    require(invalid.take() == " ASCII suffix");
    require(invalid.append("\xE4\xB8"));
    require(invalid.take().empty());
    require(invalid.append("A\xF0\x9F"));
    require(invalid.take() == bad + "A");
    require(invalid.append("\x98\x80"));
    require(invalid.take() == "\xF0\x9F\x98\x80");
    require(invalid.flush());
    require(invalid.take().empty());

    require(emit_all("a\xC0\xAF"
                     "b") == "a" + bad + bad + "b");
    require(emit_all("\xE0\x80\xAF") == bad + bad + bad);
    require(emit_all("\xED\xA0\x80") == bad + bad + bad);
    require(emit_all("\xF4\x90\x80\x80") == bad + bad + bad + bad);
    require(emit_all("\xF5\xFF") == bad + bad);
    require(emit_all("\xF0\x9F\x98") == bad);
    require(emit_all("\xF4\x8F\xBF\xBF"
                     "\xED\x9F\xBF") == "\xF4\x8F\xBF\xBF"
                                        "\xED\x9F\xBF");

    tyloi::engine::TextEmitter stopped({"STOP"});
    require(!stopped.append("a\x80"
                            "b\xE4STOP"));
    require(stopped.take() == "a" + bad + "b" + bad);
}
