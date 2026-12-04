#pragma once

#include <cstddef>
#include <memory>

class SessionBlockReader;
class SessionBlockWriter;

namespace tyloi::state::qsa { struct Session; }
namespace tyloinfer::qsa { struct RamKvReadSource; }

namespace tyloi::models::qwen4_exp {
void write_ram_page(SessionBlockWriter&, const state::qsa::Session&, std::size_t start, std::size_t count, bool exact);
void read_ram_page(SessionBlockReader&, state::qsa::Session&, std::size_t start, std::size_t count, bool exact,
    const std::shared_ptr<const tyloinfer::qsa::RamKvReadSource>& source = {}, bool legacy_adaptive = false);
} // namespace tyloi::models::qwen4_exp
