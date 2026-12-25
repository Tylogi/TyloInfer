#include "engine/state/session/prefix_cache.h"
#include "engine/state/session/paged.h"
#include "engine/weights/encoding/readers/window.h"
#include "engine/io/path.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace tyloi::cache::detail {
void set_prefix_text_write_probe_for_test(const std::function<void()>*) noexcept;
}

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::filesystem::path temporary_directory() {
    const auto parent=std::filesystem::temp_directory_path();
    // Two SHA-256 path components already consume most of MAX_PATH. Use
    // short atomic fixture names under the configured build/test temp root.
    for(std::size_t index=0;;++index) {
        auto path=parent/("p"+std::to_string(index));
        if(std::filesystem::create_directory(path))return path;
    }
}

std::shared_ptr<const std::vector<std::uint8_t>> payload(
    std::initializer_list<std::uint8_t> bytes) {
    return std::make_shared<const std::vector<std::uint8_t>>(bytes);
}

std::size_t benchmark_size(const char* name, std::size_t fallback) {
    const auto* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    char* end = nullptr;
    const auto parsed = std::strtoull(value, &end, 10);
    require(end != value && *end == '\0' && parsed > 0,
            "invalid prefix cache benchmark size");
    return static_cast<std::size_t>(parsed);
}

void check_read_window() {
    using Window=tyloinfer::ScopedFileReadWindow;
    std::vector<std::uint8_t> file(3*Window::capacity+17);
    for(std::size_t i=0;i<file.size();++i)file[i]=std::uint8_t(i*37+i/251);
    std::size_t calls=0,total=0;bool fail=false;
    const auto reader=[&](std::uint64_t at,void* output,std::size_t count) {
        ++calls;total+=count;
        require(at<=file.size() && count<=file.size()-at,"Read window crossed EOF");
        std::memcpy(output,file.data()+at,count);
        if(fail)throw std::runtime_error("Injected window read failure");
    };
    std::array<std::uint8_t,80> bytes{};
    const auto read=[&](std::uint64_t source,std::size_t at) {
        const auto hit=Window::read(source,file.size(),at,bytes.data(),bytes.size(),reader);
        if(hit)require(std::equal(bytes.begin(),bytes.end(),file.begin()+at),"Read window changed bytes");
        return hit;
    };
    require(!read(1,0) && calls==0,"Read-ahead leaked outside a recovery scope");
    {
        Window scope;
        require(read(1,13) && read(1,97) && calls==1 && total==Window::capacity,
            "Sequential ranges did not share one bounded read");
        {
            Window index_only(false);
            require(read(1,200) && !read(1,Window::capacity+13) && calls==1,
                "SSD-only companion read caused unwanted KV prefetch");
        }
        require(read(1,Window::capacity+13) && calls==2,"Nested scope lost its parent's read-ahead mode");
        require(read(2,Window::capacity+13) && calls==3,"File version change reused stale bytes");
        fail=true;bool rejected=false;
        try{read(3,0);}catch(const std::runtime_error&){rejected=true;}
        require(rejected,"Failed window fill did not throw");fail=false;
        require(read(2,Window::capacity+13) && calls==5,"Failed fill left a valid corrupted window");
        require(read(1,file.size()-bytes.size()) && total==5*Window::capacity+bytes.size(),
            "Read window did not clamp its final fill at EOF");
        std::vector<std::uint8_t> bulk(Window::capacity);
        require(!Window::read(1,file.size(),0,bulk.data(),bulk.size(),reader),
            "Bulk reads unexpectedly used read-ahead");
        try{Window::read(1,file.size(),file.size()-1,bytes.data(),2,reader);
            require(false,"Invalid window range was accepted");}catch(const std::out_of_range&){}
        auto isolated=std::async(std::launch::async,[&]{return read(1,0);});
        require(!isolated.get(),"Read-ahead state leaked across threads");
    }
    require(!read(1,0),"Recovery window survived its owning scope");
}

void check_sidecar_publication() {
    using namespace tyloi::cache;
    constexpr auto deadline = std::chrono::seconds(5);
    for (const bool inline_write : {false, true}) for (const bool clearing : {false, true}) {
        const auto root = temporary_directory();
        PrefixBlockStoreConfig config{root, "sidecar-publication", 4, 4096, 0, 8};
        config.min_disk_free_bytes = 0;
        if (inline_write) config.max_pending_bytes = 0;
        {
            PagedPrefixCache cache(config);
            const std::vector<std::int64_t> tokens{101, 102, 103, 104};
            const auto hash = cache.store({}, tokens.data(), tokens.size(), payload({1, 2, 3, 4}));
            cache.blocks.flush();
            auto old_reader = clearing ? decltype(cache.blocks.borrow(hash)){} : cache.blocks.borrow(hash);
            std::promise<void> entered, resume, operation_started;
            auto paused = entered.get_future();
            auto resumed = resume.get_future().share();
            auto started = operation_started.get_future();
            std::atomic<bool> first{true};
            bool released = false;
            std::future<BlockHash> writer;
            std::future<bool> query;
            std::future<std::size_t> operation;
            const std::function<void()> probe = [&] {
                if (!first.exchange(false)) return;
                entered.set_value();
                resumed.wait();
            };
            const auto release = [&] {
                if (!released) { released = true; resume.set_value(); }
            };
            const auto finish = [&] {
                release();
                if (writer.valid()) writer.wait();
                if (query.valid()) query.wait();
                if (operation.valid()) operation.wait();
                cache.blocks.flush();
                detail::set_prefix_text_write_probe_for_test(nullptr);
            };
            detail::set_prefix_text_write_probe_for_test(&probe);
            try {
                writer = std::async(std::launch::async, [&] {
                    return cache.replace({}, tokens.data(), tokens.size(), payload({5, 6, 7, 8}));
                });
                require(paused.wait_for(deadline) == std::future_status::ready,
                    "Sidecar fixture did not reach filesystem publication");
                query = std::async(std::launch::async, [&] {
                    return cache.match(tokens).matched_tokens == tokens.size() &&
                        cache.metrics().pending_writes != 0;
                });
                require(query.wait_for(deadline) == std::future_status::ready && query.get(),
                    "Sidecar filesystem work blocked foreground cache queries");
                operation = std::async(std::launch::async, [&]() -> std::size_t {
                    operation_started.set_value();
                    if (clearing) return cache.blocks.clear();
                    (void)cache.replace({}, tokens.data(), tokens.size(), payload({9, 10, 11, 12}));
                    return 0;
                });
                require(started.wait_for(deadline) == std::future_status::ready,
                    "Concurrent cache operation did not start");
                require(operation.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout,
                    "Cache mutation crossed an unfinished sidecar publication");
                release();
                require(writer.get() == hash, "Sidecar publication changed the block identity");
                (void)operation.get();
                finish();
                if (clearing) {
                    require(cache.metrics().disk_blocks == 0 && cache.metrics().pending_writes == 0 &&
                            !cache.blocks.load(hash), "Clear retained an in-flight sidecar block");
                } else {
                    require(cache.blocks.load(hash) == std::vector<std::uint8_t>({9, 10, 11, 12}),
                        "Concurrent replacement published stale bytes");
                    require(old_reader && old_reader->read_range(0, 4) == std::vector<std::uint8_t>({1, 2, 3, 4}),
                        "Concurrent replacement invalidated an existing file reader");
                }
                old_reader.reset();
                PagedPrefixCache reopened(config);
                require(reopened.match(tokens).matched_tokens == (clearing ? 0 : tokens.size()),
                    "Sidecar publication left an inconsistent persistent prefix index");
            } catch (...) {
                finish();
                throw;
            }
        }
        std::filesystem::remove_all(root);
    }
}

void check_ancestry_eviction() {
    using namespace tyloi::cache;
    const auto root = temporary_directory();
    constexpr std::uint64_t file_bytes = 152 + 4;
    PrefixBlockStoreConfig config{root, "durable-prefix-ancestry", 4, 4096, 0, 8};
    config.min_disk_free_bytes = 0;
    config.max_pending_bytes = 0;
    {
        PagedPrefixCache cache(config);
        const std::vector<std::int64_t> tokens{1,2,3,4,5,6,7,8,9,10,11,12};
        const auto first = cache.store({}, tokens.data(), 4, payload({1,2,3,4}));
        const auto second = cache.store(first, tokens.data()+4, 4, payload({5,6,7,8}));
        const auto third = cache.store(second, tokens.data()+8, 4, payload({9,10,11,12}));
        cache.blocks.flush();
        require(cache.blocks.load(first).has_value(), "Ancestry fixture lost its first page");
        cache.blocks.set_disk_limit(2*file_bytes);
        cache.blocks.flush();
        require(cache.match(tokens).matched_tokens == 8 && cache.blocks.load(second) && !cache.blocks.load(third),
            "Disk LRU removed an interior prefix page instead of the branch leaf");
        require(cache.metrics().disk_bytes == 2*file_bytes && cache.metrics().evictions == 1,
            "Ancestry-aware eviction exceeded its byte budget");
        cache.blocks.set_disk_limit(file_bytes);
        cache.blocks.flush();
        require(cache.match(tokens).matched_tokens == 4 && !cache.blocks.load(second),
            "Repeated disk shrink did not retain the usable prefix root");
        cache.blocks.set_disk_limit(0);
        cache.blocks.flush();
        require(cache.metrics().disk_blocks == 0, "Zero SSD budget left prefix ancestors behind");
    }
    config.compatibility_key = "branched-prefix-ancestry";
    {
        PagedPrefixCache cache(config);
        const std::vector<std::int64_t> trunk{1,2,3,4}, a{5,6,7,8}, b{9,10,11,12};
        const auto first = cache.store({}, trunk.data(), 4, payload({1,2,3,4}));
        const auto old_leaf = cache.store(first, a.data(), 4, payload({5,6,7,8}));
        const auto recent_leaf = cache.store(first, b.data(), 4, payload({9,10,11,12}));
        cache.blocks.flush();
        cache.blocks.set_disk_limit(2*file_bytes);
        cache.blocks.flush();
        require(cache.blocks.load(first) && !cache.blocks.load(old_leaf) && cache.blocks.load(recent_leaf),
            "Branch leaf selection stopped respecting LRU");
    }
    config.compatibility_key = "pinned-prefix-leaf";
    {
        PagedPrefixCache cache(config);
        const std::vector<std::int64_t> tokens{1,2,3,4,5,6,7,8};
        const auto first = cache.store({}, tokens.data(), 4, payload({1,2,3,4}));
        const auto second = cache.store(first, tokens.data()+4, 4, payload({5,6,7,8}));
        cache.blocks.flush();
        cache.blocks.pin({second});
        cache.blocks.set_disk_limit(file_bytes);
        cache.blocks.flush();
        require(cache.match(tokens).matched_tokens == 8,
            "Pinned child retained its payload but lost its prefix ancestor");
        cache.blocks.unpin({second});
        cache.blocks.flush();
        require(cache.match(tokens).matched_tokens == 4,
            "Unpinned leaf prevented deferred ancestor-safe eviction");
    }
    std::filesystem::remove_all(root);
}

void check_deferred_replacement() {
    using namespace tyloi::cache;
    const auto root = temporary_directory();
    PrefixBlockStoreConfig config{root, "deferred-current-version", 4, 4096, 16, 8};
    config.spill_hot_on_eviction = true;
    config.max_pending_bytes = 0;
    config.min_disk_free_bytes = 0;
    {
        PagedPrefixCache cache(config);
        const std::vector<std::int64_t> tokens{1,2,3,4};
        const auto hash = cache.store({},tokens.data(),4,payload({1,2,3,4}));
        cache.blocks.trim_hot();cache.blocks.flush();
        const auto old = cache.blocks.borrow(hash);
        require(old && old->payload_bytes==4,"Deferred replacement lost initial SSD version");
        const auto replacement = cache.replace({},tokens.data(),4,payload({9,8,7,6,5,4}));
        cache.blocks.flush();
        require(replacement==hash && cache.metrics().writes==1 && cache.metrics().hot_bytes==6,
            "RAM replacement unexpectedly wrote through to SSD");
        require(!cache.blocks.borrow(hash) && !cache.blocks.borrow_prefix({hash}).front(),
            "Dirty RAM replacement exposed its stale SSD file lease");
        const auto loaded = cache.blocks.load(hash);
        require(loaded && *loaded==std::vector<std::uint8_t>({9,8,7,6,5,4}),
            "Current RAM replacement was not readable");
        require(old->read_range(0,4)==std::vector<std::uint8_t>({1,2,3,4}),
            "RAM replacement invalidated an earlier immutable SSD lease");
        cache.blocks.trim_hot();cache.blocks.flush();
        const auto current = cache.blocks.borrow(hash);
        require(current && current!=old && current->payload_bytes==6 &&
                current->read_range(0,6)==*loaded && cache.metrics().writes==2,
            "Evicted RAM replacement did not publish its current SSD version");
        require(old->read_range(0,4)==std::vector<std::uint8_t>({1,2,3,4}),
            "New SSD publication mixed existing file-reader versions");
    }
    std::filesystem::remove_all(root);
}

void run_benchmark() {
    using namespace tyloi::cache;
    const auto block_count = benchmark_size(
        "TYLOINFER_PREFIX_CACHE_BENCHMARK_BLOCKS", 16);
    constexpr std::size_t block_tokens = 256;
    const auto payload_bytes = benchmark_size(
        "TYLOINFER_PREFIX_CACHE_BENCHMARK_PAYLOAD_BYTES",
        8ULL * 1024ULL * 1024ULL);
    const auto root = temporary_directory();
    std::vector<std::int64_t> tokens(block_count * block_tokens);
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        tokens[index] = static_cast<std::int64_t>(index * 17 + 3);
    }
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(payload_bytes);
    for (std::size_t index = 0; index < bytes->size(); ++index) {
        (*bytes)[index] = static_cast<std::uint8_t>(index * 29 + 11);
    }
    const std::shared_ptr<const std::vector<std::uint8_t>> shared = bytes;
    require(payload_bytes <= std::numeric_limits<std::size_t>::max() / block_count,
            "prefix cache benchmark size overflow");
    const auto total_bytes = block_count * payload_bytes;
    {
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            root,
            "benchmark-v1",
            block_tokens,
            total_bytes * 2,
            total_bytes * 2,
            block_count,
            total_bytes * 2,
        });
        BlockHash parent{};
        for (std::size_t block = 0; block < block_count; ++block) {
            parent = cache.store(
                parent,
                tokens.data() + block * block_tokens,
                block_tokens,
                shared);
        }
        cache.blocks.flush();
        const auto match = cache.match(tokens, {}, false);
        volatile std::uint64_t checksum = 0;
        const auto started = std::chrono::steady_clock::now();
        for (const auto& hash : match.blocks) {
            const auto loaded = cache.blocks.load(hash);
            require(loaded.has_value(), "benchmark hot load failed");
            checksum += loaded->front();
            checksum += loaded->back();
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        std::cout << "prefix_cache_benchmark phase=legacy_hot blocks="
                  << block_count << " bytes=" << total_bytes
                  << " elapsed_ms=" << elapsed
                  << " checksum=" << checksum << '\n';
        checksum = 0;
        const auto shared_started = std::chrono::steady_clock::now();
        const auto loaded = cache.blocks.load_prefix(match.blocks);
        require(loaded.size() == block_count, "benchmark shared hot load failed");
        for (const auto& block : loaded) {
            checksum += block->front();
            checksum += block->back();
        }
        const auto shared_elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - shared_started).count();
        std::cout << "prefix_cache_benchmark phase=shared_hot blocks="
                  << block_count << " bytes=" << total_bytes
                  << " elapsed_ms=" << shared_elapsed
                  << " checksum=" << checksum << '\n';
    }
    const auto benchmark_cold = [&](const char* phase, std::size_t readers) {
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            root,
            "benchmark-v1",
            block_tokens,
            total_bytes * 2,
            total_bytes * 2,
            block_count,
            total_bytes * 2,
            readers,
        });
        const auto match = cache.match(tokens, {}, false);
        volatile std::uint64_t checksum = 0;
        const auto started = std::chrono::steady_clock::now();
        const auto loaded = cache.blocks.load_prefix(match.blocks);
        require(loaded.size() == block_count, "benchmark cold load failed");
        for (const auto& block : loaded) {
            checksum += block->front();
            checksum += block->back();
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        std::cout << "prefix_cache_benchmark phase=" << phase << " blocks="
                  << block_count << " bytes=" << total_bytes
                  << " elapsed_ms=" << elapsed
                  << " checksum=" << checksum << '\n';
    };
    benchmark_cold("shared_cold_serial", 1);
    benchmark_cold("shared_cold_2", 2);
    benchmark_cold("shared_cold", 4);
    benchmark_cold("shared_cold_8", 8);
    std::filesystem::remove_all(root);
}

void check_failed_spill_retry() {
    using namespace tyloi::cache;
    const auto root = temporary_directory();
    PrefixBlockStoreConfig config{root, "failed-spill-retry", 4, 4096, 4096, 8};
    config.spill_hot_on_eviction = true;
    config.min_disk_free_bytes = 0;
    const std::vector<std::int64_t> tokens{11, 12, 13, 14};
    BlockHash block{};
    {
        PagedPrefixCache cache(config);
        block = cache.block_hash({}, tokens.data(), tokens.size());
        const auto blocked_parent = root / block_hash_hex(cache.compatibility_hash()) /
            block_hash_hex(block).substr(0, 2);
        std::ofstream blocker(blocked_parent, std::ios::binary);
        blocker << "block parent creation";
        blocker.close();
        cache.store({}, tokens.data(), tokens.size(), payload({7, 8, 9}));
        require(cache.metrics().deferred_writes == 1, "dirty RAM checkpoint was not exposed");
        require(cache.blocks.set_hot_limit(0) == 0, "failed spill claimed released checkpoint bytes");
        auto stats = cache.metrics();
        require(stats.failed_writes == 1 && stats.pending_writes == 0 &&
            stats.deferred_writes == 1 && stats.dirty_bytes == 3 && stats.hot_bytes == 3,
            "failed spill discarded its only checkpoint copy");
        const auto retained = cache.blocks.load(block);
        require(retained && *retained == std::vector<std::uint8_t>({7, 8, 9}),
            "failed spill was not recoverable from RAM");
        std::filesystem::remove(blocked_parent);
        require(cache.blocks.set_hot_limit(0) == 3, "explicit spill retry did not release saved bytes");
        stats = cache.metrics();
        require(stats.disk_blocks == 1 && stats.deferred_writes == 0 && stats.dirty_bytes == 0,
            "spill retry did not durably publish the checkpoint");
    }
    {
        PagedPrefixCache restarted(config);
        const auto loaded = restarted.blocks.load(block);
        require(loaded && *loaded == std::vector<std::uint8_t>({7, 8, 9}),
            "retried checkpoint did not survive restart");
    }
    std::filesystem::remove_all(root);
    std::cout << "failed_spill_retry PASS retained_on_failure=1 retry=1 restart=1\n";
}
} // namespace

int main() try {
    using namespace tyloi::cache;
    check_read_window();
    check_sidecar_publication();
    check_ancestry_eviction();
    check_deferred_replacement();
    check_failed_spill_retry();
    const auto inspect_root = temporary_directory();
    require(block_hash_hex(sha256(""))=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "SHA-256 empty known-answer mismatch");
    require(block_hash_hex(sha256("abc"))=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "SHA-256 abc known-answer mismatch");
    {
        auto image=std::make_shared<std::vector<std::uint8_t>>(1000000,'a');
        require(block_hash_hex(sha256(image->data(),image->size()))==
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
            "SHA-256 million-byte known-answer mismatch");
        PrefixBlockStoreConfig config{inspect_root/"streamed-sha","streamed-sha",4,8ULL<<20,0,8};
        config.max_pending_bytes=0;PagedPrefixCache cache(config);
        const std::vector<std::int64_t> tokens{1,2,3,4};
        const auto hash=cache.store({},tokens.data(),tokens.size(),image);cache.blocks.flush();
        auto reader=cache.blocks.borrow(hash);
        require(reader && reader->read_range(65530,80)==std::vector<std::uint8_t>(80,'a'),
            "Streaming SHA-256 validation rejected a known payload across read boundaries");
        tyloinfer::ScopedFileReadWindow window;
        for(std::size_t at:{std::size_t(0),std::size_t(65530),std::size_t(65580),image->size()-80})
            require(reader->read_range(at,80)==std::vector<std::uint8_t>(80,'a'),
                "Recovery read-ahead changed the borrowed payload");
    }
    {
        PrefixBlockStoreConfig config{inspect_root/"verified-leases","verified-file-lease",4,4096,0,8};
        config.max_pending_bytes=0;
        PagedPrefixCache cache(config);
        const std::vector<std::int64_t> tokens{1,2,3,4};
        const auto hash=cache.store({},tokens.data(),tokens.size(),payload({1,2,3,4}));cache.blocks.flush();
        auto incoming=cache.blocks.borrow_prefix({hash,hash,{}});
        require(incoming.size()==3 && !incoming.back(),"Batch prefix borrow lost its missing-entry boundary");
        auto first=incoming.front(),second=incoming[1];incoming.clear();
        std::array<uint8_t,6> direct{};direct.fill(0x6a);
        require(first && first->read_range_into,"Verified file lease omitted direct destination reads");
        first->read_range_into(1,direct.data()+1,2);
        require(direct==std::array<uint8_t,6>{0x6a,2,3,0x6a,0x6a,0x6a},"Direct prefix read changed its range or surrounding bytes");
        try {first->read_range_into(3,direct.data(),2);require(false,"Out-of-range direct prefix read accepted");}catch(const std::out_of_range&){}
        require(direct[0]==0x6a,"Rejected direct prefix read changed its destination");
        try {first->read_range_into(0,nullptr,1);require(false,"Null direct prefix destination accepted");}catch(const std::invalid_argument&){}
        tyloinfer::ScopedFileReadWindow window;
        require(first && first==second,"Repeated borrow did not reuse its verified immutable file lease");
        const std::weak_ptr<const PagedPrefixReadLease> weak=first;
        cache.replace({},tokens.data(),tokens.size(),payload({5,6,7,8}));cache.blocks.flush();
        auto replaced=cache.blocks.borrow(hash);
        require(replaced && replaced!=first && replaced->read_range(0,4)==std::vector<uint8_t>({5,6,7,8}) &&
            first->read_range(0,4)==std::vector<uint8_t>({1,2,3,4}),"Replacement mixed old and new prefix file versions");
        first.reset();second.reset();require(weak.expired(),"Verified-lease memo retained an unused file handle");
        std::atomic<unsigned> failures{0};std::vector<std::thread> readers;
        for(int i=0;i<6;++i)readers.emplace_back([&]{if(cache.blocks.borrow(hash)!=replaced)++failures;});
        for(auto& thread:readers)thread.join();require(!failures,"Concurrent readers lost the shared file version");
        bool clear_blocked=false;
        try { cache.blocks.clear(); }
        catch (const std::system_error& error) {
            if (error.code()!=std::errc::device_or_resource_busy) throw;
            clear_blocked=true;
        }
        require(clear_blocked,"Clear did not protect an active prefix reader");
        require(cache.blocks.borrow(hash)==replaced,"Rejected clear removed the current prefix");
        require(replaced->read_range(0,4)==std::vector<uint8_t>({5,6,7,8}),"Rejected clear changed a live file lease");
        replaced->read_range_into(0,direct.data(),4);
        require(std::equal(direct.begin(),direct.begin()+4,std::array<uint8_t,4>{5,6,7,8}.begin()),"Rejected clear changed a direct prefix reader");
        replaced.reset();
        cache.blocks.clear();require(!cache.blocks.borrow(hash),"Clear retained a borrowable cache entry");
        cache.store({},tokens.data(),tokens.size(),payload({9,10,11,12}));cache.blocks.flush();
        auto before_corruption=cache.blocks.borrow(hash);require(bool(before_corruption),"Fresh cache lease missing");
        const auto hex=block_hash_hex(hash);
        const auto file=config.cache_dir/block_hash_hex(sha256(config.compatibility_key))/hex.substr(0,2)/(hex+".mfqkv");
        const auto stamp=std::filesystem::last_write_time(file);
        {std::fstream output(file,std::ios::binary|std::ios::in|std::ios::out);output.seekp(-1,std::ios::end);output.put(0);}
        std::filesystem::last_write_time(file,stamp+std::chrono::seconds(2));
        require(!cache.blocks.borrow(hash),"Changed prefix file bypassed checksum validation through the lease memo");
    }
    for (const bool disk : {false, true}) {
        const std::vector<std::int64_t> a{1,2,3,4}, b{5,6,7,8};
        auto page = std::make_shared<std::vector<std::uint8_t>>(4, 7);
        page->reserve(32);
        PrefixBlockStoreConfig config{inspect_root, disk ? "reserved-ssd" : "reserved-ram", 4,
            disk ? 4096ULL : 0ULL, page->capacity(), 8};
        config.spill_hot_on_eviction = true;
        PagedPrefixCache cache(config);
        const auto first = cache.store({}, a.data(), a.size(), page);
        require(cache.metrics().resident_bytes == page->capacity(), "reserved RAM was counted twice");
        const auto second = cache.store({}, b.data(), b.size(), payload({5,6,7,8}));
        cache.blocks.flush();
        const auto stats = cache.metrics();
        require(stats.resident_bytes <= config.max_hot_bytes && stats.hot_blocks == 1,
            "vector spare capacity bypassed the prefix RAM budget");
        require(cache.blocks.load(second).has_value(), "RAM limit evicted the newest prefix");
        const auto restored = cache.blocks.load(first);
        require(disk ? restored && *restored == *page : !restored,
            "RAM eviction did not preserve the configured SSD policy");
        cache.blocks.set_hot_limit(4);
        cache.replace({}, a.data(), a.size(), page);
        cache.blocks.flush();
        require(cache.metrics().resident_bytes <= 4, "oversized allocation bypassed the reduced budget");
    }
    for (const bool disk : {false, true}) {
        PrefixBlockStoreConfig config{inspect_root, disk ? "disposable-ram-ssd" : "disposable-ram", 4,
            disk ? 4096ULL : 0ULL, 8, 8};
        config.spill_hot_on_eviction = true;
        PagedPrefixCache cache(config);
        const std::vector<std::int64_t> a{1,2,3,4}, b{5,6,7,8}, c{9,10,11,12};
        const auto first = cache.store({}, a.data(), a.size(), payload({1,2,3,4}));
        const auto second = cache.store({}, b.data(), b.size(), payload({5,6,7,8}));
        cache.blocks.pin({first, second});
        cache.blocks.flush();
        require(cache.metrics().disk_bytes == 0, "RAM hits must not write through to SSD");
        require(cache.blocks.load(first).has_value(), "first RAM hit missing");
        cache.store({}, c.data(), c.size(), payload({9,10,11,12}));
        cache.blocks.flush();
        require(cache.metrics().hot_bytes == 8, "pinned prefixes exceeded disposable RAM budget");
        require(cache.metrics().disk_blocks == (disk ? 1 : 0), "LRU eviction did not spill to enabled SSD");
        require(cache.match(a).matched_tokens == 4, "most recent RAM prefix evicted");
        require(cache.match(b).matched_tokens == (disk ? 4 : 0), "LRU victim retention incorrect");
        require(cache.blocks.set_hot_limit(4) == 4, "partial RAM reclaim failed");
        require(cache.blocks.set_hot_limit(0) == 4, "complete RAM reclaim failed");
        require(cache.metrics().hot_bytes == 0 && cache.metrics().pending_bytes == 0,
            "reclaimed prefixes still hold RAM");
        require(cache.blocks.load(second).has_value() == disk, "SSD restore/discard behavior incorrect");
        cache.blocks.set_hot_limit(8);
        cache.blocks.set_disk_limit(0);
        cache.blocks.flush();
        cache.store({}, a.data(), a.size(), payload({1,2,3,4}));
        cache.blocks.set_hot_limit(0);
        require(cache.metrics().disk_bytes == 0 && !cache.blocks.load(first), "disabling SSD still retained an evicted prefix");
    }
    {
        PrefixBlockStoreConfig config{inspect_root, "ram-pressure", 4, 0, 8, 8};
        config.spill_hot_on_eviction = true;
        std::atomic<std::uint64_t> available{100};
        config.available_ram_bytes = [&] { return available.load(); };
        config.min_free_ram_bytes = 8;
        PagedPrefixCache cache(config);
        const std::vector<std::int64_t> tokens{1,2,3,4};
        auto hash = cache.store({}, tokens.data(), tokens.size(), payload({1,2,3,4}));
        cache.blocks.pin({hash});
        require(cache.blocks.reserve_ram(96) == 4 && cache.metrics().hot_bytes == 0,
            "higher priority RAM allocation did not reclaim prefixes first");
        hash = cache.store({}, tokens.data(), tokens.size(), payload({1,2,3,4}));
        available = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (cache.metrics().hot_bytes && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        require(cache.metrics().hot_bytes == 0 && !cache.blocks.load(hash), "host pressure must reclaim pinned RAM without a request");
    }
    {
        PrefixBlockStoreConfig config{inspect_root, "text-record-test", 4, 4096, 4096, 8};
        config.model_path = inspect_root / u8"sample-\u03A9-\U0001F31F.gguf";
        PagedPrefixCache cache(config);
        const std::vector<std::int64_t> sequence{1, 2, 3, 4};
        const auto hash = cache.store({}, sequence.data(), 4, payload({1, 2}));
        cache.blocks.flush();
        const auto name = block_hash_hex(hash);
        const auto directory = inspect_root / block_hash_hex(cache.compatibility_hash());
        const auto block = directory / name.substr(0, 2) / (name + ".mfqkv");
        const auto text = std::filesystem::path(block.string() + ".tokens");
        require(std::filesystem::file_size(text) == 108 + 4 * 8, "token record has incorrect size");
#ifndef _WIN32
        require((std::filesystem::status(text).permissions() & std::filesystem::perms::others_read)
            == std::filesystem::perms::none, "token record is publicly readable");
#endif
        std::ifstream record(text, std::ios::binary);
        std::array<char, 8> magic{};
        record.read(magic.data(), magic.size());
        require(std::string(magic.data(), 6) == "MFQTXT", "token record has incorrect header");
        record.seekg(108);
        for (const auto token : sequence) {
            std::array<unsigned char, 8> bytes{};
            record.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
            require(record.good() && bytes[0] == token && std::all_of(bytes.begin() + 1, bytes.end(),
                [](unsigned char value) { return value == 0; }), "token record did not retain original IDs");
        }
        require(std::filesystem::exists(directory / "identity.txt"), "model cache identity is missing");
        const auto identity = PrefixBlockStore::inspect_directory(inspect_root).identities.at(
            block_hash_hex(cache.compatibility_hash()));
        const auto expected = config.model_path.u8string();
        require(identity.model_path == std::string(expected.begin(), expected.end()), "model path lost UTF-8 characters");
        record.close();
        std::filesystem::remove(block);
        std::filesystem::remove(text);
        require(cache.blocks.refresh_disk_index() == 1, "external deletion did not refresh native cache index");
        require(cache.metrics().hot_blocks == 0 && cache.metrics().disk_blocks == 0,
            "deleted cache retained stale hot payloads");
        require(cache.match(sequence).matched_tokens == 0, "deleted cache still matched");
        cache.store({}, sequence.data(), 4, payload({1, 2}));
        cache.blocks.flush();
        cache.blocks.clear();
        require(!std::filesystem::exists(text), "clearing left a token sidecar behind");
    }
    {
        PrefixBlockStoreConfig config{inspect_root, "disk-reserve-test", 4, 4096, 4096, 8};
        config.min_disk_free_bytes = std::numeric_limits<std::uint64_t>::max();
        PagedPrefixCache cache(config);
        const std::vector<std::int64_t> sequence{1, 2, 3, 4};
        cache.store({}, sequence.data(), 4, payload({1, 2}));
        cache.blocks.flush();
        require(cache.metrics().low_disk_space_skips == 1 && cache.metrics().failed_writes == 1,
            "disk reserve did not reject the write");
        require(cache.metrics().disk_blocks == 0 && cache.match(sequence).matched_tokens == 4,
            "disk-full guard broke the RAM cache");
    }
    for (const auto ram : {0ULL, 8ULL}) {
        PrefixBlockStoreConfig config{inspect_root, "bounded-failed-spills-" + std::to_string(ram), 4, 4096, ram, 8};
        config.spill_hot_on_eviction = true;
        config.min_disk_free_bytes = std::numeric_limits<std::uint64_t>::max();
        config.max_pending_bytes = ram ? 4096 : 0;
        PagedPrefixCache cache(config);
        for (std::int64_t n = 0; n < 64; ++n) {
            const std::int64_t tokens[]{n, 2, 3, 4};
            cache.store({}, tokens, 4, payload({1, 2, 3, 4}));
            cache.blocks.flush();
        }
        const auto metrics = cache.metrics();
        require(metrics.failed_writes >= 62 && !metrics.disk_blocks, "fault injection missed the SSD writer");
        require(metrics.hot_bytes <= ram && metrics.dirty_bytes <= ram && !metrics.pending_bytes,
            "repeated SSD failures accumulated unbounded dirty prefix blocks");
        require(cache.match({63, 2, 3, 4}).matched_tokens == (ram ? 4 : 0),
            "failed SSD writes displaced the latest RAM checkpoint");
    }
    std::filesystem::remove_all(inspect_root);
    const auto tail_root = temporary_directory();
    for (const bool disk : {false, true}) {
        const PrefixBlockStoreConfig config{tail_root, disk ? "tail-disk" : "tail-ram", 4,
            disk ? 4096U : 0U, disk ? 0U : 4096U, 8};
        const std::vector<std::int64_t> sequence{1, 2, 3, 4, 5, 6, 7};
        {
            PagedPrefixCache cache(config);
            const auto parent = cache.store({}, sequence.data(), 4, payload({1}));
            cache.store(parent, sequence.data() + 4, 2, payload({2}));
            cache.store(parent, sequence.data() + 4, 3, payload({3}));
            require(cache.match(sequence).matched_tokens == 7, "longest tail did not match");
            require(cache.match({1, 2, 3, 4, 5, 6, 8}).matched_tokens == 6,
                "divergent tail did not fall back");
            require(cache.match({1, 2, 3, 4, 5}).matched_tokens == 4,
                "tail matched an incomplete token sequence");
            cache.blocks.flush();
        }
        if (disk) {
            PagedPrefixCache cache(config);
            const auto match = cache.match(sequence);
            require(match.matched_tokens == 7 && match.blocks.size() == 2,
                "tail index did not survive restart");
            require(cache.blocks.load_prefix(match.blocks).size() == 2, "tail payload did not reload");
            cache.blocks.clear();
            require(cache.match(sequence).matched_tokens == 0, "cleared tail still matched");
        }
    }
    std::filesystem::remove_all(tail_root);
    const auto growing_root = temporary_directory();
    {
        PagedPrefixCache cache({growing_root, "growing-tails", 8, 4096, 64, 8});
        const std::vector<std::int64_t> sequence{1, 2, 3, 4, 5, 6};
        const std::vector<std::int64_t> branch{1, 2, 99};
        cache.store({}, branch.data(), branch.size(), payload({9}));
        for (std::size_t count = 2; count <= sequence.size(); ++count) {
            cache.store({}, sequence.data(), count, payload({static_cast<std::uint8_t>(count)}));
            cache.blocks.flush();
        }
        require(cache.metrics().disk_blocks == 3, "growing tails retained obsolete snapshots");
        require(cache.match(sequence).matched_tokens == 6, "newest tail was discarded");
        require(cache.match({1, 2, 3, 4, 5, 99}).matched_tokens == 5, "previous tail fallback was discarded");
        require(cache.match(branch).matched_tokens == 3, "unrelated branch tail was discarded");
        require(cache.blocks.set_hot_limit(0) > 0 && cache.metrics().hot_bytes == 0, "online hot budget did not trim RAM");
        require(cache.blocks.load_prefix(cache.match(sequence).blocks).size() == 1, "hot budget change deleted durable cache");
        require(cache.metrics().hot_bytes == 0, "disabled hot tier retained restored payloads");
        cache.blocks.set_disk_limit(0);
        cache.blocks.flush();
        require(cache.metrics().disk_bytes == 0,
            "online SSD disable retained durable cache");
        cache.blocks.set_disk_limit(4096);
        cache.store({}, sequence.data(), sequence.size(), payload({6}));
        cache.store({}, sequence.data(), sequence.size() - 1, payload({5}));
        cache.store({}, branch.data(), branch.size(), payload({9}));
        cache.blocks.flush();
        require(cache.metrics().disk_blocks == 3, "online SSD enable did not resume writes");
    }
    {
        PagedPrefixCache cache({growing_root, "growing-tails", 8, 4096, 0, 8});
        require(cache.match({1, 2, 3, 4, 5, 6}).matched_tokens == 6, "tail cleanup broke restart reuse");
        require(cache.metrics().disk_blocks == 3, "restart restored discarded tail versions");
        const std::vector<std::int64_t> full{1, 2, 3, 4, 5, 6, 7, 8};
        cache.store({}, full.data(), full.size(), payload({8}));
        cache.blocks.flush();
        require(cache.metrics().disk_blocks == 3, "full block left superseded tail versions");
        require(cache.match(full).matched_tokens == 8, "full block was not reusable");
    }
    std::filesystem::remove_all(growing_root);
    const auto budgets_root = temporary_directory();
    {
        PagedPrefixCache cache({budgets_root, "concurrent-budgets", 4, 0, 4096, 64});
        std::thread budgets([&] {
            for (std::size_t index = 0; index < 64; ++index) {
                cache.blocks.set_disk_limit(index % 2 ? 4096 : 16384);
                cache.blocks.set_hot_limit(index % 2 ? 0 : 4096);
                cache.blocks.trim_hot(0);
            }
        });
        for (std::int64_t index = 0; index < 64; ++index) {
            const std::vector<std::int64_t> sequence{index, 1, 2, 3};
            cache.store({}, sequence.data(), sequence.size(), payload({1, 2, 3}));
            (void)cache.metrics();
        }
        budgets.join();
        cache.blocks.set_disk_limit(0);
        cache.blocks.set_hot_limit(0);
        cache.blocks.flush();
        const auto stats = cache.metrics();
        require(stats.disk_bytes == 0 && stats.hot_bytes == 0 && stats.pending_bytes == 0,
            "concurrent budget updates left pending or over-budget cache data");
        const auto identity = budgets_root /
            block_hash_hex(sha256("concurrent-budgets")) / "identity.txt";
        require(std::filesystem::exists(identity), "enabling SSD cache did not persist its identity");
    }
    std::filesystem::remove_all(budgets_root);
    const auto binding_root = temporary_directory();
    {
        auto cache = std::make_shared<PagedPrefixCache>(PrefixBlockStoreConfig{binding_root, "bound-disk", 4, 200, 0, 8});
        tyloi::engine::PagedSessionBindings bindings(cache, 16);
        const std::vector<std::int64_t> a{1, 2, 3, 4}, b{5, 6, 7, 8};
        const auto first_block = cache->store({}, a.data(), 4, payload({1}));
        cache->blocks.flush();
        bindings.bind("idle-a", {first_block}, 4);
        const auto second_block = cache->store({}, b.data(), 4, payload({2}));
        cache->blocks.flush();
        bindings.bind("idle-b", {second_block}, 4);
        require(cache->metrics().disk_bytes <= 200, "idle session pins bypassed the SSD budget");
        require(cache->match(a).matched_tokens == 0 && cache->match(b).matched_tokens == 4, "SSD LRU did not evict the older idle session");
        require(bindings.clear() == 2, "stale bindings could not be released safely");
    }
    {
        auto cache = std::make_shared<PagedPrefixCache>(PrefixBlockStoreConfig{binding_root, "bound-ram", 4, 0, 4, 8});
        tyloi::engine::PagedSessionBindings bindings(cache, 16);
        const std::vector<std::int64_t> sequence{1, 2, 3, 4};
        const auto block = cache->store({}, sequence.data(), 4, payload({1, 2, 3, 4}));
        bindings.bind("idle-ram", {block}, 4);
        require(cache->blocks.set_hot_limit(0) == 4, "idle session bypassed the RAM budget");
        require(cache->match(sequence).matched_tokens == 0, "evicted RAM-only prefix still matched");
        require(bindings.close("idle-ram") == 1, "evicted RAM-only binding could not be closed");
    }
    std::filesystem::remove_all(binding_root);
    require(
        block_hash_hex(sha256("abc")) ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "SHA-256 implementation mismatch");

    const auto root = temporary_directory();
    const std::vector<std::int64_t> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9};
    BlockHash first{};
    BlockHash second{};
    {
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            root,
            "model-sha|layout-v1|fp16",
            4,
            4096,
            64,
            2,
        });
        BlockHash parent{};
        first = cache.store(parent, tokens.data(), 4, payload({10, 11, 12}));
        second = cache.store(
            first, tokens.data() + 4, 4, payload({20, 21, 22, 23}));
        cache.blocks.flush();

        const auto match = cache.match(tokens);
        require(match.matched_tokens == 8, "longest prefix match failed");
        require(match.blocks.size() == 2, "prefix block chain length mismatch");
        require(match.blocks[0] == first && match.blocks[1] == second,
                "prefix block chain mismatch");
        const auto shared_chain = cache.blocks.load_prefix(match.blocks);
        require(shared_chain.size() == 2,
                "shared prefix chain load length mismatch");
        require(*shared_chain[0] == std::vector<std::uint8_t>({10, 11, 12}) &&
                    *shared_chain[1] ==
                        std::vector<std::uint8_t>({20, 21, 22, 23}),
                "shared prefix chain payload mismatch");
        const auto loaded = cache.blocks.load(second);
        require(loaded && *loaded == std::vector<std::uint8_t>({20, 21, 22, 23}),
                "hot block load mismatch");

        const auto duplicate = cache.store(
            first, tokens.data() + 4, 4, payload({99}));
        require(duplicate == second, "content address changed on duplicate store");
        const auto original = cache.blocks.load(second);
        require(original && *original == std::vector<std::uint8_t>({20, 21, 22, 23}),
                "duplicate store replaced deterministic block content");
        const auto replaced = cache.replace(
            first,
            tokens.data() + 4,
            4,
            payload({30, 31, 32, 33, 34}));
        require(replaced == second,
                "payload refresh changed the content-addressed block hash");
        const auto refreshed = cache.blocks.load(second);
        require(refreshed &&
                    *refreshed ==
                        std::vector<std::uint8_t>({30, 31, 32, 33, 34}),
                "pending payload refresh was not immediately visible");
        cache.blocks.flush();
        const auto stats = cache.metrics();
        require(stats.writes == 3, "unexpected physical write count");
        require(stats.deduplicated_writes == 1, "deduplication was not counted");
        require(stats.disk_blocks == 2, "disk block count mismatch");
    }

    {
        auto cache = std::make_shared<PagedPrefixCache>(
            PrefixBlockStoreConfig{
                root,
                "model-sha|layout-v1|fp16",
                4,
                4096,
                64,
                2,
            });
        tyloi::engine::PagedSessionBindings bindings(cache, 2);
        bindings.bind("first", {first}, 4);
        require(bindings.fork("first", "fork") == 1,
                "paged session fork failed");
        require(bindings.sessions() == 2 && bindings.tokens() == 8,
                "paged session telemetry mismatch");
        bindings.bind("new", {first, second}, 8);
        require(bindings.close("first") == 0,
                "paged session LRU eviction failed");
        require(bindings.sessions() == 2 && bindings.tokens() == 12,
                "paged session replacement telemetry mismatch");
        require(bindings.clear() == 2 && bindings.sessions() == 0 &&
                    bindings.tokens() == 0,
                "paged session clear failed");
    }

    const auto namespace_dir =
        root / block_hash_hex(sha256("model-sha|layout-v1|fp16"));
    const auto stale_temporary = namespace_dir / ".mfqkv.tmp.1.1";
    const auto in_progress = namespace_dir / ".mfqkv.tmp.2.1";
    const auto unrelated = namespace_dir / "notes.tmp.fixture";
    for (const auto& file : {stale_temporary, in_progress, unrelated})
        std::ofstream(file, std::ios::binary) << "incomplete";
    for (const auto& file : {stale_temporary, unrelated})
        std::filesystem::last_write_time(file, std::filesystem::file_time_type::clock::now() - std::chrono::hours(48));
    {
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            root,
            "model-sha|layout-v1|fp16",
            4,
            4096,
            0,
            2,
        });
        const auto match = cache.match(tokens);
        require(match.matched_tokens == 8, "restart prefix recovery failed");
        const auto loaded = cache.blocks.load(first);
        require(loaded && *loaded == std::vector<std::uint8_t>({10, 11, 12}),
                "restart disk load mismatch");
        const auto replaced = cache.blocks.load(second);
        require(replaced &&
                    *replaced ==
                        std::vector<std::uint8_t>({30, 31, 32, 33, 34}),
                "refreshed payload did not survive restart");
        require(!std::filesystem::exists(stale_temporary),
                "stale temporary write was not removed during recovery");
        require(std::filesystem::exists(in_progress), "recovery deleted a concurrent prefix write");
        require(std::filesystem::exists(unrelated), "recovery removed an unrelated file");
    }

    {
        PagedPrefixCache incompatible(PrefixBlockStoreConfig{
            root,
            "different-model",
            4,
            4096,
            0,
            2,
        });
        require(
            incompatible.match(tokens).matched_tokens == 0,
            "compatibility namespace isolation failed");
    }

    const auto semantic_root = temporary_directory();
    {
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            semantic_root,
            "semantic-invalidation",
            4,
            0,
            64,
            2,
        });
        const auto block = cache.store(
            BlockHash{}, tokens.data(), 4, payload({1, 3, 5, 7}));
        require(cache.match(tokens).matched_tokens == 4,
                "hot-only block was not indexed");
        require(cache.blocks.invalidate(block),
                "semantic invalidation did not remove the block");
        require(cache.match(tokens).matched_tokens == 0,
                "semantically invalid block remained matchable");
        require(!cache.blocks.invalidate(block),
                "semantic invalidation reported a missing block");
        require(cache.metrics().corrupt_blocks == 1,
                "semantic invalidation metric was not stable");
    }
    std::filesystem::remove_all(semantic_root);

    const auto effective_metrics_root = temporary_directory();
    {
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            effective_metrics_root,
            "effective-match-metrics",
            4,
            0,
            64,
            2,
        });
        (void)cache.store(
            BlockHash{}, tokens.data(), 4, payload({2, 4, 6, 8}));
        require(
            cache.match(tokens, {}, false).matched_tokens == 4,
            "unrecorded prefix probe failed");
        require(cache.metrics().queries == 0,
                "unrecorded prefix probe changed query metrics");
        cache.record_match(4);
        cache.record_match(0);
        const auto stats = cache.metrics();
        require(stats.queries == 2 && stats.hits == 1 &&
                    stats.hit_tokens == 4,
                "effective prefix metrics were not recorded exactly");
    }
    std::filesystem::remove_all(effective_metrics_root);

    const auto multiprocess_root = temporary_directory();
    {
        const PrefixBlockStoreConfig config{
            multiprocess_root,
            "cross-process-upgrade",
            4,
            4096,
            0,
            2,
        };
        PagedPrefixCache upgrading_writer(config);
        PagedPrefixCache stale_writer(config);
        const auto block = upgrading_writer.replace(
            BlockHash{},
            tokens.data(),
            4,
            payload({21, 22, 23, 24, 25}));
        upgrading_writer.blocks.flush();
        require(
            stale_writer.store(
                BlockHash{},
                tokens.data(),
                4,
                payload({1, 2})) == block,
            "stale writer changed the shared block identity");
        stale_writer.blocks.flush();
        PagedPrefixCache reader(config);
        const auto loaded = reader.blocks.load(block);
        require(
            loaded &&
                *loaded == std::vector<std::uint8_t>({21, 22, 23, 24, 25}),
            "stale writer downgraded a cross-process checkpoint payload");
    }
    std::filesystem::remove_all(multiprocess_root);

    {
        PrefixBlockStoreConfig config;
        config.cache_dir = root / "shared-namespace-clear";
        config.compatibility_key = "shared-clear";
        config.block_size_tokens = 4;
        config.max_disk_bytes = 4096;
        config.max_pending_bytes = 0;
        config.min_disk_free_bytes = 0;
        PagedPrefixCache first(config);
        const auto local = first.store({}, tokens.data(), 4, payload({1, 2}));
        PagedPrefixCache second(config);
        const std::int64_t later[]{31, 32, 33, 34};
        const auto foreign = second.store({}, later, 4, payload({3, 4}));
        require(first.metrics().disk_blocks == 1 && second.metrics().disk_blocks == 2,
                "shared clear fixture did not give the first owner a stale index");

        auto other_config = config;
        other_config.compatibility_key = "other-clear";
        PagedPrefixCache other(other_config);
        const auto unrelated = other.store({}, later, 4, payload({5, 6}));
        auto lease = second.blocks.borrow(foreign);
        require(bool(lease), "shared clear fixture did not retain a second-owner lease");
        bool busy = false;
        try { first.blocks.clear(); }
        catch (const std::system_error& error) {
            if (error.code() != std::errc::device_or_resource_busy) throw;
            busy = true;
        }
        require(busy && first.blocks.load(local) == std::vector<std::uint8_t>({1, 2}) &&
                    lease->read_range(0, 2) == std::vector<std::uint8_t>({3, 4}) &&
                    other.blocks.load(unrelated) == std::vector<std::uint8_t>({5, 6}),
                "busy clear changed a page in the shared directory");
        lease.reset();

        require(first.blocks.clear() == 2 && first.metrics().disk_blocks == 0 &&
                    second.metrics().disk_blocks == 0 && !first.blocks.borrow(local) &&
                    !second.blocks.borrow(foreign),
                "clear left a second-owner page in the same namespace");
        require(other.blocks.load(unrelated) == std::vector<std::uint8_t>({5, 6}),
                "clear removed another namespace's page");
    }

    {
        const auto header_root = root / "header-chain-validation";
        const std::vector<std::int64_t> header_tokens{61, 62, 63, 64};
        BlockHash block{};
        {
            PagedPrefixCache cache(PrefixBlockStoreConfig{
                header_root,
                "header-chain-validation",
                4,
                4096,
                0,
                2,
            });
            BlockHash parent{};
            block = cache.store(
                parent,
                header_tokens.data(),
                4,
                payload({31, 32, 33}));
            cache.blocks.flush();
        }
        const auto block_text = block_hash_hex(block);
        const auto block_path =
            header_root /
            block_hash_hex(sha256("header-chain-validation")) /
            block_text.substr(0, 2) /
            (block_text + ".mfqkv");
        {
            std::fstream file(
                block_path,
                std::ios::binary | std::ios::in | std::ios::out);
            require(
                static_cast<bool>(file),
                "cannot open block header for corruption test");
            constexpr std::streamoff token_count_offset =
                8 + 4 + 32 + 32 + 32 + 4;
            const std::array<char, 4> partial_count{1, 0, 0, 0};
            file.seekp(token_count_offset);
            file.write(partial_count.data(), partial_count.size());
        }
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            header_root,
            "header-chain-validation",
            4,
            4096,
            0,
            2,
        });
        require(cache.match(header_tokens).matched_tokens == 0,
                "a partial disk block was accepted as a full prefix block");
        require(cache.metrics().corrupt_blocks == 1,
                "invalid disk block metadata was not rejected on match");
        require(!std::filesystem::exists(block_path),
                "invalid disk block metadata was not removed");
    }

    {
        const auto lru_root = root / "restart-lru-test";
        const std::vector<std::int64_t> old_tokens{31, 32, 33, 34};
        const std::vector<std::int64_t> new_tokens{41, 42, 43, 44};
        std::uint64_t one_file_bytes = 0;
        {
            PagedPrefixCache cache(PrefixBlockStoreConfig{
                lru_root,
                "restart-lru",
                4,
                4096,
                0,
                2,
            });
            BlockHash parent{};
            (void)cache.store(
                parent, old_tokens.data(), old_tokens.size(), payload({1, 2, 3}));
            cache.blocks.flush();
            one_file_bytes = cache.metrics().disk_bytes;
            require(one_file_bytes > 0, "restart LRU fixture was not persisted");
        }
        {
            PagedPrefixCache cache(PrefixBlockStoreConfig{
                lru_root,
                "restart-lru",
                4,
                one_file_bytes,
                0,
                2,
            });
            BlockHash parent{};
            (void)cache.store(
                parent, new_tokens.data(), new_tokens.size(), payload({4, 5, 6}));
            cache.blocks.flush();
            require(cache.match(new_tokens).matched_tokens == 4,
                    "new block was treated as oldest after restart");
            require(cache.match(old_tokens).matched_tokens == 0,
                    "restart LRU did not evict the older persisted block");
        }
    }

    {
        const auto recovery_root = root / "scan-recovery-test";
        std::filesystem::path canonical;
        {
            PagedPrefixCache cache(PrefixBlockStoreConfig{
                recovery_root,
                "scan-recovery",
                4,
                4096,
                0,
                2,
            });
            BlockHash parent{};
            const auto hash = cache.store(
                parent, tokens.data(), 4, payload({7, 8, 9}));
            cache.blocks.flush();
            const auto text = block_hash_hex(hash);
            canonical = recovery_root /
                block_hash_hex(sha256("scan-recovery")) /
                text.substr(0, 2) /
                (text + ".mfqkv");
        }
        const auto invalid_dir = canonical.parent_path().parent_path() / "ff";
        std::filesystem::create_directories(invalid_dir);
        const auto duplicate = invalid_dir /
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff.mfqkv";
        std::filesystem::copy_file(canonical, duplicate);
        const auto truncated = invalid_dir /
            "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee.mfqkv";
        {
            std::ofstream output(truncated, std::ios::binary);
            output << "incomplete";
        }
        {
            PagedPrefixCache cache(PrefixBlockStoreConfig{
                recovery_root,
                "scan-recovery",
                4,
                4096,
                0,
                2,
            });
            require(!std::filesystem::exists(duplicate),
                    "non-canonical duplicate cache block survived recovery");
            require(!std::filesystem::exists(truncated),
                    "truncated cache block survived recovery");
            require(cache.metrics().corrupt_blocks == 2,
                    "rejected startup cache blocks were not counted");
            require(cache.match(tokens).matched_tokens == 4,
                    "valid block was lost during startup recovery");
        }
    }

    {
        const auto pin_root = root / "pin-test";
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            pin_root,
            "pin-before-write",
            4,
            1,
            0,
            2,
        });
        BlockHash parent{};
        const auto pinned = cache.store(
            parent, tokens.data(), 4, payload({1, 2, 3, 4}));
        cache.blocks.pin({pinned});
        cache.blocks.flush();
        require(cache.metrics().disk_blocks == 1,
                "pending pinned block was evicted after write");
        cache.blocks.unpin({pinned});
        require(cache.metrics().disk_blocks == 0,
                "unpinned over-budget block was not evicted");
    }

    {
        PrefixBlockStoreConfig config{root / "switch-tier", "switch-tier", 4, 4096, 4096, 2};
        {
            PagedPrefixCache disk(config);
            disk.store({}, tokens.data(), 4, payload({1, 2, 3, 4}));
            disk.blocks.flush();
            require(disk.metrics().disk_blocks == 1, "disk prefix setup failed");
        }
        config.max_disk_bytes = 0;
        {
            PagedPrefixCache memory(config);
            require(!memory.match(tokens).matched_tokens && !memory.metrics().disk_blocks,
                "RAM-only cache read a previous SSD prefix");
            const auto other = std::vector<std::int64_t>{9, 8, 7, 6};
            memory.store({}, other.data(), 4, payload({9}));
            memory.blocks.flush();
            require(memory.match(other).matched_tokens == 4, "RAM-only cache missed its own prefix");
        }
        config.max_disk_bytes = 4096;
        {
            PagedPrefixCache disk(config);
            require(disk.match(tokens).matched_tokens == 4 && disk.metrics().disk_blocks == 1,
                "opening a RAM-only cache erased the previous SSD prefix");
        }
        config.max_disk_bytes = 0;
        {
            PagedPrefixCache memory(config);
            memory.blocks.set_disk_limit(4096);
            memory.blocks.flush();
            require(memory.match(tokens).matched_tokens == 4,
                "enabling SSD after RAM-only startup missed the existing prefix");
        }
    }
    {
        PrefixBlockStoreConfig config{root / "switch-pins", "switch-pins", 4, 4096, 4096, 2};
        const std::vector<std::int64_t> other{9,8,7,6};
        BlockHash pinned, replaced;
        {
            PagedPrefixCache disk(config);
            pinned = disk.store({}, tokens.data(), 4, payload({1}));
            replaced = disk.store({}, other.data(), 4, payload({2}));
            disk.blocks.flush();
        }
        config.max_disk_bytes = 0;
        PagedPrefixCache memory(config);
        memory.blocks.pin({pinned});
        memory.store({}, other.data(), 4, payload({3}));
        memory.blocks.set_disk_limit(4096);
        memory.blocks.flush();
        memory.blocks.trim_hot();
        require(!memory.blocks.load(replaced), "SSD activation resurrected stale RAM data");
        memory.blocks.set_disk_limit(1);
        memory.blocks.flush();
        require(memory.blocks.load(pinned).has_value(), "SSD activation lost a live pin");
        memory.blocks.unpin({pinned});
    }
    {
        const auto hot_only_root = root / "hot-only-test";
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            hot_only_root,
            "hot-only",
            4,
            0,
            4096,
            2,
        });
        BlockHash parent{};
        const auto hot = cache.store(
            parent, tokens.data(), 4, payload({5, 6, 7, 8}));
        const auto duplicate = cache.store(
            parent, tokens.data(), 4, payload({9, 9, 9, 9}));
        cache.blocks.flush();
        const auto stats = cache.metrics();
        require(duplicate == hot, "RAM-only duplicate changed its block hash");
        require(stats.disk_blocks == 0 && stats.hot_blocks == 1,
                "RAM-only prefix block did not survive disk eviction");
        require(stats.writes == 0 && stats.failed_writes == 0,
                "RAM-only prefix cache performed a disk write");
        require(stats.deduplicated_writes == 1,
                "RAM-only duplicate store was not deduplicated");
        require(cache.match(tokens).matched_tokens == 4,
                "RAM-only prefix block was not matched");
        const auto loaded = cache.blocks.load(hot);
        require(loaded && *loaded == std::vector<std::uint8_t>({5, 6, 7, 8}),
                "RAM-only prefix block could not be loaded");
        require(
            cache.replace(
                parent,
                tokens.data(),
                4,
                payload({10, 11, 12, 13})) == hot,
            "RAM-only payload refresh changed its block hash");
        const auto refreshed = cache.blocks.load(hot);
        require(refreshed &&
                    *refreshed == std::vector<std::uint8_t>({10, 11, 12, 13}),
                "RAM-only payload refresh was not visible");
        cache.blocks.pin({hot});
        require(cache.blocks.trim_hot() == 0,
                "trim discarded a pinned RAM-only prefix block");
        cache.blocks.unpin({hot});
        require(cache.blocks.trim_hot() == 4,
                "trim did not reclaim an unpinned RAM-only prefix block");
        require(!cache.blocks.load(hot),
                "trimmed RAM-only prefix block remained readable");
        require(!std::filesystem::exists(hot_only_root),
                "RAM-only prefix cache created a disk payload");
    }

    {
        PrefixBlockStoreConfig cfg{root / "append-prefix", "append", 4, 0, 3};
        cfg.retain_tail_versions = 0;
        cfg.spill_hot_on_eviction = true;
        PagedPrefixCache cache(cfg);
        const std::vector<std::int64_t> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9};
        const auto parent = cache.store({}, tokens.data(), 4, payload({1}));
        const auto stale = cache.store(parent, tokens.data() + 4, 2, payload({2}));
        const auto child = cache.store(parent, tokens.data() + 4, 4, payload({3}));
        const auto prefix = cache.match(tokens, {}, false);
        require(prefix.matched_tokens == 8, "append did not find its parent pages");
        cache.store(child, tokens.data() + 8, 1, payload({4}));
        require(cache.match(tokens).matched_tokens == tokens.size() && !cache.blocks.load(stale),
                "appending a checkpoint evicted a reused parent ahead of an obsolete tail");
        require(cache.metrics().hits == 1, "append lookup inflated the prefix hit count");
    }

    {
        PrefixBlockStoreConfig cfg{root / "shared-prefix", "shared", 4, 0, 3};
        cfg.retain_tail_versions = 0;
        cfg.spill_hot_on_eviction = true;
        PagedPrefixCache cache(cfg);
        const std::vector<std::int64_t> system{1, 2, 3, 4, 5};
        const auto first = cache.store({}, system.data(), 4, payload({1}), "k");
        const auto tail = cache.store(first, system.data() + 4, 1, payload({2}), "k");
        const std::vector<std::int64_t> branch{5, 6, 7, 8};
        const auto stale = cache.store(first, branch.data(), 2, payload({3}), "k");
        cache.blocks.touch_hot_prefix(system.data(), system.size(), "k");
        cache.store(first, branch.data(), 4, payload({4}), "k");
        require(cache.metrics().hot_bytes == 3 && cache.metrics().hits == 0,
                "refreshing a shared prefix changed its size or lookup count");
        require(cache.match(system, "k").matched_tokens == system.size() && !cache.blocks.load(stale),
                "shared prefix refresh lost an ancestor or evicted the partial checkpoint");
        cache.blocks.touch_hot_prefix(system.data(), system.size(), "other");
        require(cache.blocks.trim_hot(0) == 3 && !cache.blocks.load(tail),
                "refreshing an existing prefix pinned it");
    }

    {
        const auto trim_root = root / "hot-trim-test";
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            trim_root,
            "hot-trim",
            4,
            4096,
            4096,
            2,
        });
        BlockHash parent{};
        const auto block = cache.store(
            parent, tokens.data(), 4, payload({12, 13, 14, 15}));
        const auto second = cache.store(
            block, tokens.data(), 4, payload({16, 17, 18, 19}));
        cache.blocks.flush();
        require(cache.metrics().hot_bytes == 8,
                "durable block was not promoted into the hot tier");
        require(cache.blocks.trim_hot(4) == 4,
                "hot trim did not report released durable payload bytes");
        const auto trimmed = cache.metrics();
        require(trimmed.hot_bytes == 4 && trimmed.disk_blocks == 2,
                "hot trim deleted or retained the wrong cache tier");
        const auto restored = cache.blocks.load_prefix({block, second});
        require(restored.size() == 2 &&
                    *restored[0] == std::vector<std::uint8_t>({12, 13, 14, 15}) &&
                    *restored[1] == std::vector<std::uint8_t>({16, 17, 18, 19}),
                "trimmed hot chain could not be restored from SSD");
        require(cache.metrics().disk_hits == 1,
                "cold restore after hot trim was not recorded");
    }

    {
        const auto byte_root = root / "pending-byte-test";
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            byte_root,
            "pending-byte-budget",
            4,
            4096,
            64,
            64,
            3,
        });
        BlockHash parent{};
        (void)cache.store(
            parent, tokens.data(), 4, payload({1, 2, 3, 4}));
        const auto stats = cache.metrics();
        require(stats.writes == 1,
                "oversized pending payload did not write inline");
        require(stats.pending_writes == 0 && stats.pending_bytes == 0,
                "inline write retained pending payload memory");
        require(stats.pending_max_bytes == 3,
                "pending payload byte budget was not reported");
        auto page = std::make_shared<std::vector<std::uint8_t>>(1, 7);
        page->reserve(128);
        cache.replace(parent, tokens.data(), 4, page);
        require(cache.metrics().writes == 2 && cache.metrics().resident_bytes == 0,
                "a short payload with a large backing allocation bypassed the pending limit");
    }

    {
        const auto clear_root = root / "concurrent-clear-test";
        constexpr std::size_t payload_size = 16ULL * 1024ULL * 1024ULL;
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            clear_root,
            "concurrent-clear",
            4,
            64ULL * 1024ULL * 1024ULL,
            0,
            1,
            1,
            1,
        });
        const auto mutable_payload =
            std::make_shared<std::vector<std::uint8_t>>(payload_size, 0x5a);
        const std::shared_ptr<const std::vector<std::uint8_t>> large_payload =
            mutable_payload;
        std::atomic<bool> store_finished{false};
        std::thread writer([&] {
            BlockHash parent{};
            (void)cache.store(
                parent, tokens.data(), 4, large_payload);
            store_finished = true;
        });
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::seconds(2);
        bool observed_inline_write = false;
        while (!store_finished && std::chrono::steady_clock::now() < deadline) {
            if (cache.metrics().pending_writes == 1) {
                observed_inline_write = true;
                break;
            }
            std::this_thread::yield();
        }
        if (!observed_inline_write) writer.join();
        require(observed_inline_write,
                "concurrent clear fixture did not overlap an inline write");
        (void)cache.blocks.clear();
        writer.join();
        const auto stats = cache.metrics();
        require(stats.pending_writes == 0 && stats.disk_blocks == 0 &&
                    stats.hot_blocks == 0,
                "clear returned before an overlapping inline write drained");
        require(cache.match(tokens).matched_tokens == 0,
                "overlapping inline write survived clear");
    }

    {
        const auto clear_root = root / "queued-clear-test";
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            clear_root,
            "queued-clear",
            4,
            8ULL * 1024ULL * 1024ULL,
            0,
            128,
            8ULL * 1024ULL * 1024ULL,
        });
        const auto mutable_payload =
            std::make_shared<std::vector<std::uint8_t>>(
                64ULL * 1024ULL, 0x6b);
        const std::shared_ptr<const std::vector<std::uint8_t>> queued_payload =
            mutable_payload;
        std::promise<void> resume;
        std::future<std::size_t> clearing;
        struct ResumeWriter {
            std::promise<void>& resume;
            bool resumed = false;
            void release() {
                if (resumed) return;
                resume.set_value();
                resumed = true;
            }
            ~ResumeWriter() { release(); }
        } resume_writer{resume};
        const auto paused = std::make_shared<std::promise<void>>();
        auto worker_paused = paused->get_future();
        const auto resume_signal = resume.get_future().share();
        const auto caller = std::this_thread::get_id();
        auto first_payload = std::shared_ptr<const std::vector<std::uint8_t>>(
            new std::vector<std::uint8_t>{0x6a},
            [paused, resume_signal, caller](const std::vector<std::uint8_t>* value) {
                delete value;
                // A synchronous store/ownership failure must unwind normally.
                if (std::this_thread::get_id() == caller) return;
                paused->set_value();
                resume_signal.wait();
            });
        const std::int64_t first_tokens[]{901, 902, 903, 904};
        (void)cache.store({}, first_tokens, 4, std::move(first_payload));
        constexpr auto deadline = std::chrono::seconds(5);
        require(worker_paused.wait_for(deadline) == std::future_status::ready,
                "queued clear fixture did not pause its asynchronous writer");
        require(cache.metrics().writes == 1, "queued clear fixture failed to write its first page");
        std::array<std::int64_t, 4> queued_tokens{};
        constexpr std::size_t queued = 4;
        for (std::size_t index = 0; index < queued; ++index) {
            for (std::size_t token = 0; token < queued_tokens.size(); ++token) {
                queued_tokens[token] = static_cast<std::int64_t>(
                    index * queued_tokens.size() + token + 1000);
            }
            BlockHash parent{};
            (void)cache.store(
                parent,
                queued_tokens.data(),
                queued_tokens.size(),
                queued_payload);
        }
        require(cache.metrics().pending_writes == queued,
                "queued clear fixture did not build a write backlog");
        clearing = std::async(std::launch::async, [&] { return cache.blocks.clear(); });
        const bool cleared_while_paused = clearing.wait_for(deadline) == std::future_status::ready;
        resume_writer.release();
        (void)clearing.get();
        require(cleared_while_paused, "clear waited for queued writes while the writer was paused");
        const auto stats = cache.metrics();
        require(stats.pending_writes == 0 && stats.pending_bytes == 0 &&
                    stats.disk_blocks == 0 && stats.hot_blocks == 0,
                "clear retained a queued prefix write");
        require(stats.writes < queued + 1,
                "clear flushed queued prefix writes before deleting them");

        PagedPrefixCache sibling(PrefixBlockStoreConfig{
            clear_root, "queued-clear-sibling", 4, 8ULL * 1024ULL * 1024ULL, 0, 32});
        const auto kept = sibling.store({}, tokens.data(), 4, payload({1, 2, 3, 4}));
        sibling.blocks.flush();
        auto reader = sibling.blocks.borrow(kept);
        require(bool(reader), "Busy clear fixture did not retain a directory reader");
        std::vector<BlockHash> accepted;
        for (std::int64_t index = 0; index < 16; ++index) {
            const std::int64_t next[]{2000 + index * 4, 2001 + index * 4, 2002 + index * 4, 2003 + index * 4};
            accepted.push_back(cache.store({}, next, 4, queued_payload));
        }
        bool busy = false;
        try { cache.blocks.clear(); }
        catch (const std::system_error& error) {
            if (error.code() != std::errc::device_or_resource_busy) throw;
            busy = true;
        }
        require(busy && reader->read_range(0, 4) == std::vector<std::uint8_t>({1, 2, 3, 4}),
                "Busy clear changed another owner's borrowed directory bytes");
        cache.blocks.flush();
        require(cache.metrics().writes == stats.writes + accepted.size(),
                "Busy clear canceled accepted writes");
        const auto loaded = cache.blocks.load_prefix(accepted);
        require(loaded.size() == accepted.size() &&
                    std::all_of(loaded.begin(), loaded.end(), [&](const auto& value) { return *value == *queued_payload; }),
                "Busy clear did not preserve every queued payload");
        reader.reset();
        const std::int64_t sibling_tokens[]{3001, 3002, 3003, 3004};
        const auto sibling_queued = sibling.store({}, sibling_tokens, 4, queued_payload);
        cache.blocks.clear();
        require(cache.metrics().disk_blocks == 0 && !cache.blocks.borrow(accepted.front()) &&
                    sibling.blocks.load(kept) == std::vector<std::uint8_t>({1, 2, 3, 4}) &&
                    sibling.blocks.load(sibling_queued) == *queued_payload,
                "Clear canceled another namespace's accepted write");
    }

    {
        const auto concurrent_root = root / "concurrent-load-test";
        std::vector<std::int64_t> concurrent_tokens(32);
        for (std::size_t index = 0; index < concurrent_tokens.size(); ++index) {
            concurrent_tokens[index] = static_cast<std::int64_t>(index + 100);
        }
        {
            PagedPrefixCache cache(PrefixBlockStoreConfig{
                concurrent_root,
                "concurrent-load",
                4,
                1024 * 1024,
                0,
                16,
            });
            BlockHash parent{};
            for (std::size_t offset = 0; offset < concurrent_tokens.size();
                 offset += 4) {
                parent = cache.store(
                    parent,
                    concurrent_tokens.data() + offset,
                    4,
                    payload({1, 3, 5, 7, 9}));
            }
            cache.blocks.flush();
        }
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            concurrent_root,
            "concurrent-load",
            4,
            1024 * 1024,
            0,
            16,
        });
        std::atomic<int> failures{0};
        std::vector<std::thread> callers;
        for (int caller = 0; caller < 4; ++caller) {
            callers.emplace_back([&] {
                for (int iteration = 0; iteration < 4; ++iteration) {
                    const auto match = cache.match(concurrent_tokens);
                    const auto loaded = cache.blocks.load_prefix(match.blocks);
                    if (loaded.size() != 8 || loaded.front()->at(2) != 5) {
                        ++failures;
                    }
                }
            });
        }
        for (auto& caller : callers) caller.join();
        require(failures.load() == 0,
                "concurrent shared prefix loads were inconsistent");
    }

    const auto second_text = block_hash_hex(second);
    const auto block_file =
        root /
        block_hash_hex(sha256("model-sha|layout-v1|fp16")) /
        second_text.substr(0, 2) /
        (second_text + ".mfqkv");
    require(std::filesystem::is_regular_file(block_file),
            "cache block file is missing");
    {
        std::fstream file(block_file, std::ios::binary | std::ios::in | std::ios::out);
        require(static_cast<bool>(file), "cannot open block for corruption test");
        file.seekp(-1, std::ios::end);
        char byte = 0;
        file.write(&byte, 1);
    }
    {
        PagedPrefixCache cache(PrefixBlockStoreConfig{
            root,
            "model-sha|layout-v1|fp16",
            4,
            4096,
            0,
            2,
        });
        const auto match = cache.match(tokens);
        require(match.matched_tokens == 8,
                "corrupt block was not indexed for validation");
        const auto loaded = cache.blocks.load_prefix(match.blocks);
        require(loaded.size() == 1 &&
                    *loaded.front() == std::vector<std::uint8_t>({10, 11, 12}),
                "batch load did not stop at the corrupt block");
        require(cache.metrics().corrupt_blocks == 1,
                "corrupt block was not counted");
    }

    std::filesystem::remove_all(root);
    if (const auto* enabled = std::getenv("TYLOINFER_PREFIX_CACHE_BENCHMARK");
        enabled != nullptr && enabled[0] == '1') {
        run_benchmark();
    }
    {
        auto directory=temporary_directory();
        auto long_directory=directory;
        while(long_directory.native().size()<320)long_directory/="cache-segment";
        tyloi::cache::PrefixBlockStoreConfig cfg;cfg.cache_dir=long_directory;
        cfg.compatibility_key="long-path";cfg.block_size_tokens=4;cfg.min_disk_free_bytes=0;
        tyloi::cache::BlockHash hash;
        const std::vector<std::uint8_t> payload{1,3,5,7};
        const std::int64_t tokens[]{11,12,13,14};
        {
            tyloi::cache::PagedPrefixCache cache(cfg);
            hash=cache.store({},tokens,4,std::make_shared<std::vector<std::uint8_t>>(payload));cache.blocks.flush();
            require(cache.metrics().failed_writes==0 && cache.metrics().disk_blocks==1,
                "long cache path prevented durable prefix writes");
        }
        {
            tyloi::cache::PagedPrefixCache cache(cfg);
            const auto loaded=cache.blocks.load(hash);
            require(loaded && *loaded==payload,"long cache path could not be restored after restart");
            const auto lease=cache.blocks.borrow(hash);
            require(lease && lease->read_range(1,2)==std::vector<std::uint8_t>({3,5}),
                "long cache path could not supply a borrowed KV range");
        }
        std::filesystem::remove_all(tyloi::native_path(directory));
    }
    std::cout << "MFQ paged prefix cache tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "mfq-paged-prefix-cache-test: " << error.what() << '\n';
    return 1;
}
