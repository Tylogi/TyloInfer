#pragma once

#include "api/failure.h"
#include "instance.h"
#include "jobs/jobs.h"
#include "storage/sqlite.h"

#include <chrono>
#include <filesystem>
#include <future>
#include <stdexcept>
#include <thread>
#include <vector>

namespace server_test {

namespace job_fixture {
struct Directory {
    std::filesystem::path root = std::filesystem::current_path() /
        ("tyloinfer-jobs-" + tyloi::server::normalize_uuid({}));
    Directory() {
        if (!std::filesystem::create_directory(root))
            throw std::runtime_error("cannot create job test directory");
    }
    ~Directory() {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
};
} // namespace job_fixture

#define JOB_CHECK(value) do { if (!(value)) throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #value); } while (false)

inline void jobs_checks() {
    using namespace tyloi::server;
    using namespace std::chrono_literals;
    using Json = nlohmann::json;
    job_fixture::Directory directory;
    Storage storage(directory.root / "jobs.sqlite3");
    const auto failure = [](std::exception_ptr exception) { return describe_failure(exception).detail; };
    const auto rejected = [](Jobs::Error::Kind kind, auto action) {
        try { action(); JOB_CHECK(false); } catch (const Jobs::Error& error) { JOB_CHECK(error.kind == kind); }
    };
    std::string successful;
    {
        Jobs jobs(storage, failure);
        const auto wait = [&](const std::string& id) {
            const auto deadline = std::chrono::steady_clock::now() + 5s;
            while (std::chrono::steady_clock::now() < deadline) {
                auto job = jobs.get(id);
                if (Jobs::terminal(job)) return job;
                std::this_thread::sleep_for(1ms);
            }
            throw std::runtime_error("job did not terminate");
        };
        std::promise<void> entered;
        auto ready = entered.get_future();
        const auto running = jobs.submit("fixture.wait", {}, [&](const Jobs::Control& control) -> Json {
            entered.set_value();
            while (!control.cancelled) std::this_thread::sleep_for(1ms);
            control.checkpoint(); return {};
        });
        JOB_CHECK(ready.wait_for(5s) == std::future_status::ready);
        std::vector<std::string> queued;
        for (int i = 0; i < 16; ++i) queued.push_back(jobs.submit("fixture.queued", {}, [](const Jobs::Control&) { return Json::object(); }));
        rejected(Jobs::Error::conflict, [&] { jobs.erase(running); });
        rejected(Jobs::Error::conflict, [&] { jobs.erase(queued.front()); });
        JOB_CHECK(jobs.clear() == 0);
        const auto listing = jobs.list()["data"];
        JOB_CHECK(listing.size() == 17 && jobs.list(1, 0)["data"][0] == listing[0] && jobs.list(1, 1)["data"][0] == listing[1]);
        JOB_CHECK(jobs.list(100, 0, "running")["data"][0]["id"] == running);
        JOB_CHECK(jobs.list(100, 0, "queued", "fixture.queued")["data"].size() == 16);
        JOB_CHECK(jobs.list(100, 0, "running", "fixture.queued")["data"].empty());
        JOB_CHECK(jobs.list(100, 100)["data"].empty());
        rejected(Jobs::Error::invalid, [&] { jobs.list(0); });
        rejected(Jobs::Error::invalid, [&] { jobs.list(1001); });
        rejected(Jobs::Error::invalid, [&] { jobs.list(100, 0, "other"); });
        rejected(Jobs::Error::invalid, [&] { jobs.list(100, 0, {}, "a' OR 1=1"); });
        try { jobs.submit("fixture.full", {}, [](const Jobs::Control&) { return Json(); }); JOB_CHECK(false); }
        catch (const Jobs::Error& error) { JOB_CHECK(error.kind == Jobs::Error::full); }
        JOB_CHECK(jobs.cancel(queued.front())["status"] == "cancelled");
        JOB_CHECK(jobs.cancel(running)["cancel_requested"] == true);
        JOB_CHECK(wait(running)["status"] == "cancelled");
        for (const auto& id : queued) wait(id);
        successful = jobs.submit("fixture.progress", {}, [](const Jobs::Control& control) {
            for (int i = 0; i < 270; ++i) control.progress("loading");
            return Json{{"instance_id", "result"}};
        });
        const auto done = wait(successful);
        JOB_CHECK(done["status"] == "succeeded" && done["result"]["instance_id"] == "result");
        JOB_CHECK(jobs.cancel(successful)["status"] == "succeeded");
        try { jobs.events(successful, 0); JOB_CHECK(false); }
        catch (const Jobs::Error& error) { JOB_CHECK(error.kind == Jobs::Error::expired); }
        const auto cursor = done["last_sequence"].get<std::int64_t>();
        JOB_CHECK(jobs.events(successful, cursor - 256)["data"].size() == 256);
        JOB_CHECK(jobs.events(successful, cursor)["data"].empty());
        JOB_CHECK(jobs.events(successful, cursor - 1)["data"][0]["progress"] == 1);
        const auto failed = jobs.submit("fixture.fail", {}, [](const Jobs::Control&) -> Json {
            throw ModelError(ModelError::Kind::invalid, "unsupported_requirement", "unsupported context");
        });
        JOB_CHECK(wait(failed)["error"]["code"] == "unsupported_requirement");
        {
            auto access = storage.access();
            sqlite::execute(access.database, "CREATE TRIGGER reject_archive BEFORE UPDATE OF archived_at ON jobs "
                "BEGIN SELECT RAISE(ABORT,'archive failure'); END");
        }
        const auto count = jobs.list()["data"].size();
        try { jobs.erase(failed); JOB_CHECK(false); } catch (const sqlite::Error&) {}
        try { jobs.clear(); JOB_CHECK(false); } catch (const sqlite::Error&) {}
        JOB_CHECK(jobs.list()["data"].size() == count && jobs.get(failed)["status"] == "failed");
        { auto access = storage.access(); sqlite::execute(access.database, "DROP TRIGGER reject_archive"); }
        jobs.erase(failed);
        rejected(Jobs::Error::not_found, [&] { jobs.get(failed); });
        rejected(Jobs::Error::not_found, [&] { jobs.events(failed, 0); });
        rejected(Jobs::Error::not_found, [&] { jobs.cancel(failed); });
        rejected(Jobs::Error::not_found, [&] { jobs.erase(failed); });
        std::promise<void> stopping_entered;
        auto stopping_ready = stopping_entered.get_future();
        const auto stopping = jobs.submit("fixture.stop", {}, [&](const Jobs::Control& control) -> Json {
            stopping_entered.set_value();
            while (!control.cancelled) std::this_thread::sleep_for(1ms);
            control.checkpoint(); return {};
        });
        JOB_CHECK(stopping_ready.wait_for(5s) == std::future_status::ready);
        bool executed = false;
        const auto pending = jobs.submit("fixture.pending", {}, [&](const Jobs::Control&) { executed = true; return Json(); });
        jobs.request_stop();
        try { jobs.submit("fixture.rejected", {}, [](const Jobs::Control&) { return Json(); }); JOB_CHECK(false); }
        catch (const Jobs::Error& error) { JOB_CHECK(error.kind == Jobs::Error::stopping); }
        jobs.shutdown();
        JOB_CHECK(!executed && jobs.get(pending)["status"] == "cancelled");
        JOB_CHECK(jobs.get(stopping)["status"] == "cancelled");
    }
    const auto interrupted = normalize_uuid({});
    {
        auto access = storage.access();
        sqlite::Statement insert(access.database, "INSERT INTO jobs(id,kind,status,payload_json,progress,cancel_requested,created_at,updated_at) VALUES(?,'model.load','running','{}',0,0,'now','now')");
        insert.bind(1, interrupted); insert.step();
    }
    {
        Jobs restarted(storage, failure);
        JOB_CHECK(restarted.get(interrupted)["status"] == "interrupted");
        JOB_CHECK(restarted.get(successful)["status"] == "succeeded");
        {
            auto access = storage.access();
            sqlite::Statement lineage(access.database, "INSERT INTO artifact_lineage VALUES('fixture','workspace://model','model',?,'fixture.progress','[]','{}','{}','now')");
            lineage.bind(1, successful); lineage.step();
        }
        const auto count = restarted.list()["data"].size();
        JOB_CHECK(restarted.clear() == count && restarted.clear() == 0 && restarted.list()["data"].empty());
        rejected(Jobs::Error::not_found, [&] { restarted.get(interrupted); });
        rejected(Jobs::Error::not_found, [&] { restarted.get(successful); });
        auto access = storage.access();
        sqlite::Statement preserved(access.database, "SELECT COUNT(*) FROM jobs j JOIN job_events e ON e.job_id=j.id "
            "JOIN artifact_lineage a ON a.producer_job_id=j.id WHERE j.id=? AND j.archived_at IS NOT NULL");
        preserved.bind(1, successful); preserved.step(); JOB_CHECK(preserved.column(0) == "256");
    }
    {
        Jobs restarted(storage, failure);
        JOB_CHECK(restarted.list()["data"].empty());
        rejected(Jobs::Error::not_found, [&] { restarted.get(successful); });
    }
}

#undef JOB_CHECK

} // namespace server_test
