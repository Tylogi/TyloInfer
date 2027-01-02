#include "engine/util/log.h"

int main() {
    using tyloi::util::set_log_level;
    int evaluated = 0;
    LOG_DBG("suppressed %d", ++evaluated);
    LOG_INF("suppressed %d", ++evaluated);
    if (evaluated != 0)
        return 1;
    LOG_WRN("warn ");
    LOG_ERR("error ");
    set_log_level("debug");
    LOG_DBG("%s ", "debug");
    set_log_level("info");
    LOG_DBG("suppressed");
    LOG_INF("info ");
    set_log_level("warning");
    LOG_INF("suppressed");
    LOG_WRN("warning ");
    set_log_level("error");
    LOG_WRN("suppressed");
    LOG_ERR("error ");
    set_log_level("off");
    LOG_WRN("suppressed %d", ++evaluated);
    LOG_ERR("suppressed %d", ++evaluated);
    if (evaluated != 0)
        return 1;
    set_log_level("warn");
    LOG_WRN("warn ");
    set_log_level("none");
    LOG_ERR("suppressed");
    set_log_level(tyloi::util::LogLevel::debug);
    LOG_DBG("debug\n");
}
