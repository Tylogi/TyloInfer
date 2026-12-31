#pragma once

#include "routed_resident_overlap_cases.h"

namespace tyloi::cuda::test {
namespace routed_graph_route_dtype_detail {
using resident_overlap_detail::close;
using resident_overlap_detail::experts;
using resident_overlap_detail::require;
using resident_overlap_detail::routes;
using resident_overlap_detail::width;
} // namespace routed_graph_route_dtype_detail
void verify_routed_graph_route_dtypes(const std::shared_ptr<encoding::TqTable>& table, Executor& executor);
} // namespace tyloi::cuda::test
