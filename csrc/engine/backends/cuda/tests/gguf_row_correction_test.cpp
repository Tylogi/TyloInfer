#include "weight_loader_cases.h"
#include "gguf_row_correction_cases.h"
#include "execution_fixture.h"
#include "engine/io/path.h"
#include "engine/weights/source/row_residual.h"
#include "tests/row_residual_fixture.h"

#include <filesystem>
#include <iostream>
#include <memory>

void check_gguf_row_correction(int argc, char** argv) {
    using namespace tyloi::cuda::test::gguf_row_correction;
    const auto run = [](const std::filesystem::path& dense, const std::filesystem::path& routed) {
        TestExecution execution;
        check_dense(execution, std::make_shared<const tyloi::RowResidualFile>(dense));
        const auto correction = std::make_shared<const tyloi::RowResidualFile>(routed);
        check_routed(execution, correction);
        check_routed(execution, correction, true);
    };
    if (argc == 4) {
        run(tyloi::path_from_utf8(argv[2]), tyloi::path_from_utf8(argv[3]));
    } else {
        if (argc != 2)
            throw std::runtime_error("use --row-correction-check with zero or two residual fixtures");
        const RowResidualFixture dense(10, width), routed(3 * width, width);
        run(dense.path(), routed.path());
    }
    std::cout << "PASS: GGUF row corrections with rotation, parallel projections, row replay and routed FFN\n";
}
