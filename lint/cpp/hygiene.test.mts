import assert from 'node:assert/strict';
import test from 'node:test';
import { hygiene } from './hygiene.ts';
import { buildGraph } from './includes.ts';
import { forbiddenEdge } from './rules.ts';

await test('test checks survive NDEBUG, ignoring comments, strings, production and HIP', () => {
  const files = new Map([
    ['engine/backends/cuda/tests/case.cu', '#include <cassert>\nassert /* comment */ (ok);'],
    ['tests/helper.h', '#pragma once\n#include "assert.h"\nstatic_assert(true); // assert(false)'],
    ['other/foo_test.mm', 'const char* s = "assert(false)";\nassert(false);'],
    ['backends/hip/tests/foo.cpp', 'assert(false);'],
    ['engine/foo.cpp', 'assert(false);'],
  ]);
  assert.deepEqual(
    hygiene(files).map((issue) => issue.line),
    [1, 2, 2, 2],
  );
});

await test('environment access and TYLOINFER literals are banned outside tests', () => {
  const files = new Map([
    [
      'engine/worker/runtime.cpp',
      'std::getenv("TYLOINFER_WORKER");\nconst auto name = "TYLOINFER_LITERAL";',
    ],
    ['engine/backends/cuda/native.cuh', '_dupenv_s(&value, nullptr, "CUDA_SETTING");'],
    ['backends/hip/kernel.hip', '_wgetenv(L"TYLOINFER_HIP");'],
    ['optimizations/q.cu', '// getenv("TYLOINFER_COMMENT")\nconst auto raw = R"(TYLOINFER_OPT)";'],
    ['engine/backends/cuda/kernels/preamble.inc', 'const auto value = "TYLOINFER_INC";'],
    ['engine/state/config.h', 'const auto value = "TYLOINFER_HEADER";'],
    ['engine/worker/macros.h', '#if TYLOINFER_HAS_CUDA\nint value;'],
    ['engine/tests/runtime.cpp', 'std::getenv("TYLOINFER_TEST");'],
    ['backends/metal/profile_test.cpp', 'const auto value = "TYLOINFER_TEST";'],
    ['other/runtime.cpp', 'std::getenv("TYLOINFER_OTHER");'],
  ]);
  assert.deepEqual(
    hygiene(files)
      .filter((issue) => issue.summary === 'environment access is forbidden')
      .map(({ file, line }) => [file, line]),
    [
      ['engine/worker/runtime.cpp', 1],
      ['engine/worker/runtime.cpp', 2],
      ['engine/backends/cuda/native.cuh', 1],
      ['backends/hip/kernel.hip', 1],
      ['optimizations/q.cu', 2],
      ['engine/backends/cuda/kernels/preamble.inc', 1],
      ['engine/state/config.h', 1],
    ],
  );
});

await test('each CTest alias of a skipping executable needs its own skip code', () => {
  for (const result of ['77', 'test_check::skip_test("missing")']) {
    const files = new Map([
      ['tests/foo_test.cpp', 'int main() { return ' + result + '; }'],
      [
        'tests/CMakeLists.txt',
        `
        add_executable(binary foo_test.cpp)
        add_test(NAME first COMMAND binary)
        add_test(NAME second COMMAND binary --other)
        add_test(NAME third COMMAND binary --third)
        set_tests_properties(first second third PROPERTIES LABELS gpu-fast)
        # set_tests_properties(second PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(second PROPERTIES SKIP_RETURN_CODE 1)
        set_tests_properties(first third PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
      `,
      ],
    ]);
    assert.deepEqual(
      hygiene(files).map((issue) => issue.summary),
      ['second requires SKIP_RETURN_CODE 77'],
    );
  }
});

await test('CTest registrations carry exactly one standard label, preserving selectors', () => {
  const files = new Map([
    ['backends/hip/CMakeLists.txt', 'add_test(NAME legacy COMMAND binary)'],
    [
      'tests/CMakeLists.txt',
      `
      add_test(NAME missing COMMAND binary)
      add_test(unknown binary)
      set_tests_properties(unknown PROPERTIES LABELS quick)
      add_test(NAME both COMMAND binary)
      set_tests_properties(both PROPERTIES LABELS "gpu-fast;cpu")
      add_test(NAME valid COMMAND binary)
      set_tests_properties(valid PROPERTIES LABELS "cpu;tyloi-host")
      tyloinfer_test(real-weights integration)
      tyloinfer_test(gpu-heavy expensive)
      mfq_add_cuda_test(gpu-fast small foo.cu)
      mfq_add_cuda_test(fast invalid foo.cu)
    `,
    ],
  ]);
  assert.deepEqual(
    hygiene(files).map((issue) => issue.summary),
    ['missing', 'unknown', 'both', 'invalid'].map(
      (name) => name + ' requires one standard CTest label',
    ),
  );
});

await test('a CPU alias of a GPU test must opt in to skipping', () => {
  const files = new Map([
    ['tests/gpu.cu', 'int main() { return 77; }'],
    [
      'tests/CMakeLists.txt',
      `
      mfq_add_cuda_test(gpu-fast binary gpu.cu)
      tyloinfer_test(cpu alias binary --host)
      tyloinfer_test(cpu allowed binary --other)
      set_tests_properties(allowed PROPERTIES SKIP_RETURN_CODE 77)
    `,
    ],
  ]);
  assert.deepEqual(
    hygiene(files).map((issue) => issue.summary),
    ['alias requires SKIP_RETURN_CODE 77'],
  );
});

await test('the shared check header is allowed in both test directories and standalone test files', () => {
  const target = 'tests/support/check.h';
  for (const file of [
    'engine/tensor/tests/unit.cpp',
    'engine/tensor/tensor_contract_test.cpp',
    'engine/tensor/tensor.cpp',
  ]) {
    const isTest = file !== 'engine/tensor/tensor.cpp';
    assert.equal(forbiddenEdge({ file, target, kind: 'local', line: 1 }), !isTest);
    assert.equal(hygiene(new Map([[file, 'assert(false);']])).length, Number(isTest));
  }
});

await test('skip checks follow target_sources and project and CUDA source roots', () => {
  const files = new Map([
    ['engine/tensor/branch_test.cpp', 'int main() { return missing ? 77 : 0; }'],
    ['engine/backends/cuda/tests/exit.cu', 'void stop() { std::exit(77); }'],
    ['tests/other.cpp', 'int main() { return available ? 0 : 77; }'],
    ['tests/ordinary.cpp', 'int main() { return value == 77 ? 1 : 0; }'],
    [
      'tests/CMakeLists.txt',
      `
      add_executable(branch)
      target_sources(branch PRIVATE "\${PROJECT_SOURCE_DIR}/engine/tensor/branch_test.cpp")
      add_executable(gpu \${TYLOINFER_CUDA_ROOT}/tests/exit.cu)
      add_executable(other other.cpp)
      add_executable(ordinary ordinary.cpp)
      tyloinfer_test(cpu branch)
      tyloinfer_test(cpu gpu)
      tyloinfer_test(cpu other)
      tyloinfer_test(cpu ordinary)
    `,
    ],
  ]);
  assert.deepEqual(
    hygiene(files).map((issue) => issue.summary),
    ['branch', 'gpu', 'other'].map((name) => name + ' requires SKIP_RETURN_CODE 77'),
  );
});

await test('header governance flags missing guards, duplicates, unused, self-only, and micro-headers', () => {
  const files = new Map([
    ['engine/engine.h', '#pragma once\nint entry();\n'],
    ['engine/foo/missing_guard.h', 'int unguarded();\n'],
    ['engine/foo/guarded_ifndef.h', '#ifndef FOO_GUARD\n#define FOO_GUARD\nint ok();\n#endif\n'],
    ['engine/foo/bom_guard.h', '\uFEFF#pragma once\nint ok_bom();\n'],
    ['engine/foo/orphan.h', '#pragma once\nint orphan();\n'],
    ['engine/foo/self_only.h', '#pragma once\nint self_only();\n'],
    ['engine/foo/self_only.cpp', '#include "self_only.h"\n'],
    ['engine/foo/micro.h', '#pragma once\nint tiny();\n'],
    ['engine/foo/cmake_used.h', '#pragma once\nint embedded();\n'],
    ['engine/foo/CMakeLists.txt', 'set(EMBED cmake_used.h)\n'],
    ['engine/foo/xmacro.cuh', 'int X;\n'],
    [
      'engine/foo/main.cpp',
      [
        '#include "missing_guard.h"',
        '#include "guarded_ifndef.h"',
        '#include "bom_guard.h"',
        '#include "micro.h"',
        '#include "xmacro.cuh"',
        '#include "xmacro.cuh"',
        '#include <vector>',
        '#include <vector>',
        '#ifdef COND',
        '#include <string>',
        '#else',
        '#include <string>',
        '#endif',
      ].join('\n'),
    ],
    [
      'engine/foo/other.cpp',
      '#include "missing_guard.h"\n#include "guarded_ifndef.h"\n#include "bom_guard.h"\n',
    ],
    ['backends/hip/orphan_hip.h', 'int ignored_hip();\n'],
  ]);
  const graph = buildGraph(files);
  const summaries = hygiene(files, graph)
    .map(({ file, summary }) => [file, summary])
    .sort((a, b) => a[0]!.localeCompare(b[0]!) || a[1]!.localeCompare(b[1]!));
  assert.deepEqual(summaries, [
    ['engine/foo/main.cpp', 'duplicate include vector'],
    ['engine/foo/micro.h', 'single-consumer micro-header'],
    ['engine/foo/missing_guard.h', 'header missing include guard'],
    ['engine/foo/orphan.h', 'unused header'],
    ['engine/foo/self_only.h', 'header is only included by its own source'],
  ]);
});
