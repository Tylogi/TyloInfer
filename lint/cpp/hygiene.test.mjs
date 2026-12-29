import assert from 'node:assert/strict';
import test from 'node:test';
import { hygiene } from './hygiene.ts';

test('test checks survive NDEBUG, ignoring comments, strings, production and HIP', () => {
  const files = new Map([
    ['engine/backends/cuda/tests/case.cu', '#include <cassert>\nassert /* comment */ (ok);'],
    ['tests/helper.h', '#include "assert.h"\nstatic_assert(true); // assert(false)'],
    ['other/foo_test.mm', 'const char* s = "assert(false)";\nassert(false);'],
    ['backends/hip/tests/foo.cpp', 'assert(false);'],
    ['engine/foo.cpp', 'assert(false);'],
  ]);
  assert.deepEqual(
    hygiene(files).map((issue) => issue.line),
    [1, 2, 1, 2],
  );
});

test('each CTest alias of a skipping executable needs its own skip code', () => {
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

test('CTest registrations carry exactly one standard label, preserving selectors', () => {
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

test('a CPU alias of a GPU test must opt in to skipping', () => {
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
