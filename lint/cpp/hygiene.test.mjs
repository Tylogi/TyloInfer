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
