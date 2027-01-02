import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import test, { type TestContext } from 'node:test';
import { buildGraph } from './includes.ts';
import type { Diagnostic } from './rules.ts';

function fixture(t: TestContext, files: Record<string, string>) {
  const root = mkdtempSync(join(tmpdir(), 'tylo-deps-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  function write(file: string, source: string) {
    const path = join(root, 'csrc', file);
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, source);
  }
  for (const [file, source] of Object.entries(files)) write(file, source);
  function run(status: number, ...args: string[]) {
    const result = spawnSync(
      process.execPath,
      [join(import.meta.dirname, 'check.ts'), '--root', root, ...args],
      { encoding: 'utf8' },
    );
    assert.equal(result.status, status, result.stderr + result.stdout);
    return result.stdout;
  }
  function scan(status: number, ...args: string[]) {
    return JSON.parse(run(status, '--json', ...args)) as {
      diagnostics: Diagnostic[];
      stale: string[];
      accepted: number;
    };
  }
  return { root, write, run, scan };
}

await test('extract literal directives at physical lines and resolve local, csrc, then engine', () => {
  const main = [
    '// #include <fstream>',
    '/*',
    '#include "bogus.h"',
    '*/ const char* s = "/* \\"";',
    'auto source = u8R"tag(',
    '#include "bogus.h"',
    ')tag";',
    "auto n = 1'000; char q = '\\'';",
    '// skip \\',
    '#include "bogus.h"',
    '/* prefix */ # include /* inner */ "a.h"',
    '#include \\',
    ' "b.h"',
    '#include <c.h>',
    '#include "csrc/engine/../engine/x/a.h"',
    '#include <nlohmann/json.hpp>',
    '#include <hip/hip_runtime.h>',
    '#include <memory>',
    '#include <httplib.h>',
    '#include "ggml.h"',
    '#include "ggml-impl.h"',
    '#include "common.cuh"',
    '#include "metal/abi/Gguf.h"',
  ].join('\r\n');
  const graph = buildGraph(
    new Map([
      ['engine/x/a.mm', main],
      ['engine/x/a.h', ''],
      ['a.h', ''],
      ['b.h', ''],
      ['engine/b.h', ''],
      ['engine/c.h', ''],
      ['engine/memory.h', ''],
      ['engine/tensor/encoding/ggml/include/ggml.h', ''],
      ['engine/tensor/encoding/ggml/src/ggml-impl.h', ''],
      ['engine/backends/cuda/kernels/ggml/common.cuh', ''],
      ['engine/backends/metal/ops/gguf/runtime/metal/abi/Gguf.h', ''],
    ]),
  );
  assert.deepEqual(
    graph.get('engine/x/a.mm')?.map(({ line, kind, target }) => [line, kind, target]),
    [
      [11, 'local', 'engine/x/a.h'],
      [12, 'local', 'b.h'],
      [14, 'local', 'engine/c.h'],
      [15, 'local', 'engine/x/a.h'],
      [16, 'external', 'nlohmann/json.hpp'],
      [17, 'sdk', 'hip/hip_runtime.h'],
      [18, 'standard', 'memory'],
      [19, 'external', 'httplib.h'],
      [20, 'local', 'engine/tensor/encoding/ggml/include/ggml.h'],
      [21, 'local', 'engine/tensor/encoding/ggml/src/ggml-impl.h'],
      [22, 'local', 'engine/backends/cuda/kernels/ggml/common.cuh'],
      [23, 'local', 'engine/backends/metal/ops/gguf/runtime/metal/abi/Gguf.h'],
    ],
  );
});

await test('C1–C5 allow public contracts, private device code, and isolated implementation dependencies', (t) => {
  const { scan } = fixture(t, {
    'engine/tensor/types.h':
      '#pragma once\n#include <array>\n#include <cstddef>\n#include <cstdint>',
    'engine/tensor/tensor.h': '#pragma once\n#include "types.h"\n#include <memory>',
    'engine/media/decode.h':
      '#pragma once\n#include "engine/requests/media.h"\n#include "tensor/types.h"',
    'engine/media/decode.mm': '#include "decode.h"\n#include <AVFoundation/AVFoundation.h>',
    'engine/media/other.cpp': '#include "decode.h"',
    'engine/text/jinja/runtime.h': '#pragma once\n#include <fstream>',
    'engine/text/chat/format.cpp':
      '#include "engine/text/jinja/runtime.h"\n#include <nlohmann/json.hpp>',
    'engine/text/chat/extra.cpp': '#include "engine/text/jinja/runtime.h"',
    'engine/requests/media.h': '#pragma once\n#include <string>',
    'transport/rpc/transport.h': '#pragma once\n#include "common.pb.h"',
    'transport/rpc/transport.cpp': '#include "transport.h"',
    'transport/rpc/common.pb.h': '',
    'engine/engine.h':
      '#pragma once\n#include "engine/requests/media.h"\n#include "tensor/tensor.h"',
    'engine/engine.cpp': '#include "engine/engine.h"\n#include "tensor/tensor.h"',
    'plugins/abi.h': '#pragma once\n#include <stdint.h>',
    'engine/plugins/loader.cpp': '#include "plugins/abi.h"',
    'optimizations/fast/op.cu': '#include "plugins/abi.h"\n#include <cuda_runtime.h>',
    'engine/backends/cuda/op_internal.h': '#pragma once\n#include <cublasLt.h>',
    'engine/backends/cuda/op_a.cpp': '#include "op_internal.h"',
    'engine/backends/cuda/op_b.cpp': '#include "op_internal.h"',
    'engine/backends/metal/kernel.h':
      '#pragma once\n#include <Metal/Metal.h>\n#include <mlx/mlx.h>',
    'engine/backends/metal/kernel_a.mm': '#include "kernel.h"',
    'engine/backends/metal/kernel_b.mm': '#include "kernel.h"',
    'host/meta.cpp': '#include <nlohmann/json.hpp>\n#include "transport/rpc/server.h"',
    'apps/main.cpp': '#include "engine/engine.h"',
  });
  assert.deepEqual(scan(0).diagnostics, []);
});

await test('C1 enforces the direct matrix including relative paths, SDKs and package boundaries', (t) => {
  const files = {
    'engine/engine.h': '#include "../host/h.h" // lint-disable\n#include "transport/x.h"',
    'host/h.h': '',
    'transport/x.h': '',
    'engine/io/file.cc': '#include "requests/chat.h"',
    'engine/requests/chat.h': '',
    'engine/weights/load.cpp': '#include "../backends/cuda/native.cuh"',
    'engine/models/load.cpp': '#include "backends/cuda/native.cuh"',
    'engine/backends/cuda/native.cuh': '',
    'engine/memory/m.c': '#include "engine/models/load.cpp"',
    'engine/tensor/t.m': '#include <cuda_runtime_api.h>',
    'engine/requests/processor.cpp': '#include "engine/weights/load.cpp"',
    'transport/rpc/server.cpp': '#include "engine/text/chat/private.h"\n#include <httplib.h>',
    'plugins/loader.cpp': '#include <mlx/mlx.h>\n#include <hip/hip_runtime.h>',
    'optimizations/fast/kernel.cu':
      '#include "optimizations/other/f.h"\n#include "engine/engine.h"',
    'apps/main.cpp': '#include "engine/backends/cuda/native.cuh"',
    'host/main.cpp': '#include "engine/generation/x.h"',
  };
  const { scan } = fixture(t, files);
  const direct = scan(1).diagnostics.filter((d) => d.rule === 'C1');
  assert.equal(direct.length, 16);
  for (const [file, source] of Object.entries(files)) {
    if (source)
      assert(
        direct.some((d) => d.file === 'csrc/' + file),
        file,
      );
  }
});

await test('RPC headers are isolated and engine core cannot depend on worker entrypoints', (t) => {
  const { scan } = fixture(t, {
    'transport/rpc/server.cpp':
      '#include <grpcpp/grpcpp.h>\n#include <grpc++/grpc++.h>\n#include <google/protobuf/message.h>\n#include <absl/strings/string_view.h>',
    'engine/worker/worker.cpp':
      '#include <grpcpp/grpcpp.h>\n#include <google/protobuf/message.h>\n#include <absl/strings/string_view.h>\n#include "transport/rpc/server.h"',
    'engine/core.cpp':
      '#include <grpcpp/grpcpp.h>\n#include <grpc++/grpc++.h>\n#include <google/protobuf/message.h>\n#include <absl/strings/string_view.h>\n#include "worker/worker.h"\n#include "common.pb.h"',
    'host/main.cpp': '#include "transport/rpc/server.h"',
    'transport/rpc/server.h': '',
    'engine/worker/worker.h': '',
  });
  const diagnostics = scan(1).diagnostics.filter((d) => d.rule === 'C1');
  assert.equal(diagnostics.length, 6);
  assert(diagnostics.every((d) => d.file === 'csrc/engine/core.cpp'));
});

await test('RPC keeps generated headers private', (t) => {
  const { scan } = fixture(t, {
    'transport/rpc/server.h': '#pragma once\n#include "detail.h"',
    'transport/rpc/detail.h': '#pragma once\n#include "host.grpc.pb.h"',
  });
  const { diagnostics } = scan(1);
  assert.deepEqual(
    diagnostics.map(({ rule, file }) => [rule, file]),
    [['C3', 'csrc/transport/rpc/server.h']],
  );
});

await test('gRPC, protobuf, and Abseil cannot leak into engine or backend modules', (t) => {
  const { scan } = fixture(t, {
    'engine/core.cpp': '#include "rpc.h"',
    'engine/rpc.h': '#include <grpcpp/grpcpp.h>',
    'engine/backends/cuda/core.cpp': '#include "rpc.h"',
    'engine/backends/cuda/rpc.h': '#include "host.grpc.pb.h"',
    'backends/hip/core.hip': '#include "rpc.h"',
    'backends/hip/rpc.h': '#include <absl/strings/string_view.h>',
    'engine/worker/runtime.cpp': '#include "rpc.h"',
    'engine/worker/rpc.h': '#include <grpcpp/grpcpp.h>',
  });
  const leaks = scan(1).diagnostics.filter((d) => d.rule === 'C3');
  assert.deepEqual(
    leaks.map(({ file, summary }) => [file, summary]),
    [
      ['csrc/backends/hip/core.hip', 'leaks absl/strings/string_view.h'],
      ['csrc/backends/hip/rpc.h', 'leaks absl/strings/string_view.h'],
      ['csrc/engine/backends/cuda/core.cpp', 'leaks host.grpc.pb.h'],
      ['csrc/engine/backends/cuda/rpc.h', 'leaks host.grpc.pb.h'],
      ['csrc/engine/core.cpp', 'leaks grpcpp/grpcpp.h'],
      ['csrc/engine/rpc.h', 'leaks grpcpp/grpcpp.h'],
    ],
  );
});

await test('a new baseline cannot absorb environment access or RPC dependencies', (t) => {
  const { scan } = fixture(t, {
    'engine/core.cpp': '#include <grpcpp/grpcpp.h>\nstd::getenv("HOME");',
  });
  const { diagnostics } = scan(1, '--write-baseline', 'baseline.json');
  assert.deepEqual(
    diagnostics.map((d) => d.summary),
    ['leaks grpcpp/grpcpp.h', 'environment access is forbidden'],
  );
});

await test('environment hygiene scans HIP sources and ignores test fixtures', (t) => {
  const { scan } = fixture(t, {
    'backends/hip/kernels/env.hip': 'std::getenv("TYLOINFER_HIP_SCAN");',
    'backends/hip/kernels/native.hip': '#include <hip/hip_runtime.h>\n#include <cuda_runtime.h>',
    'backends/hip/tests/env.hip': 'std::getenv("TYLOINFER_TEST");',
  });
  const { diagnostics } = scan(1);
  assert.deepEqual(
    diagnostics.filter((d) => d.rule === 'C1').map(({ file, line }) => [file, line]),
    [['csrc/backends/hip/kernels/native.hip', 2]],
  );
  assert.deepEqual(
    diagnostics
      .filter((d) => d.summary === 'environment access is forbidden')
      .map(({ file, line }) => [file, line]),
    [['csrc/backends/hip/kernels/env.hip', 1]],
  );
});

await test('C1 applies the JSON consumer matrix even when the library resolves inside csrc', (t) => {
  const allowed = [
    'host/model/inspect.cpp',
    'transport/rpc/auth.cpp',
    'tests/model.cpp',
    'engine/backends/cuda/tests/loader.cpp',
    'tools/convert.cpp',
    'engine/weights/moe/profile.cpp',
    'engine/weights/source/meta.cpp',
    'engine/models/example/assets.cpp',
    'engine/text/chat/format.cpp',
  ];
  const forbidden = [
    'engine/tensor/format.cpp',
    'engine/util/strings.cpp',
    'engine/requests/requests.cpp',
    'engine/weights/loader.cpp',
    'engine/weights/source/meta.h',
    'engine/ops/config.cpp',
    'engine/scheduler/options.cpp',
    'engine/plugins/load.cpp',
    'plugins/private.cpp',
    'tests/fixture.h',
    'engine/models/assets.hpp',
    'engine/backends/cuda/config.cuh',
    'transport/rpc/transport.h',
    'host/model/inspect.h',
  ];
  const { scan } = fixture(t, {
    ...Object.fromEntries(
      [...allowed, ...forbidden].map((file) => [
        file,
        '#include <nlohmann/json.hpp>\n#include <nlohmann/json_fwd.hpp>',
      ]),
    ),
    'nlohmann/json.hpp': '',
  });
  const direct = scan(1).diagnostics.filter((d) => d.rule === 'C1');
  for (const line of [1, 2]) {
    assert.deepEqual(
      direct
        .filter((d) => d.line === line)
        .map((d) => d.file)
        .sort(),
      forbidden.map((file) => 'csrc/' + file).sort(),
    );
  }
});

await test('C2 reports one shortest module cycle per SCC with real include locations', (t) => {
  const { scan, write } = fixture(t, {
    'engine/a/a.h': '\n#include "../b/b.h"',
    'engine/a/other.h': '#include "a.h"',
    'engine/b/b.h': '#include "../c/c.h"',
    'engine/c/c.h': '#include "../a/other.h"',
    'engine/d/d.h': '#include "../e/e.h"',
    'engine/e/e.h': '#include "../d/d.h"',
  });
  const cycles = () => scan(1).diagnostics.filter((d) => d.rule === 'C2');
  const first = cycles();
  assert.equal(first.length, 2);
  assert.deepEqual(first[0]?.evidence, [
    'csrc/engine/a/a.h:2 -> csrc/engine/b/b.h',
    'csrc/engine/b/b.h:1 -> csrc/engine/c/c.h',
    'csrc/engine/c/c.h:1 -> csrc/engine/a/other.h',
  ]);
  write('engine/b/b.h', '#include "../c/c.h"\n\n#include "../a/a.h"');
  assert.equal(cycles()[0]?.summary, 'module cycle engine/a -> engine/b -> engine/a');
  assert.equal(cycles()[0]?.evidence?.[1], 'csrc/engine/b/b.h:3 -> csrc/engine/a/a.h');
});

await test('C3 finds the shortest header leaks through wrappers and applies private exceptions only at their source', (t) => {
  const { scan } = fixture(t, {
    'engine/requests/request.h': '#include "long.h"\n#include "bridge.h"',
    'engine/requests/long.h': '#include "bridge.h"',
    'engine/requests/bridge.h': '#include "engine/text/chat/parser.h"\n#include "long.h"',
    'engine/text/chat/parser.h': '#include <nlohmann/json_fwd.hpp>\n#include <fstream>',
    'transport/rpc/x.h': '#include "engine/requests/request.h"\n#include "helper.h"',
    'transport/rpc/helper.h': '#include "engine/engine.h"\n#include "engine/text/processor.h"',
    'engine/backends/cuda/private.cuh': '#include <cudnn.h>',
    'engine/public.hpp': '#include "backends/cuda/private.cuh"',
    'engine/tensor/types.h': '#include <ostream>\n#include <vector>',
    'engine/tensor/tensor.h': '#include "encoding/detail.h"',
    'engine/tensor/encoding/detail.h': '',
    'plugins/ext.h': '#include <string>\n#include <custom/lib.h>',
    'tools/a.cpp': '#include "b.h"',
    'tools/b.h': '#include <httplib.h>',
  });
  const leaks = scan(1).diagnostics.filter((d) => d.rule === 'C3');
  function targets(file: string) {
    return leaks
      .filter((d) => d.file === 'csrc/' + file)
      .map((d) => d.summary.slice('leaks '.length))
      .sort();
  }
  const request = 'engine/requests/request.h';
  const json = leaks.find((d) => d.file === 'csrc/' + request && d.summary.includes('json_fwd'));
  assert.equal(json?.line, 2);
  assert.equal(
    json.evidence?.[0],
    request + ' -> engine/requests/bridge.h -> engine/text/chat/parser.h -> nlohmann/json_fwd.hpp',
  );
  assert.deepEqual(targets(request), [
    'engine/text/chat/parser.h',
    'fstream',
    'nlohmann/json_fwd.hpp',
  ]);
  assert.deepEqual(targets('engine/text/chat/parser.h'), ['nlohmann/json_fwd.hpp']);
  assert.deepEqual(targets('engine/backends/cuda/private.cuh'), []);
  assert.deepEqual(targets('engine/public.hpp'), ['cudnn.h']);
  assert.deepEqual(targets('engine/tensor/types.h'), ['ostream', 'vector']);
  assert.deepEqual(targets('engine/tensor/tensor.h'), ['engine/tensor/encoding/detail.h']);
  assert.deepEqual(targets('plugins/ext.h'), ['custom/lib.h', 'string']);
  assert.deepEqual(targets('tools/a.cpp'), ['httplib.h']);
  assert.deepEqual(targets('transport/rpc/x.h'), [
    'engine/engine.h',
    'engine/text/chat/parser.h',
    'engine/text/processor.h',
    'nlohmann/json_fwd.hpp',
  ]);
});

await test('httplib is forbidden in every module, including transitive includes', (t) => {
  const { scan } = fixture(t, {
    'transport/rpc/transport.cpp': '#include "detail.h"',
    'transport/rpc/detail.h': '#include <httplib.h>',
    'engine/engine.cpp': '#include <httplib.h>',
  });
  const diagnostics = scan(1).diagnostics.filter((d) => d.summary.endsWith('httplib.h'));
  assert.deepEqual(
    diagnostics.map(({ rule, file }) => [rule, file]),
    [
      ['C1', 'csrc/engine/engine.cpp'],
      ['C1', 'csrc/transport/rpc/detail.h'],
      ['C3', 'csrc/engine/engine.cpp'],
      ['C3', 'csrc/transport/rpc/detail.h'],
      ['C3', 'csrc/transport/rpc/transport.cpp'],
    ],
  );
});

await test('C4 checks actual lines, template definitions, numeric codebooks and backend ownership', (t) => {
  const template = '#pragma once\ntemplate <typename T>\nstruct Box { T value; };\n';
  const codebook = 'engine/tensor/encoding/gyro/codebook_f16.inc';
  const { scan, write } = fixture(t, {
    'engine/tensor/types.h': '\n'.repeat(150),
    'engine/tensor/tensor.h': '\r\n'.repeat(300),
    'engine/ok.h': '\n'.repeat(500),
    'engine/box.hpp': '/* doc */\n' + template + '\n'.repeat(496),
    'engine/backends/cuda/x_internal.h': '',
    [codebook]: '/* data */ 0x100, 0xff,\n',
  });
  scan(0);
  write('engine/tensor/types.h', template + '\n'.repeat(148));
  write('engine/tensor/tensor.h', '#pragma once\r\n' + '\r\n'.repeat(299) + 'int x;');
  write(
    'engine/ok.h',
    '#pragma once\n' +
      '// template <class T> struct Box {};\n' +
      'auto x = R"(template <class T> void f() {})";\n' +
      'template <class T> struct A;\n' +
      '\n'.repeat(497),
  );
  write('engine/models/x_internal.h', '');
  write('engine/models/weights.inc', '1, 2, 3');
  write(codebook, '0x00, run(),');
  const issues = scan(1).diagnostics;
  assert.equal(issues.length, 6);
  assert(issues.every((d) => d.rule === 'C4'));
  assert.deepEqual(
    issues.filter((d) => d.value).map((d) => [d.line, d.value]),
    [
      [501, 501],
      [301, 301],
      [151, 151],
    ],
  );
  assert.equal(issues.filter((d) => d.file.endsWith('.inc')).length, 2);
});

await test('C4 applies the header limit to template fragments and exempts only device kernels', (t) => {
  const helper = 'template<class T> T identity(T value) { return value; }\n';
  const concrete = 'class Cache {\n' + '  void update() {}\n'.repeat(500) + '};\n';
  const { scan } = fixture(t, {
    'engine/weights/cache.h': '#pragma once\n' + helper + concrete,
    'engine/models/mixed.h': '#pragma once\n' + concrete + helper,
    'engine/models/inline.h':
      '#pragma once\n' + helper + 'inline int load() { return 1; }\n'.repeat(500),
    'engine/models/pure.hpp':
      '#pragma once\nnamespace model {\n' +
      helper +
      'template<class T> struct Box {\n' +
      '  T get() { return {}; }\n'.repeat(500) +
      '};\n}\n',
    'engine/backends/cuda/executor/plans.h': '#pragma once\n' + helper.repeat(501),
    'engine/backends/cuda/kernels/host.h': '#pragma once\n// __device__\n' + helper.repeat(500),
    'engine/backends/cuda/kernels/device.cuh':
      '#pragma once\n__device__ int get() { return 0; }\n'.repeat(501),
  });
  assert.deepEqual(
    scan(1).diagnostics.map((d) => d.file),
    [
      'csrc/engine/backends/cuda/executor/plans.h',
      'csrc/engine/backends/cuda/kernels/host.h',
      'csrc/engine/models/inline.h',
      'csrc/engine/models/mixed.h',
      'csrc/engine/models/pure.hpp',
      'csrc/engine/weights/cache.h',
    ],
  );
});

await test('C4 checks CMake placement, literal archives, SHA256 and duplicate library names across files', (t) => {
  const hash = 'SHA256=' + 'ab'.repeat(32);
  const archive = 'URL "https://example.org/lib-v1.2.zip"';
  const { scan, write } = fixture(t, {
    'cmake/deps.cmake': [
      '#[=[ FetchContent_Declare(skip) ]=]',
      'message("FetchContent_Declare(skip)")',
      'fetchcontent_declare(Lib',
      '  ' + archive + ' # pin',
      '  URL_HASH "' + hash + '")',
      'FetchContent_Declare(headers URL https://example.org/http/tar.gz/refs/tags/v0.48.0',
      '  URL_HASH ' + hash + ' DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR include)',
      'FetchContent_Declare(data URL https://example.org/releases/v3.12.0/data.tar.xz',
      '  URL_HASH ' + hash + ' DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR single_include)',
    ].join('\n'),
  });
  scan(0);
  write(
    'engine/CMakeLists.txt',
    '\nFetchContent_Declare(lIB URL https://example.org/lib-v2.zip URL_HASH ' + hash + ')',
  );
  write(
    'cmake/other.cmake',
    [
      'FetchContent_Declare(a ' + archive + ' # URL_HASH ' + hash + '\n)',
      'FetchContent_Declare(b URL_HASH ' + hash + ')',
      'FetchContent_Declare(c URL https://example.org/main.zip URL_HASH SHA256=abc)',
      'FetchContent_Declare(d URL URL_HASH ' + hash + ')',
    ].join('\n'),
  );
  const issues = scan(1).diagnostics;
  assert.equal(issues.length, 7);
  assert.equal(issues.filter((d) => d.summary.includes('SHA256')).length, 2);
  assert.equal(issues.filter((d) => d.summary.endsWith('URL')).length, 3);
  assert.equal(
    issues.find((d) => d.summary.includes('duplicates'))?.evidence?.[0],
    'first declared at csrc/cmake/deps.cmake:3',
  );
  assert.equal(issues.find((d) => d.summary.includes('under csrc/cmake'))?.line, 2);
});

await test('C3 and C5 distinguish public chat DTOs from the private Jinja and PEG headers', (t) => {
  const { scan, write } = fixture(t, {
    'engine/requests/request.h': '#pragma once\n#include "chat.h"',
    'engine/requests/chat.h': '#pragma once\n#include <string>',
    'engine/text/chat/format.h':
      '#pragma once\n#include "engine/text/jinja/runtime.h"\n#include "peg.h"',
    'engine/text/chat/a.cpp': '#include "format.h"',
    'engine/text/chat/b.cpp': '#include "format.h"',
    'engine/text/jinja/runtime.h': '',
    'engine/text/chat/peg.h': '',
  });
  for (let i = 0; i < 21; i++)
    write('tests/u' + i + '.cpp', '#include "requests/chat.h"\n#include "requests/request.h"');
  assert.deepEqual(scan(0).diagnostics, []);
  write('engine/requests/request.h', '#pragma once\n#include "engine/text/chat/format.h"');
  const { diagnostics } = scan(1);
  for (const header of ['engine/text/jinja/runtime.h', 'engine/text/chat/peg.h']) {
    const chain = 'engine/requests/request.h -> engine/text/chat/format.h -> ' + header;
    const leak = diagnostics.find((d) => d.rule === 'C3' && d.summary === 'leaks ' + header);
    assert.deepEqual(leak?.evidence, [chain]);
    const budget = diagnostics.find((d) => d.rule === 'C5' && d.file === 'csrc/' + header);
    assert.equal(budget?.value, 23);
    assert.equal(
      budget.evidence?.[0],
      'engine/text/chat/a.cpp -> engine/text/chat/format.h -> ' + header,
    );
  }
});

await test('C5 uses each target’s -I and -isystem roots through shared headers without mixing targets', (t) => {
  const { root, scan, write } = fixture(t, {
    'tests/bridge.h': '#pragma once\n#include "adapter.h"',
    'target one/adapter.h': '#pragma once\n#include "internal.h"',
    'target two/adapter.h': '',
    'common/internal.h': '#pragma once\n#include "jinja/runtime.h"',
    'common/jinja/runtime.h': '',
  });
  const commands = [];
  for (let i = 0; i < 22; i++) {
    const file = 'tests/u' + i + '.cc';
    write(file, '#include "bridge.h"');
    const flags =
      i % 2 === 0
        ? { command: 'clang -I"../csrc/target one" -isystem ../csrc/common' }
        : {
            arguments: [
              'clang',
              '-I',
              join(root, 'csrc', i === 21 ? 'target two' : 'target one'),
              '-isystem' + join(root, 'csrc/common'),
            ],
          };
    commands.push({ file: '../csrc/' + file, directory: join(root, 'build'), ...flags });
  }
  scan(0);
  writeFileSync(join(root, 'units.json'), JSON.stringify(commands));
  const issues = scan(1, '--compile-commands', 'units.json').diagnostics;
  assert.equal(issues.length, 1);
  const [issue] = issues;
  assert.equal(issue?.rule, 'C5');
  assert.equal(issue.value, 21);
  assert(!issue.details?.includes('tests/u21.cc'));
  assert.equal(
    issue.evidence?.[0],
    'tests/u0.cc -> tests/bridge.h -> target one/adapter.h -> common/internal.h -> common/jinja/runtime.h',
  );
});

await test('C5 counts a TU once per heavy header, orders shortest paths and filters only fan-out', (t) => {
  const { root, write, scan, run } = fixture(t, {
    'tests/bridge.h':
      '#include "jinja/runtime.h"\n#include "peg-parser.h"\n#include "engine/tensor/encoding/sq/fp8_blob.h"\n#include <nlohmann/json.hpp>',
    'tests/long.h': '#include "bridge.h"',
    'tests/jinja/runtime.h': '',
    'tests/peg-parser.h': '',
    'engine/tensor/encoding/sq/fp8_blob.h': '',
    'tests/unused.hpp': '#include "bridge.h"',
  });
  const commands = [];
  for (let i = 0; i < 46; i++) {
    const name = 'u' + i + '.' + ['c', 'cc', 'm', 'cpp', 'cu', 'mm'][i % 6];
    write(
      'tests/' + name,
      '#include "long.h"\n#include "bridge.h"' + (i === 45 ? '\n#include <nlohmann/json.hpp>' : ''),
    );
    commands.push({ directory: join(root, 'build'), file: '../csrc/tests/' + name });
  }
  const baseline = ['--baseline', 'base.json'];
  const all = scan(1).diagnostics.filter((d) => d.rule === 'C5');
  assert.equal(all.length, 4);
  assert(all.every((d) => d.rule === 'C5' && d.value === 46 && d.evidence?.length === 5));
  const json = all.find((d) => d.file === 'nlohmann/json.hpp');
  assert.equal(json?.evidence?.[0], 'tests/u45.cpp -> nlohmann/json.hpp');
  assert.equal(json?.evidence?.[1], 'tests/u0.c -> tests/bridge.h -> nlohmann/json.hpp');
  scan(0, '--write-baseline', ...baseline);
  const filtered = ['--compile-commands', 'units.json'];
  for (const [size, expected] of [
    [20, 0],
    [21, 2],
    [30, 2],
    [31, 3],
    [45, 3],
    [46, 4],
  ] as const) {
    writeFileSync(
      join(root, 'units.json'),
      JSON.stringify([...commands.slice(0, size), { file: join(root, 'csrc/tests/u0.c') }]),
    );
    const issues = scan(1, ...filtered).diagnostics;
    assert.equal(issues.filter((d) => d.rule === 'C1').length, 1);
    assert.equal(issues.filter((d) => d.rule === 'C5').length, expected);
    scan(0, ...filtered, ...baseline);
  }
  write('tests/u0.c', '');
  write('tests/new.cpp', '#include "bridge.h"');
  assert.equal(scan(1, ...baseline).diagnostics.length, 4);
  writeFileSync(join(root, 'units.json'), '[{}]');
  assert.match(run(2, '--json', ...filtered), /compile command/);
});

await test('baseline ratchets down, ignores location changes and rejects suppression, duplicates and growth', (t) => {
  const file = 'engine/weights/w.cpp';
  const include = '#include "engine/backends/cuda/a.h" // nolint-dep';
  const { root, run, write, scan } = fixture(t, {
    [file]: include,
    'engine/backends/cuda/a.h': '',
    'engine/backends/cuda/use.cpp': '#include "a.h"',
    'engine/long.h': '\n'.repeat(501),
  });
  const base = ['--baseline', 'baseline.json'];
  assert.match(
    run(1),
    /^\[C1\] csrc\/engine\/weights\/w\.cpp:1 forbidden include engine\/backends\/cuda\/a.h/m,
  );
  run(0, '--write-baseline', 'baseline.json');
  const path = join(root, 'baseline.json');
  const original = readFileSync(path, 'utf8');
  write(file, '\n' + include);
  assert.equal(scan(0, ...base).accepted, 2);
  write(
    file,
    include + '\n#ifdef EXTRA\n' + include + '\n#endif\n#include "transport/x.h" // lint-disable',
  );
  write('engine/long.h', '\n'.repeat(502));
  assert.deepEqual(
    scan(1, ...base).diagnostics.map((d) => d.rule),
    ['C1', 'C1', 'C4'],
  );
  run(1, ...base, '--write-baseline');
  run(1, ...base, '--', '--write-baseline');
  assert.equal(readFileSync(path, 'utf8'), original);
  write(file, '');
  write('engine/long.h', '');
  assert.equal(scan(1, ...base).stale.length, 2);
  run(0, ...base, '--write-baseline');
  assert.equal(readFileSync(path, 'utf8'), '{}\n');
  run(0, ...base);
  writeFileSync(path, '[]');
  assert.match(run(2, '--json', ...base), /Invalid baseline/);
});

await test('C2 ratchets cyclic edges even when the shortest cycle stays unchanged or splits', (t) => {
  const { write, scan } = fixture(t, {
    'engine/a/a.h': '#pragma once\n#include "../b/b.h"\n' + '// pad\n'.repeat(35),
    'engine/b/b.h':
      '#pragma once\n#include "../a/a.h"\n#include "../c/c.h"\n' + '// pad\n'.repeat(35),
    'engine/c/c.h': '#pragma once\n#include "../a/a.h"\n' + '// pad\n'.repeat(35),
  });
  const base = ['--baseline', 'cycles.json'];
  scan(0, '--write-baseline', ...base);
  write(
    'engine/c/c.h',
    '#pragma once\n#include "../a/a.h"\n#include "../b/b.h"\n' + '// pad\n'.repeat(35),
  );
  const extra = scan(1, ...base).diagnostics;
  assert.equal(extra[0]?.summary, 'module cycle engine/a -> engine/b -> engine/a');
  assert.equal(extra[0]?.evidence?.at(-1), 'new: engine/c -> engine/b');
  write('engine/c/c.h', '#pragma once\n#include "../a/a.h"\n' + '// pad\n'.repeat(35));
  write('engine/b/b.h', '#pragma once\n#include "../c/c.h"\n' + '// pad\n'.repeat(35));
  const smaller = scan(1, ...base);
  assert.equal(smaller.stale.length, 1);
  assert.deepEqual(smaller.diagnostics, []);
  scan(0, '--write-baseline', ...base);
  scan(0, ...base);
});

await test('C1/C3 isolate residency and weights including indirect device dependencies in units', (t) => {
  const { scan } = fixture(t, {
    'engine/residency.h': '#include "bridge.h"\n#include "backends/cpu/x.h"',
    'engine/weights/loader.h': '#include "bridge.h"',
    'engine/weights/loader.cpp': '#include "bridge.h"\n#include <hip/hip_runtime.h>',
    'engine/backends/cpu/x.h': '',
    'engine/bridge.h':
      '#include "backends/cpu/x.h"\n#include <cuda.h>\n#include <mlx/mlx.h>\n#include <fstream>\n#include <nlohmann/json.hpp>',
  });
  const { diagnostics } = scan(1);
  for (const file of ['residency.h', 'weights/loader.h', 'weights/loader.cpp']) {
    const found = diagnostics.filter((d) => d.file === 'csrc/engine/' + file);
    assert.equal(found.filter((d) => d.rule === 'C3').length, file.endsWith('.cpp') ? 4 : 5);
    if (file !== 'weights/loader.h') assert(found.some((d) => d.rule === 'C1'));
  }
});

await test('C4 rejects ops headers and source files in model families', (t) => {
  const { scan, write } = fixture(t, {
    'engine/ops/ops.h': '',
    'engine/models/example/model.cpp': '#include "engine/ops/ops.h"',
    'engine/models/example/forward.cpp': '',
    'engine/models/example/batch_ops.cpp': '',
  });
  scan(0);
  const files = [
    'engine/models/example/ops.h',
    'engine/models/example/ops.hpp',
    'engine/models/example/ops.cc',
    'engine/models/another/text/ops.cpp',
    'engine/models/another/ops.cu',
    'engine/models/another/ops.mm',
  ];
  for (const file of files) write(file, '');
  write('engine/models/example/forward.cpp', '#include "ops.h"\n#include "ops.hpp"');
  assert.deepEqual(
    scan(1)
      .diagnostics.map((d) => [d.rule, d.file])
      .sort(),
    files.map((file) => ['C4', 'csrc/' + file]).sort(),
  );
});

await test('C4 keeps residency thin and rejects backend copies of weights and models', (t) => {
  const { scan, write } = fixture(t, {
    'engine/residency.h': '\n'.repeat(300),
    'engine/backends/cuda/executor/residency/cache.cpp': '',
  });
  scan(0);
  write('engine/residency.h', '\n'.repeat(301));
  write('engine/backends/cuda/weights/a.cu', '');
  write('engine/backends/metal/models/a.h', '');
  assert.deepEqual(
    scan(1)
      .diagnostics.filter((d) => d.summary !== 'unused header')
      .map((d) => d.rule),
    ['C4', 'C4', 'C4'],
  );
});

await test('C1 limits weight headers, readers and loader assembly to their dependencies', (t) => {
  const { scan, write } = fixture(t, {
    'engine/weights/loader.h':
      '#pragma once\n#include "residency.h"\n#include "tensor/encoding/dense/blob.h"',
    'engine/weights/loader.cpp':
      '#include "loader.h"\n#include "residency.h"\n#include "memory/parallel.h"',
    'engine/weights/source/source.h':
      '#pragma once\n#include "io/reader.h"\n#include "memory/host.h"',
    'engine/weights/source/meta.cpp':
      '#include "source.h"\n#include <nlohmann/json.hpp>\n#include <fstream>',
    'engine/weights/moe/profile.cpp':
      '#include "engine/weights/loader.h"\n#include "engine/weights/source/source.h"\n#include <nlohmann/json.hpp>\n#include <fstream>',
    'engine/weights/tables/rows.cpp': '#include "io/window.h"\n#include "memory/pool.h"',
  });
  const forbidden = [
    'models/x.h',
    'generation/x.h',
    'scheduler/x.h',
    'state/x.h',
    'ops/x.h',
    'engine.h',
    'config.h',
    'budget.h',
    'residency.h',
    'memory/parallel.h',
    'memory/pool.h',
    'io/window.h',
  ];
  for (const name of [...forbidden, 'tensor/encoding/dense/blob.h', 'io/reader.h', 'memory/host.h'])
    write('engine/' + name, '');
  assert.deepEqual(
    scan(1).diagnostics.filter((d) => d.rule !== 'C4' || d.summary !== 'unused header'),
    [],
  );
  write(
    'engine/weights/moe/spec.h',
    '#pragma once\n' + forbidden.map((name) => '#include "' + name + '"').join('\n'),
  );
  write(
    'engine/weights/moe/policy.cpp',
    '#include "spec.h"\n#include <fstream>\n#include <nlohmann/json.hpp>\n#include "budget.h"',
  );
  const issues = scan(1).diagnostics.filter((d) => d.rule === 'C1');
  assert.equal(issues.filter((d) => d.file.endsWith('spec.h')).length, forbidden.length);
  assert.equal(issues.filter((d) => d.file.endsWith('policy.cpp')).length, 3);
});

await test('C1 forbids cross-device includes and kernel dependencies on executors', (t) => {
  const { scan } = fixture(t, {
    'engine/backends/cuda/executor/cache.h': '#pragma once\n#include "../native/x.h"',
    'engine/backends/cuda/native/x.h': '',
    'engine/backends/metal/ops/x.cpp': '#include "../../cuda/native/x.h"',
    'engine/backends/cuda/kernels/x.cu': '#include "../executor/cache.h"\n#include "../native/x.h"',
  });
  assert.deepEqual(
    scan(1)
      .diagnostics.filter((d) => d.rule === 'C1')
      .map((d) => d.summary),
    [
      'forbidden include engine/backends/cuda/executor/cache.h',
      'forbidden include engine/backends/cuda/native/x.h',
    ],
  );
});

await test('C3 catches legacy backend includes through shared headers', (t) => {
  const { scan } = fixture(t, {
    'engine/weights/source/meta.cpp': '#include "io/reader.h"',
    'engine/residency.h': '#include "io/reader.h"',
    'engine/io/reader.h': '#include "backends/hip/legacy.h"',
    'backends/hip/legacy.h': '',
  });
  const leaks = scan(1).diagnostics.filter((d) => d.rule === 'C3');
  assert.deepEqual(
    leaks.map((d) => d.file),
    ['csrc/engine/residency.h', 'csrc/engine/weights/source/meta.cpp'],
  );
  assert(leaks.every((d) => d.summary === 'leaks backends/hip/legacy.h'));
});
