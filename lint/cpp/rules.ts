// Graph paths are relative to csrc/, independent of the checkout and platform.
export interface Edge {
  file: string;
  line: number;
  target: string;
  kind: 'local' | 'external' | 'sdk' | 'standard';
}
export type Graph = Map<string, Edge[]>;
export interface Diagnostic {
  rule: 'C1' | 'C2' | 'C3' | 'C4' | 'C5';
  file: string;
  line: number;
  summary: string;
  evidence?: string[];
  value?: number;
  details?: string[];
  permanent?: boolean;
}

export const unitPattern = /\.(?:c|cc|cpp|cu|hip|m|mm)$/;
export const headerPattern = /\.(?:h|hpp|cuh|inc)$/;
export const testPattern = /(?:^|\/)tests?\/|_test\./;
export const cmakePattern = /(?:^|\/)CMakeLists\.txt$|\.cmake$/i;

export function isSource(file: string): boolean {
  return unitPattern.test(file) || headerPattern.test(file);
}

// Shared CMake target include directories for scans without a compilation database.
export const includeRoots = [
  'engine/tensor/encoding/ggml/include',
  'engine/tensor/encoding/ggml/src',
  'engine/backends/cuda/kernels/ggml',
  'engine/backends/metal/ops/gguf/runtime',
];

const modules = [
  /^engine\/worker\//,
  /^transport\/rpc\//,
  /^engine\/text\/(?:tokenizer|grammar|jinja|chat)\//,
  /^engine\/backends\/[^/]+\//,
  /^(?:engine|optimizations|backends)\/[^/]+\//,
  /^[^/]+\//,
];

export function moduleOf(file: string): string {
  for (const pattern of modules) {
    const match = pattern.exec(file);
    if (match) return match[0].slice(0, -1);
  }
  return 'csrc';
}

const json = /(?:^|\/)nlohmann\/json[^/]*\.hpp$/;
const http = /(?:^|\/)httplib\.h$/;
const rpcHeaders = /(?:^|\/)(?:grpc(?:pp|\+\+)?\/|google\/protobuf\/|absl\/)|\.pb\.h$/;
const rpcSource = /^(?:transport\/rpc|engine\/worker)\//;
const mlx = /^(?:mlx\/|fmt\/|metal-cpp\/)/;
const weightReaders = /^engine\/weights\/(?:source\/.*|moe\/profile)\.cpp$/;
const jsonConsumers = [
  weightReaders,
  /^(?:host|transport|tests|tools)\/.*\.cpp$/,
  /^engine\/(?!(?:tensor|ops|scheduler|plugins|weights|util|requests)\/).*\.cpp$/,
];
const sdk = {
  cuda: /^(?:(?:cuda|cublas|cudnn|cufft|curand|cusparse|cusolver|nvrtc|nccl)[^/]*\.h|(?:mma|vector_types|math_constants)\.h|(?:cuda|cub|thrust)\/)/,
  hip: /^(?:hip|hipblas|rocblas|rocprim)\//,
  metal: /^(?:Metal\w*\/|metal_stdlib$|Foundation\/|QuartzCore\/)/,
  media: /^AVFoundation\//,
};

export function classify(name: string): Exclude<Edge['kind'], 'local'> {
  if (Object.values(sdk).some((pattern) => pattern.test(name))) return 'sdk';
  if (json.test(name) || http.test(name) || mlx.test(name)) return 'external';
  if (
    basic.test(name) ||
    /^[a-z][a-z0-9_]*$/.test(name) ||
    /^(?:assert|complex|ctype|errno|fenv|iso646|locale|math|setjmp|signal|stdarg|stdatomic|stdio|stdlib|string|tgmath|threads|time|uchar|wchar|wctype)\.h$/.test(
      name,
    )
  )
    return 'standard';
  return 'external';
}

export const budgets = [
  { pattern: /(?:^|\/)jinja\/runtime\.h$/, limit: 20 },
  { pattern: /(?:^|\/)(?:chat\/peg|peg-parser)\.h$/, limit: 20 },
  { pattern: /(?:^|\/)nlohmann\/json\.hpp$/, canonical: 'nlohmann/json.hpp', limit: 45 },
  { pattern: /(?:^|\/)fp8_blob\.h$/, limit: 30 },
];

export const firstPartyPattern =
  /^(?:engine|apps|host|transport|plugins|optimizations|tools|tests)\//;
const publicRequests = /^engine\/requests\/(?:chat|media|sampling|request|result)\.h$/;
const textPublic = /^engine\/text\/(?:(?:processor|stream)\.h$|tokenizer\/tokenizer\.h$)/;
const textPrivate =
  /^engine\/text\/(?:tokenizer\/(?!tokenizer\.h$)|grammar\/|jinja\/|chat\/)|(?:^|\/)(?:jinja\/|(?:chat-)?peg-parser\.h$|common_chat_)/;
const text = /^engine\/text\/|(?:^|\/)(?:jinja\/|(?:chat-)?peg-parser\.h$|common_chat_)/;
const backend = /^(?:engine\/)?backends\/[^/]+\//;
const kernels = /^engine\/backends\/[^/]+\/kernels\//;
const weightDependencies =
  /^engine\/(?:weights\/|tensor\/(?:(?:types|tensor)\.h$|encoding\/)|memory\/(?:host|policy)\.h$|io\/(?:reader|path)\.h$|error\.h$)/;
const basic =
  /^(?:cstddef|cstdint|cstdbool|climits|cfloat|stddef\.h|stdint\.h|stdbool\.h|limits\.h|float\.h|inttypes\.h|cinttypes)$/;
const types = 'engine/tensor/types.h';
// A matching deny wins, and all applicable allow lists must hold.
type Direction = { from: RegExp; allow?: RegExp; deny?: RegExp };
const directions: Direction[] = [
  {
    from: /^apps\//,
    allow: /^(?:apps\/|host\/|engine\/[^/]+\.h$)/,
  },
  {
    from: /^host\//,
    allow:
      /^(?:host\/|transport\/rpc\/(?:server|client|auth|convert)\.(?:h|hpp)$|engine\/(?:[^/]+\.h$|models\/source\/|memory\/host\.h$))/,
  },
  {
    from: /^transport\//,
    allow:
      /^(?:transport\/|engine\/(?:engine\.h$|plan\.h$|requests\/(?:chat|media|sampling|request|result)\.h$))/,
  },
  { from: /^transport\/(?!.*\.cpp$)/, deny: /^engine\/engine\.h$/ },
  { from: /^transport\/rpc\//, deny: /^transport\/(?!rpc\/)/ },
  {
    from: /^engine\/worker\//,
    allow: /^(?:engine\/|transport\/rpc\/)/,
  },
  {
    from: /^engine\/(?!worker\/)/,
    allow: /^(?:engine|plugins)\//,
    deny: /^engine\/worker\//,
  },
  { from: /^engine\/(?!plugins\/)/, deny: /^plugins\// },
  { from: /^engine\/(?:models\/|residency\.h$)/, deny: backend },
  { from: kernels, deny: /^engine\/backends\/[^/]+\/executor\// },
  { from: /^engine\/(?!text\/)/, deny: textPrivate },
  {
    from: textPublic,
    allow: publicRequests,
  },
  {
    from: /^engine\/(?:tensor|memory|io)\//,
    allow: /^engine\/(?:(?:tensor|memory|io)\/|(?:error|metrics)\.h$)/,
  },
  {
    from: /^engine\/util\//,
    allow: /^engine\/util\//,
  },
  {
    from: /^engine\/tensor\/(?:tensor|dense|views)\.cpp$/,
    allow: /^engine\/(?:tensor\/tensor|error)\.h$/,
  },
  {
    from: /^engine\/tensor\/encoding\//,
    allow: /^engine\/tensor\/(?:types\.h$|tensor\.h$|encoding\/)/,
  },
  { from: /^engine\/(?:requests|text|media)\//, deny: /^engine\/(?:models|weights|backends)\// },
  {
    from: /^engine\/media\/.*\.(?:cpp|mm)$/,
    allow: /^engine\/(?:media\/|util\/)/,
  },
  {
    from: /^engine\/media\/.*\.(?:h|hpp|cuh)$/,
    allow: /^engine\/(?:requests\/media\.h|tensor\/types\.h|util\/)$/,
  },
  {
    from: /^engine\/text\/tokenizer\//,
    allow: /^engine\/(?:text\/tokenizer\/|util\/|tensor\/encoding\/ggml\/include\/)/,
  },
  {
    from: /^engine\/text\/jinja\//,
    allow: /^engine\/(?:text\/jinja\/|util\/strings\.h$)/,
  },
  {
    from: /^engine\/text\/grammar\//,
    allow:
      /^engine\/(?:text\/(?:grammar\/|tokenizer\/)|requests\/sampling\.h$|util\/|tensor\/encoding\/ggml\/include\/)/,
  },
  {
    from: /^engine\/text\/chat\//,
    allow:
      /^engine\/(?:text\/(?:chat\/|jinja\/|grammar\/|tokenizer\/)|requests\/(?:chat|sampling|request|result)\.h$|util\/|tensor\/encoding\/ggml\/include\/)/,
  },
  {
    from: /^engine\/text\/[^/]+$/,
    allow:
      /^engine\/(?:text\/(?:[^/]+$|chat\/(?:templates|format)\.h$|tokenizer\/tokenizer\.h$)|requests\/(?:chat|media|sampling|request|result)\.h$|util\/)/,
  },
  { from: /^plugins\//, allow: /^plugins\// },
  { from: /^optimizations\//, allow: /^(?:plugins|optimizations)\// },
];

function forbiddenLocal(file: string, target: string): boolean {
  if (target === 'tests/support/check.h' && testPattern.test(file)) return false;
  for (const { from, allow, deny } of directions) {
    if (!from.test(file)) continue;
    if (deny?.test(target) || (allow && !allow.test(target))) return true;
  }
  if (file.startsWith('engine/weights/')) {
    if (target === 'engine/residency.h') return !/^engine\/weights\/loader\.(?:h|cpp)$/.test(file);
    if (file.endsWith('.cpp') && /^engine\/(?:io\/|memory\/(?:parallel|pool)\.h$)/.test(target))
      return false;
    return !weightDependencies.test(target);
  }
  if (file.startsWith('engine/backends/') && backend.test(target))
    return moduleOf(file) !== moduleOf(target);
  if (file.startsWith('optimizations/') && target.startsWith('optimizations/'))
    return moduleOf(file) !== moduleOf(target);
  if (
    file.startsWith('engine/tensor/encoding/') &&
    headerPattern.test(file) &&
    target.startsWith('engine/tensor/encoding/') &&
    target !== 'engine/tensor/encoding/encoded.h'
  )
    return file.split('/')[3] !== target.split('/')[3];
  if (publicRequests.test(file)) return !publicRequests.test(target) && target !== 'engine/error.h';

  return (
    file.startsWith('engine/requests/') &&
    !text.test(file) &&
    headerPattern.test(file) &&
    text.test(target)
  );
}

export function forbiddenEdge({ file, target, kind }: Edge): boolean {
  // gRPC, protobuf, and Abseil stay inside the transport adapter and engine worker entrypoint.
  if (leaksRpc(file, target)) return true;
  // A vendored nlohmann header and a fetched one have the same consumers.
  if (json.test(target)) return !jsonConsumers.some((pattern) => pattern.test(file));
  if (file.startsWith('engine/weights/') && target === 'fstream') return !weightReaders.test(file);
  if (http.test(target)) return true;
  if (kind === 'local') return forbiddenLocal(file, target);
  if (kind === 'sdk') {
    if (file.startsWith('optimizations/')) return false;
    if (sdk.media.test(target)) return !/^engine\/media\/.*\.mm$/.test(file);
    const device = sdk.cuda.test(target) ? 'cuda' : sdk.hip.test(target) ? 'hip' : 'metal';
    if (device === 'hip' && /^backends\/hip\/.*\.hip$/.test(file)) return false;
    return !file.startsWith('engine/backends/' + device + '/');
  }
  if (kind !== 'external') return false;
  if (mlx.test(target)) return !file.startsWith('engine/backends/metal/');
  return (
    publicRequests.test(file) ||
    textPublic.test(file) ||
    /^(?:apps|plugins|optimizations)\//.test(file)
  );
}

type Isolation = { from: RegExp; units?: boolean; forbidden: (edge: Edge) => boolean };
export const isolation: Isolation[] = [
  {
    from: /^transport\/rpc\/(?:server|client|auth|convert)\.(?:h|hpp)$/,
    forbidden: ({ target }) => rpcHeaders.test(target),
  },
  {
    from: /^engine\/(?:weights\/|residency\.h$)/,
    units: true,
    forbidden: ({ target, kind }) => backend.test(target) || kind === 'sdk' || mlx.test(target),
  },
  {
    from: /^engine\/weights\/(?!source\/.*\.cpp$|moe\/profile\.cpp$)/,
    units: true,
    forbidden: ({ target }) => json.test(target),
  },
  { from: /^(?:engine|transport|host)\//, forbidden: ({ target }) => json.test(target) },
  {
    from: /^engine\/(?!backends\/[^/]+\/|text\/)/,
    forbidden: ({ kind, target }) => kind === 'sdk' || mlx.test(target) || target === 'fstream',
  },
  {
    from: /^engine\/requests\//,
    forbidden: ({ target }) => text.test(target),
  },
  {
    from: /^transport\//,
    forbidden: ({ target }) => text.test(target) || /^engine\/engine\.h$/.test(target),
  },
  {
    from: /^engine\/tensor\/types\.h$/,
    forbidden: ({ target, kind }) =>
      kind !== 'standard' || !['array', 'cstddef', 'cstdint'].includes(target),
  },
  {
    from: /^engine\/tensor\/tensor\.h$/,
    forbidden: ({ target, kind }) => kind !== 'standard' && target !== types,
  },
  {
    from: /^plugins\//,
    forbidden: ({ target, kind }) => kind !== 'standard' || !basic.test(target),
  },
];

export function leaksHttp(file: string, target: string): boolean {
  return http.test(target);
}

export function leaksRpc(file: string, target: string): boolean {
  return rpcHeaders.test(target) && !rpcSource.test(file);
}

export const hygieneRules = {
  engineHeaderMaxLines: 500,
  microHeaderMaxLines: 35,
  kernelDirectory: kernels,
  headerLimits: new Map([
    [types, 150],
    ['engine/residency.h', 300],
    ['engine/tensor/tensor.h', 300],
  ]),
  headerGuardExempt: [
    /^engine\/backends\/metal\/(?:kernels\/|ops\/gguf\/runtime\/metal\/kernels\/)/,
    /^engine\/backends\/cuda\/kernels\/ggml\/mmq-config-.*\.cuh$/,
    /^engine\/tensor\/encoding\/ggml\//,
  ],
  duplicateIncludeExempt: /^engine\/(?:tensor\/encoding|backends\/cuda\/kernels)\/ggml\//,
  microHeaderExempt: [
    /^engine\/[^/]+\.h$/,
    /^engine\/(?:tensor\/encoding|backends\/cuda\/kernels)\/ggml\//,
    /^engine\/backends\/metal\/(?:kernels\/|ops\/gguf\/runtime\/metal\/kernels\/)/,
  ],
  publicEntrypointHeader:
    /^(?:engine\/[^/]+\.h$|plugins\/|transport\/rpc\/(?:server|client|auth|convert)\.(?:h|hpp)$)/,
  constants: /^\s*(?:0x[0-9a-f]+|\d+)(?:\s*,\s*(?:0x[0-9a-f]+|\d+))*\s*,?\s*$/i,
  controlledInc: ['engine/tensor/encoding/gyro/codebook_f16.inc'],
  backendPattern: /^engine\/backends\/[^/]+\//,
  modelOps: /^engine\/models\/[^/]+\/(?:.*\/)?ops\.(?:h|hpp|cc|cpp|cu|mm)$/,
  misplacedBackend: /^engine\/backends\/[^/]+\/(?:weights|models)\//,
  cmakeRoot: 'cmake/',
  floating: /\$|\/refs\/heads\/|\/(?:main|master|HEAD)(?:[./]|$)/i,
  archive: /^https?:\/\/\S+(?:\.(?:zip|tgz|tar(?:\.\w+)?)|\/(?:tar\.gz|zip)\/\S+)$/i,
  hash: /^SHA256=[0-9a-f]{64}$/i,
  environmentSource: /^(?:engine|backends|optimizations)\//,
  environmentAccess:
    /\b(?:getenv(?:_s)?|_wgetenv(?:_s)?|_w?dupenv_s|(?:set|unset|put)env|_w?putenv(?:_s)?|(?:Get|Set)EnvironmentVariable[AW]?)\b/g,
  environmentDiagnostic: 'environment access is forbidden',
};
