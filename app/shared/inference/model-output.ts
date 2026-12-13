import { randomUUID } from 'node:crypto';
import { ServerError } from './errors.ts';
import type { GenerationEvent, GenerationOptions, ToolCall } from './types.ts';

type ObjectValue = Record<string, unknown>;
type Dialect = 'qwen' | 'glm' | 'dsml' | 'dsml41';

export function outputDialect(architecture = ''): Dialect | undefined {
  const id = architecture
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  if (/^deepseek_?v4_?1/.test(id)) return 'dsml41';
  if (/^deepseek_?v4/.test(id)) return 'dsml';
  if (/^qwen(?:3_?[568]|4_(?:exp|moe))/.test(id)) return 'qwen';
  if (/^glm_?5(?:_next|_?3)/.test(id)) return 'glm';
}

function invalid(message: string): never {
  throw new ServerError(422, 'model_adapter', message);
}

function object(value: unknown): value is ObjectValue {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

function fields(value: unknown, keys: string[]): ObjectValue {
  if (!object(value) || Object.keys(value).some((key) => !keys.includes(key)))
    invalid('Invalid model generation options');
  return value;
}

function named(value: ObjectValue): string {
  if (typeof value.name !== 'string' || !/^[A-Za-z_][A-Za-z0-9_.-]{0,127}$/.test(value.name))
    invalid('Invalid function or schema name');
  if (
    value.description != null &&
    (typeof value.description !== 'string' || value.description.length > 8192)
  )
    invalid('Invalid description');
  if (value.strict != null && typeof value.strict !== 'boolean') invalid('Invalid strict flag');
  return value.name;
}

function schemas(options: GenerationOptions) {
  const tools = new Map<string, ObjectValue>();
  if (options.tools !== undefined && !Array.isArray(options.tools))
    invalid('Expected a tools array');
  for (const tool of options.tools ?? []) {
    const entry = fields(tool, ['type', 'function']);
    if (entry.type !== undefined && entry.type !== 'function') invalid('Expected a function tool');
    const fn = fields(entry.function, ['name', 'description', 'parameters', 'strict']);
    if (fn.parameters !== undefined && !object(fn.parameters)) invalid('Invalid tool parameters');
    tools.set(named(fn), fn.parameters ?? {});
  }
  const choice = options.toolChoice;
  if (choice !== undefined && choice !== 'auto' && choice !== 'none' && choice !== 'required') {
    const entry = fields(choice, ['type', 'function']);
    if (entry.type !== undefined && entry.type !== 'function') invalid('Invalid tool choice');
    named(fields(entry.function, ['name']));
  }
  const format = options.responseFormat;
  if (format !== undefined) {
    if (!object(format)) invalid('Invalid response format');
    if (format.type === 'json_schema') {
      fields(format, ['type', 'json_schema']);
      const schema = fields(format.json_schema, ['name', 'description', 'schema', 'strict']);
      named(schema);
      if (!object(schema.schema)) invalid('Invalid response schema');
    } else {
      fields(format, ['type']);
      if (format.type !== 'text' && format.type !== 'json_object')
        invalid('Invalid response format');
    }
  }
  if (choice === 'none') tools.clear();
  return tools;
}

// Keep only a suffix that can become a protocol marker in the next chunk.
function partial(text: string, marker: string) {
  for (let n = Math.min(text.length, marker.length - 1); n > 0; n--)
    if (text.endsWith(marker.slice(0, n))) return n;
  return 0;
}

function argument(raw: string, schema: ObjectValue, key: string, flag?: string): string {
  const properties = schema.properties;
  const rule = object(properties) && Object.hasOwn(properties, key) ? properties[key] : undefined;
  const type = object(rule) ? rule.type : undefined;
  const string = type === 'string' || (Array.isArray(type) && type.includes('string'));
  if (flag === 'true' || (flag === undefined && string)) return JSON.stringify(raw);
  try {
    // Validate without rounding integer IDs through JavaScript's number type.
    JSON.parse(raw);
    return raw;
  } catch {
    if (string || (flag === undefined && rule == null)) return JSON.stringify(raw);
    invalid('Invalid JSON for tool parameter ' + key);
  }
}

function parseCalls(body: string, dialect: Dialect, tools: Map<string, ObjectValue>): ToolCall[] {
  const qwen = dialect === 'qwen',
    glm = dialect === 'glm';
  const prefix = dialect === 'dsml41' ? '｜DSML｜ ' : '｜DSML｜';
  const endInvoke = '</' + prefix + 'invoke>';
  const endValue = qwen ? '</parameter>' : glm ? '</arg_value>' : '</' + prefix + 'parameter>';
  const startKey = qwen ? '<parameter=' : glm ? '<arg_key>' : '<' + prefix + 'parameter name="';
  const calls: ToolCall[] = [];
  let rest = body.trim();
  function take(marker: string) {
    if (!rest.startsWith(marker)) invalid('Expected ' + marker + ' in tool call');
    rest = rest.slice(marker.length);
  }
  function until(marker: string) {
    const end = rest.indexOf(marker);
    if (end < 0) invalid('Missing ' + marker + ' in tool call');
    const value = rest.slice(0, end);
    rest = rest.slice(end + marker.length);
    return value;
  }
  do {
    let name: string;
    if (qwen) {
      take('<function=');
      name = until('>').trim();
      if (!rest.endsWith('</function>')) invalid('Missing Qwen </function> tag');
      rest = rest.slice(0, -'</function>'.length);
    } else if (glm) {
      const key = rest.indexOf(startKey);
      name = (key < 0 ? rest : rest.slice(0, key)).trim();
      rest = key < 0 ? '' : rest.slice(key);
    } else {
      take('<' + prefix + 'invoke name="');
      name = until('"');
      take('>');
    }
    const schema = tools.get(name);
    if (!schema) invalid('Model invoked an unavailable tool');
    const args = new Map<string, string>();
    rest = rest.trimStart();
    while (rest && (qwen || glm || !rest.startsWith(endInvoke))) {
      take(startKey);
      const key = qwen ? until('>').trim() : glm ? until('</arg_key>').trim() : until('"');
      if (!key || args.has(key)) invalid('Empty or duplicate tool parameter');
      let flag: string | undefined;
      if (glm) {
        rest = rest.trimStart();
        take('<arg_value>');
      } else if (!qwen) {
        take(' string="');
        flag = until('"');
        if (flag !== 'true' && flag !== 'false') invalid('Invalid DSML string flag');
        take('>');
      }
      let raw = until(endValue);
      if (qwen || glm) {
        // A literal closing tag is allowed inside a string parameter.
        while (rest.trimStart() && !rest.trimStart().startsWith(startKey))
          raw += endValue + until(endValue);
        raw = raw.trim();
      }
      args.set(key, argument(raw, schema, key, flag));
      rest = rest.trimStart();
    }
    if (!qwen && !glm) take(endInvoke);
    const values = [...args].map(([key, value]) => JSON.stringify(key) + ':' + value);
    calls.push({
      id: 'call_' + randomUUID().replaceAll('-', ''),
      type: 'function',
      function: { name, arguments: '{' + values.join(',') + '}' },
    });
    rest = rest.trimStart();
  } while (rest);
  return calls;
}

function toolStream(dialect: Dialect, tools: Map<string, ObjectValue>) {
  const xml = dialect === 'qwen' || dialect === 'glm';
  const prefix = xml ? '<tool_call>' : '<｜DSML｜';
  const starts = xml
    ? [prefix]
    : (dialect === 'dsml41' ? [' calls'] : ['tool_calls', 'function_calls']).map(
        (name) => prefix + name + '>',
      );
  let buffer = '',
    close = '',
    search = 0;
  let malformed: ServerError | undefined;
  const calls: ToolCall[] = [];
  function feed(chunk: string, complete: boolean) {
    buffer += chunk;
    let visible = '';
    while (buffer) {
      if (close) {
        const end = buffer.indexOf(close, search);
        if (end < 0) {
          search = Math.max(search, buffer.length - close.length + 1);
          break;
        }
        try {
          for (const call of parseCalls(buffer.slice(0, end), dialect, tools)) calls.push(call);
        } catch (error) {
          // XML values may contain a literal </tool_call>. Wait for the outer tag.
          if (!xml || !(error instanceof ServerError)) throw error;
          malformed = error;
          search = end + close.length;
          continue;
        }
        buffer = buffer.slice(end + close.length);
        close = '';
        malformed = undefined;
        search = 0;
        continue;
      }
      const at = buffer.indexOf(prefix);
      if (at < 0) {
        const keep = partial(buffer, prefix);
        visible += buffer.slice(0, buffer.length - keep);
        buffer = buffer.slice(buffer.length - keep);
        break;
      }
      visible += buffer.slice(0, at);
      buffer = buffer.slice(at);
      const tag = starts.find((start) => buffer.startsWith(start));
      if (!tag) {
        if (starts.some((start) => start.startsWith(buffer))) break;
        invalid('Malformed DSML marker');
      }
      close = '</' + tag.slice(1);
      buffer = buffer.slice(tag.length);
    }
    if (complete) {
      if (malformed) throw malformed;
      if (close || (buffer && (xml || buffer.length >= 4))) invalid('Incomplete tool call');
      visible += buffer;
      buffer = '';
    }
    return visible;
  }
  return { feed, calls };
}

export function modelOutput(dialect: Dialect, options: GenerationOptions) {
  const tools = schemas(options);
  const parser = tools.size ? toolStream(dialect, tools) : undefined;
  let tagged = options.template?.enable_thinking !== false;
  let thinking = true,
    pending = '',
    nativeCalls = false;
  async function transform(event: GenerationEvent): Promise<GenerationEvent[]> {
    options.signal?.throwIfAborted();
    if (event.event === 'usage') return [event];
    const complete = event.event === 'complete';
    const { content = '', reasoning_content = '', ...delta } = event.delta ?? {};
    let text = content,
      reasoning = reasoning_content;
    if (reasoning) tagged = false;
    if (tagged) {
      const source = pending + content;
      const keep = Math.max(partial(source, '<think>'), partial(source, '</think>'));
      pending = source.slice(source.length - keep);
      text = '';
      for (const part of source
        .slice(0, source.length - keep)
        .split(/(<think>|<\/think>[\r\n]*)/)) {
        if (part === '<think>') thinking = true;
        else if (part.startsWith('</think>')) thinking = false;
        else if (thinking) reasoning += part;
        else text += part;
      }
    }
    if (delta.tool_calls?.length) nativeCalls = true;
    if (parser) text = parser.feed(text, complete);
    const out = {
      ...delta,
      ...(text ? { content: text } : {}),
      ...(reasoning ? { reasoning_content: reasoning } : {}),
    };
    if (!complete) return Object.keys(out).length ? [{ ...event, delta: out }] : [];
    if (parser?.calls.length && !nativeCalls) {
      out.tool_calls = parser.calls.map((call, index) => ({ ...call, index }));
      event = { ...event, finish_reason: 'tool_calls' };
    }
    return Object.keys(out).length ? [{ event: 'delta', delta: out }, event] : [event];
  }
  return { reasoningFormat: dialect.startsWith('dsml') ? 'none' : 'auto', transform };
}
