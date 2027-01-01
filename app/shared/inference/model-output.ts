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
  if (id === 'qwen4' || id === 'qwen4_text' || /^qwen(?:3_?[568]|4_(?:exp|moe))/.test(id))
    return 'qwen';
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
        // A truncated call can be followed by another opener before any closing tag.
        const nested = qwen
          ? /<tool_call>\s*<function=/
          : /<tool_call>\s*[A-Za-z_][A-Za-z0-9_.-]*\s*<arg_key>/;
        if (nested.test(raw)) invalid('Nested tool call in an unfinished argument');
        // Qwen wraps the value in one newline on either side. Spaces and
        // additional newlines may be source code or an exact edit target.
        if (qwen && raw.length >= 2 && raw.startsWith('\n') && raw.endsWith('\n'))
          raw = raw.slice(1, -1);
      } else if (
        raw.includes('<' + prefix + 'invoke ') ||
        raw.includes('<' + prefix + 'parameter ') ||
        raw.includes(endInvoke)
      ) {
        invalid('Nested DSML markup in an unfinished argument');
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
  let malformed: { error: ServerError; after: number } | undefined;
  const calls: ToolCall[] = [];
  function feed(chunk: string, complete: boolean, truncated: boolean) {
    buffer += chunk;
    let visible = '';
    while (buffer) {
      if (close) {
        const end = buffer.indexOf(close, search);
        if (end < 0) {
          search = Math.max(search, buffer.length - close.length + 1);
          break;
        }
        const body = buffer.slice(0, end);
        // A new opening tag after a failed close belongs to a separate call.
        if (malformed && body.includes(prefix, malformed.after)) throw malformed.error;
        try {
          for (const call of parseCalls(body, dialect, tools)) calls.push(call);
        } catch (error) {
          // XML values may contain a literal </tool_call>. Wait for the outer tag.
          if (!xml || !(error instanceof ServerError)) throw error;
          search = end + close.length;
          malformed ??= { error, after: search };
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
      // A short comparison such as x<t can share both marker prefixes.
      if (!close && (buffer === '<' || buffer === '<t')) return visible + buffer;
      if (truncated) return visible;
      if (malformed) throw malformed.error;
      if (close || (buffer && (xml || buffer.length >= 4))) invalid('Incomplete tool call');
      visible += buffer;
      buffer = '';
    }
    return visible;
  }
  return {
    feed,
    calls,
    get insideCall() {
      return close !== '';
    },
  };
}

// Preserve numeric IDs when the messages API serializes a tool input as an object.
export function toolValue(_key: string, value: unknown, context?: { source?: string }): unknown {
  if (typeof value === 'number' && context?.source && JSON.stringify(value) !== context.source)
    return (JSON as JSON & { rawJSON(source: string): unknown }).rawJSON(context.source);
  return value;
}

// Deltas can arrive interleaved. A partial batch must never be submitted to a tool runner.
export class ToolCallBatch {
  private readonly calls = new Map<number, ToolCall>();

  append(delta: GenerationEvent['delta']): void {
    for (const fragment of delta?.tool_calls ?? []) {
      let call = this.calls.get(fragment.index);
      if (!call) {
        if (this.calls.size >= 256)
          throw new ServerError(502, 'generation_protocol', 'Too many tool calls');
        call = { id: '', type: 'function', function: { name: '', arguments: '' } };
        this.calls.set(fragment.index, call);
      }
      if (fragment.id) call.id = fragment.id;
      if (fragment.function?.name) call.function.name += fragment.function.name;
      if (fragment.function?.arguments) call.function.arguments += fragment.function.arguments;
    }
  }

  finish(reason: string): { call: ToolCall; input: ObjectValue }[] {
    if (reason === 'length' || reason === 'cancelled') return [];
    if (!this.calls.size && reason === 'tool_calls')
      throw new ServerError(502, 'generation_protocol', 'Missing tool calls');
    return [...this.calls.entries()]
      .sort(([a], [b]) => a - b)
      .map(([, call]) => {
        const { name, arguments: raw } = call.function;
        if (!call.id.trim() || call.id.length > 256 || !name.trim() || name.length > 256)
          throw new ServerError(502, 'generation_protocol', 'Missing or invalid tool name or ID');
        let input: unknown;
        try {
          input = JSON.parse(raw, toolValue);
        } catch {
          throw new ServerError(
            502,
            'invalid_tool_arguments',
            'The model returned invalid tool arguments',
          );
        }
        if (!object(input) || !raw.trimStart().startsWith('{'))
          throw new ServerError(
            502,
            'invalid_tool_arguments',
            'Tool arguments must be a JSON object',
          );
        return { call, input };
      });
  }
}

export function modelOutput(dialect: Dialect, options: GenerationOptions) {
  const tools = schemas(options);
  const parser = tools.size ? toolStream(dialect, tools) : undefined;
  const reasoningFormat = dialect.startsWith('dsml') ? 'none' : 'auto';
  // DSML prompts can end in an implicit <think>. Native parsers already separate reasoning.
  let tagged = options.reasoningEffort !== 'none',
    thinking = tagged && reasoningFormat === 'none',
    afterReasoning = false,
    pending = '',
    nativeCalls = false;
  function parse(event: GenerationEvent): GenerationEvent[] {
    options.signal?.throwIfAborted();
    if (event.event === 'usage') return [event];
    const complete = event.event === 'complete';
    if (complete && event.finish_reason === 'cancelled') return [event];
    const truncated = complete && event.finish_reason === 'length';
    const { content = '', reasoning_content = '', ...delta } = event.delta ?? {};
    let text = content,
      reasoning = reasoning_content;
    if (reasoning) {
      tagged = false;
      text = pending + content;
      pending = '';
    }
    if (tagged) {
      const source = pending + content;
      const keep =
        complete && (!truncated || source.length <= 2)
          ? 0
          : Math.max(partial(source, '<think>'), partial(source, '</think>'));
      pending = source.slice(source.length - keep);
      text = '';
      for (let part of source.slice(0, source.length - keep).split(/(<think>|<\/think>)/)) {
        if (afterReasoning) part = part.replace(/^[\r\n]+/, '');
        if (!part) continue;
        afterReasoning = false;
        // Reasoning delimiters inside a tool argument are part of its value.
        if (!parser?.insideCall && part === '<think>') thinking = true;
        else if (thinking && part === '</think>') {
          thinking = false;
          afterReasoning = true;
        } else if (thinking) reasoning += part;
        else text += parser ? parser.feed(part, false, false) : part;
      }
      if (parser && complete) text += parser.feed('', true, truncated);
    } else if (parser) {
      text = parser.feed(text, complete, truncated);
    }
    if (delta.tool_calls?.length) nativeCalls = true;
    const out = {
      ...delta,
      ...(text ? { content: text } : {}),
      ...(reasoning ? { reasoning_content: reasoning } : {}),
    };
    if (!complete) return Object.keys(out).length ? [{ ...event, delta: out }] : [];
    // A complete first call does not make an interrupted parallel batch executable.
    if (!truncated && parser?.calls.length && !nativeCalls) {
      out.tool_calls = parser.calls.map((call, index) => ({ ...call, index }));
      event = { ...event, finish_reason: 'tool_calls' };
    }
    return Object.keys(out).length ? [{ event: 'delta', delta: out }, event] : [event];
  }
  return {
    reasoningFormat,
    // Parse in arrival order and deliver failures through the stream's promise.
    transform: (event: GenerationEvent) =>
      new Promise<GenerationEvent[]>((resolve) => resolve(parse(event))),
  };
}
