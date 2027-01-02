import type { ProviderCardExtrasOwnerProps } from '@deepseek-ai/dsh-client-ui-settings-models/client';
import type { ModelCatalogModel } from '@deepseek-ai/dsh-api-settings-controller/types';
import type {} from '@deepseek-ai/dsh-api-settings-controller/remote';
import type { Translate } from '@ui/primitives/presentation';
import type { SlotProps } from './client';
import type React from 'react';
import { useEffect, useState } from 'react';

type ModelParametersProps = SlotProps<'provider'> & {
  model: ModelCatalogModel;
  tr: Translate;
};

function ModelParameters({ model, useSettings, form, tr }: ModelParametersProps) {
  const settings = useSettings((value) => value);
  const [result, setResult] = useState('');
  const [editRevision, setEditRevision] = useState<number>();
  const defaults = settings.value?.generation?.[model.id] ?? {};
  const reasoningEffort = defaults.reasoningEffort === 'off' ? 'none' : defaults.reasoningEffort;
  const fields = [
    ['maxTokens', tr('最大输出 Token', 'Max output tokens'), 1, undefined, 1],
    ['temperature', tr('温度', 'Temperature'), 0],
    ['topP', 'Top P', 0, 1],
    ['topK', 'Top K', 0, undefined, 1],
    ['repetitionPenalty', tr('重复惩罚', 'Repetition penalty'), 0],
    ['presencePenalty', tr('存在惩罚', 'Presence penalty')],
    ['frequencyPenalty', tr('频率惩罚', 'Frequency penalty')],
    ['seed', tr('随机种子', 'Seed'), 0, undefined, 1],
  ] as const;
  async function save(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const values: Record<string, string | number> = {};
    for (const [key, value] of new FormData(event.currentTarget)) {
      if (typeof value === 'string' && value !== '')
        values[key] = key === 'reasoningEffort' ? value : Number(value);
    }
    setResult('saving');
    const path = ['generation', model.id];
    try {
      const saved = await form.mutate(
        [Object.keys(values).length ? { op: 'set', path, value: values } : { op: 'unset', path }],
        editRevision ?? settings.revision,
      );
      if (saved) setEditRevision(undefined);
      setResult(saved ? 'saved' : 'failed');
    } catch {
      setResult('failed');
    }
  }
  return (
    <form
      onSubmit={(event) => void save(event)}
      onChange={() => {
        setEditRevision(editRevision ?? settings.revision);
        setResult('');
      }}
    >
      <fieldset disabled={!settings.writable || result === 'saving'}>
        {model.reasoning && (
          <label>
            Thinking
            <select
              name="reasoningEffort"
              defaultValue={reasoningEffort ?? model.reasoning.defaultEffort ?? ''}
            >
              {model.reasoning.efforts.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name}
                </option>
              ))}
            </select>
          </label>
        )}
        {fields.map(([key, label, min, max, step]) => (
          <label key={key}>
            {label}
            <input
              type="number"
              name={key}
              min={min}
              max={max}
              step={step ?? 'any'}
              defaultValue={defaults[key] ?? ''}
              placeholder={tr('模型默认', 'Model default')}
            />
          </label>
        ))}
        <button type="submit">{tr('保存参数', 'Save parameters')}</button>
      </fieldset>
      {result === 'saved' && <span role="status">{tr('已保存', 'Saved')}</span>}
      {result === 'failed' && (
        <span role="alert">
          {tr('保存失败，请重新打开设置后重试。', 'Save failed. Reopen settings and try again.')}
        </span>
      )}
    </form>
  );
}

export function ProviderSettings(props: SlotProps<'provider'> & ProviderCardExtrasOwnerProps) {
  const { provider, useSettings, remote, t } = props;
  const status = useSettings((value) => value.status);
  const [models, setModels] = useState<readonly ModelCatalogModel[] | false | null>(null);
  const [selected, select] = useState('');
  const tr: Translate = (zh, en) => (t('languageCode') === 'zh' ? zh : en);
  const providerId = provider.provider;
  useEffect(() => {
    let revision = 0;
    async function refresh() {
      const current = ++revision;
      try {
        const reply = await remote.models.catalog();
        if (!reply.ok || reply.value.failures.some((f) => f.id === providerId)) throw new Error();
        if (current === revision)
          setModels(reply.value.groups.find((group) => group.id === providerId)?.models ?? []);
      } catch {
        if (current === revision) setModels(false);
      }
    }
    void refresh();
    const off = remote.$on('llm/models-updated', (id) => {
      if (id === providerId) void refresh();
    });
    return () => {
      revision++;
      off();
    };
  }, [remote, providerId]);
  if (models === false || status === 'unavailable')
    return <p role="alert">{tr('无法读取模型设置', 'Could not read model settings')}</p>;
  if (!models || status !== 'ready') return <p role="status">{t('loading')}</p>;
  const model = models.find((item) => item.id === selected) ?? models[0];
  return (
    <div className="tylo-provider">
      {!model ? (
        tr('请先在推理引擎中加载模型。', 'Load a model in Inference engine first.')
      ) : (
        <>
          <select
            aria-label={tr('选择模型', 'Select model')}
            value={model.id}
            onChange={(e) => {
              select(e.target.value);
            }}
          >
            {models.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>
          <ModelParameters key={model.id} model={model} {...props} tr={tr} />
        </>
      )}
    </div>
  );
}
