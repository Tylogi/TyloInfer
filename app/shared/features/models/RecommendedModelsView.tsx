import { useMemo, useState } from 'react';
import type { OfficialModelInfo } from '@contracts/api';
import { ModelVendorMark } from '@shared/ui/ModelVendorMark';
import { recommendationManufacturers, repositoryLabel } from '@contracts/catalog/recommended';
import { groupRecommendations } from '@shared/features/models/recommendedModels';

interface RecommendedModelsViewProps {
  models: OfficialModelInfo[];
  selected: string | undefined;
  onSelect: (model: OfficialModelInfo) => void;
  tr: (zh: string, en: string) => string;
}

export function RecommendedModelsView({
  models,
  selected,
  onSelect,
  tr,
}: RecommendedModelsViewProps) {
  const [query, setQuery] = useState('');
  const groups = useMemo(() => groupRecommendations(models), [models]);
  const [expanded, setExpanded] = useState<string | null>(null);
  const selectedGroup = groups.find((group) =>
    [...group.gguf, ...group.tq].some((model) => model.id === selected),
  );
  const open = expanded ?? selectedGroup?.key ?? groups[0]?.key;
  const visible = groups.filter((group) =>
    group.name.toLowerCase().includes(query.trim().toLowerCase()),
  );
  const manufacturers = recommendationManufacturers(visible);
  return (
    <div className="recommended-models">
      <input
        type="search"
        className="recommended-model-search"
        aria-label={tr('查找推荐模型', 'Find a recommended model')}
        placeholder={tr('按模型名称查找', 'Find a model')}
        value={query}
        onChange={(event) => {
          setQuery(event.target.value);
        }}
      />
      {manufacturers.map((manufacturer) => (
        <section
          className="recommended-manufacturer"
          key={manufacturer.id}
          aria-label={tr(manufacturer.label[0], manufacturer.label[1])}
        >
          <h3 className="recommended-manufacturer-heading">
            <span>{tr(manufacturer.label[0], manufacturer.label[1])}</span>
          </h3>
          <div className="recommended-manufacturer-models">
            {manufacturer.models.map((group) => (
              <section
                className={`recommended-model${group.key === selectedGroup?.key ? ' selected' : ''}`}
                key={group.key}
              >
                <button
                  className="recommended-model-heading"
                  type="button"
                  aria-expanded={open === group.key}
                  onClick={() => {
                    setExpanded(open === group.key ? '' : group.key);
                  }}
                >
                  <ModelVendorMark name={group.name} size={24} />
                  <span>
                    <strong>{group.name}</strong>
                    <small>
                      {[group.gguf.length > 0 && 'GGUF', group.tq.length > 0 && 'TQ']
                        .filter(Boolean)
                        .join(' · ')}
                    </small>
                  </span>
                  <span className="recommended-model-chevron" aria-hidden="true">
                    ›
                  </span>
                </button>
                <p className="recommended-model-description">{tr(...group.description)}</p>
                {open === group.key && (
                  <div className="recommended-repositories">
                    {(
                      [
                        ['GGUF', group.gguf],
                        ['TQ', group.tq],
                      ] as const
                    )
                      .filter(([, repos]) => repos.length > 0)
                      .map(([format, repos]) => (
                        <div className="recommended-format" key={format}>
                          <h4>
                            {format === 'TQ'
                              ? tr('官方 TQ', 'Official TQ')
                              : tr('推荐 GGUF', 'Recommended GGUF')}
                          </h4>
                          {repos.map((repo) => (
                            <button
                              type="button"
                              key={repo.id}
                              className="recommended-repository"
                              aria-pressed={repo.id === selected}
                              aria-label={`${repositoryLabel(repo)} · ${repo.selected_source.repo_id}`}
                              onClick={() => {
                                onSelect(repo);
                              }}
                            >
                              <span>
                                <strong>{repositoryLabel(repo)}</strong>
                                <small>{repo.selected_source.repo_id}</small>
                              </span>
                              <span className="recommended-repository-arrow" aria-hidden="true">
                                ↗
                              </span>
                            </button>
                          ))}
                        </div>
                      ))}
                  </div>
                )}
              </section>
            ))}
          </div>
        </section>
      ))}
      {!visible.length && (
        <p className="model-browser-empty">{tr('没有匹配的模型。', 'No matching models.')}</p>
      )}
    </div>
  );
}
