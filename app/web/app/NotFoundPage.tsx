import { ArrowLeftIcon } from '@phosphor-icons/react/ArrowLeft';
import { HouseIcon } from '@phosphor-icons/react/House';
import { useNavigate } from 'react-router';
import { useSettings } from '../features/settings/SettingsProvider';
import tyloInferMark from '@ui/assets/tylogi-ai-lab-mark.svg';

export function NotFoundPage() {
  const navigate = useNavigate();
  const { tr } = useSettings();

  return (
    <section aria-labelledby="not-found-title" className="failure-page not-found-page">
      <div className="failure-page-content">
        <div className="failure-page-heading">
          <span className="failure-page-code">404 / NOT FOUND</span>
        </div>
        <h1 id="not-found-title">{tr('页面不存在', 'Page not found')}</h1>
        <p className="failure-page-description">
          {tr(
            '这个地址没有对应的页面。请检查网址，或返回工作台继续使用。',
            'There is no page at this address. Check the URL or return to the Agent workspace.',
          )}
        </p>
        <div className="failure-page-actions">
          <button className="failure-page-primary" onClick={() => void navigate('/')} type="button">
            <HouseIcon size={16} />
            {tr('返回工作台', 'Back to workspace')}
          </button>
          <button
            className="failure-page-secondary"
            onClick={() => {
              const state: unknown = window.history.state;
              const index =
                state &&
                typeof state === 'object' &&
                'idx' in state &&
                typeof state.idx === 'number'
                  ? state.idx
                  : 0;
              if (index > 0) void navigate(-1);
              else void navigate('/');
            }}
            type="button"
          >
            <ArrowLeftIcon size={16} />
            {tr('返回上一页', 'Go back')}
          </button>
        </div>
      </div>
      <div className="failure-page-footer" aria-hidden="true">
        <img src={tyloInferMark} alt="" />
        <span>TyloInfer</span>
      </div>
    </section>
  );
}
