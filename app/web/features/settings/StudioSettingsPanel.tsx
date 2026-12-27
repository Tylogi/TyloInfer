import { useEffect, useState } from 'react';
import { useSettings } from './SettingsProvider';
import type { UiLanguage, UiTheme } from './configuration';
import { Icon } from '@shared/ui/display';
import studioPackage from '../../../../package.json';
import './settings-panel.css';

interface StudioSettingsPanelProps {
  onOpenVersions: () => void;
}

export function StudioSettingsPanel({ onOpenVersions }: StudioSettingsPanelProps) {
  const { settings, updateSettings, persistenceError, tr } = useSettings();
  const [textFontDraft, setTextFontDraft] = useState(settings.textFontFamily);
  const [codeFontDraft, setCodeFontDraft] = useState(settings.codeFontFamily);
  useEffect(() => {
    setTextFontDraft(settings.textFontFamily);
  }, [settings.textFontFamily]);
  useEffect(() => {
    setCodeFontDraft(settings.codeFontFamily);
  }, [settings.codeFontFamily]);
  const updateDisplay = updateSettings;
  return (
    <div className="studio-settings-layout standalone-settings-layout">
      <section className="studio-settings-content" aria-label={tr('显示设置', 'Display settings')}>
        <h3>{tr('显示设置', 'Display settings')}</h3>
        {persistenceError && (
          <p className="studio-settings-error" role="alert">
            {tr(
              '设置已在当前页面生效，但浏览器存储不可用，刷新后可能丢失。',
              'Changes apply to this page, but browser storage is unavailable. They may be lost on refresh.',
            )}
          </p>
        )}
        <label className="studio-settings-row">
          <span>{tr('外观', 'Appearance')}</span>
          <select
            value={settings.theme}
            onChange={(event) => {
              updateDisplay({ theme: event.target.value as UiTheme });
            }}
          >
            <option value="system">{tr('跟随系统', 'System')}</option>
            <option value="light">{tr('浅色', 'Light')}</option>
            <option value="dark">{tr('深色', 'Dark')}</option>
          </select>
        </label>
        <label className="studio-settings-row">
          <span>{tr('语言', 'Language')}</span>
          <select
            value={settings.language}
            onChange={(event) => {
              updateDisplay({ language: event.target.value as UiLanguage });
            }}
          >
            <option value="system">{tr('跟随浏览器', 'Browser default')}</option>
            <option value="zh-CN">简体中文</option>
            <option value="en">English</option>
          </select>
        </label>
        <label className="studio-settings-row">
          <span>{tr('正文字号', 'Text size')}</span>
          <span className="studio-settings-size">
            <input
              type="range"
              aria-label={tr('正文字号', 'Text size')}
              min={10}
              max={22}
              step={1}
              value={settings.fontSize}
              onChange={(event) => {
                updateDisplay({ fontSize: Number(event.target.value) });
              }}
            />
            <output>{settings.fontSize} px</output>
          </span>
        </label>
        <details className="studio-settings-details">
          <summary>{tr('更多字体设置', 'More font settings')}</summary>
          <label className="studio-settings-row">
            <span>{tr('正文字体', 'Text font')}</span>
            <input
              type="text"
              placeholder={tr('默认字体', 'Default font')}
              value={textFontDraft}
              maxLength={256}
              onChange={(event) => {
                setTextFontDraft(event.target.value);
                updateSettings({ textFontFamily: event.target.value });
              }}
            />
          </label>
          <label className="studio-settings-row">
            <span>{tr('代码字体', 'Code font')}</span>
            <input
              type="text"
              placeholder={tr('默认等宽字体', 'Default monospace')}
              value={codeFontDraft}
              maxLength={256}
              onChange={(event) => {
                setCodeFontDraft(event.target.value);
                updateSettings({ codeFontFamily: event.target.value });
              }}
            />
          </label>
          <label className="studio-settings-row">
            <span>{tr('代码字号', 'Code size')}</span>
            <span className="studio-settings-size">
              <input
                type="range"
                aria-label={tr('代码字号', 'Code size')}
                min={10}
                max={16}
                step={1}
                value={settings.codeFontSize}
                onChange={(event) => {
                  updateDisplay({ codeFontSize: Number(event.target.value) });
                }}
              />
              <output>{settings.codeFontSize} px</output>
            </span>
          </label>
          <p className="studio-settings-hint">
            {tr(
              '多个字体以逗号分隔；仅使用设备已有字体，不下载字体。',
              'Separate font families with commas. Only existing device fonts are used; none are downloaded.',
            )}
          </p>
          <div className="studio-settings-font-preview" aria-label={tr('字体预览', 'Font preview')}>
            <p>Aa 文字预览 0123456789</p>
            <code>const value = 42;</code>
          </div>
        </details>
        <div className="studio-settings-row">
          <span>{tr('当前版本', 'Current version')}</span>
          <span>TyloInfer Studio {studioPackage.version}</span>
        </div>
        <button className="studio-version-link" type="button" onClick={onOpenVersions}>
          {tr('版本管理', 'Versions')}
          <Icon name="info" size={16} />
        </button>
      </section>
    </div>
  );
}
