import { BookOpen, HelpCircle, MessageSquare, PlusCircle, Settings } from 'lucide-react';
import type { ModelStatus, SignLanguagePack } from '../types/sign';

export type WorkspaceTab = 'desk' | 'custom' | 'guide';

import type { CloudStatus } from '../engine/cloudSync';

interface HeaderBarProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  activePack: SignLanguagePack;
  onPackChange: (pack: SignLanguagePack) => void;
  customCount: number;
  modelStatus: ModelStatus;
  cloudStatus: CloudStatus;
  onOpenSettings: () => void;
  onOpenShortcuts: () => void;
}

export function HeaderBar({
  activeTab,
  onTabChange,
  activePack,
  onPackChange,
  customCount,
  modelStatus,
  cloudStatus,
  onOpenSettings,
  onOpenShortcuts,
}: HeaderBarProps) {
  const modelsLoadedCount =
    (modelStatus.islCoreReady ? 1 : 0) +
    (modelStatus.islIncludeReady ? 1 : 0) +
    (modelStatus.aslReady ? 1 : 0);

  return (
    <header className="sb-header">
      <div className="sb-brand">
        <div className="sb-logo" aria-hidden="true">
          SB
        </div>
        <div>
          <div className="sb-brand-title">SignBridge</div>
          <div className="sb-brand-sub">Two-Way Sign Language Studio</div>
        </div>
      </div>

      <nav className="sb-nav-group" aria-label="Primary Workspace">
        <button
          type="button"
          className={`sb-nav-btn ${activeTab === 'desk' ? 'is-active' : ''}`}
          onClick={() => onTabChange('desk')}
        >
          <MessageSquare size={15} />
          Conversation Desk
        </button>
        <button
          type="button"
          className={`sb-nav-btn ${activeTab === 'custom' ? 'is-active' : ''}`}
          onClick={() => onTabChange('custom')}
        >
          <PlusCircle size={15} />
          Custom Signs
          <span className="sb-badge-count">{customCount}</span>
        </button>
        <button
          type="button"
          className={`sb-nav-btn ${activeTab === 'guide' ? 'is-active' : ''}`}
          onClick={() => onTabChange('guide')}
        >
          <BookOpen size={15} />
          Sign Guide
        </button>
      </nav>

      <div className="sb-header-right">
        <div className="sb-pack-switch" role="group" aria-label="Sign Language Mode">
          <button
            type="button"
            className={`sb-pack-btn ${activePack === 'ISL' ? 'is-active' : ''}`}
            onClick={() => onPackChange('ISL')}
            title="Indian Sign Language"
          >
            ISL
          </button>
          <button
            type="button"
            className={`sb-pack-btn is-asl ${activePack === 'ASL' ? 'is-active' : ''}`}
            onClick={() => onPackChange('ASL')}
            title="American Sign Language"
          >
            ASL
          </button>
          <button
            type="button"
            className={`sb-pack-btn ${activePack === 'BOTH' ? 'is-active' : ''}`}
            onClick={() => onPackChange('BOTH')}
            title="Auto-detect ISL, ASL, and Custom Signs"
          >
            ISL + ASL
          </button>
        </div>

        <div className="sb-status-pill" title={modelStatus.error ?? modelStatus.loadingStep}>
          <span className={`sb-dot ${modelsLoadedCount > 0 ? 'is-ready' : ''}`} />
          <span>
            {modelStatus.error
              ? 'Offline Mode'
              : modelsLoadedCount > 0
                ? `${modelsLoadedCount} AI Models Ready`
                : 'Loading AI...'}
          </span>
        </div>

        <div
          className="sb-status-pill"
          title={
            cloudStatus.connected
              ? `Cloudflare D1 database synced (${cloudStatus.turnsCount} saved turns, ${cloudStatus.packsCount} shared packs)`
              : 'D1 sync standby — turns still saved in local session'
          }
        >
          <span className={`sb-dot ${cloudStatus.connected ? 'is-ready' : ''}`} />
          <span>{cloudStatus.connected ? 'D1 Cloud Synced' : 'Local Session'}</span>
        </div>

        <button
          type="button"
          className="sb-icon-btn"
          onClick={onOpenSettings}
          aria-label="Open Settings"
          title="Settings"
        >
          <Settings size={15} />
          <span>Settings</span>
        </button>

        <button
          type="button"
          className="sb-icon-btn"
          onClick={onOpenShortcuts}
          aria-label="Keyboard Shortcuts"
          title="Shortcuts (?)"
        >
          <HelpCircle size={15} />
        </button>
      </div>
    </header>
  );
}
