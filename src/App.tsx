import React, { useState } from 'react';
import { BookOpen, Bot, FlaskConical, Sliders, Sparkles } from 'lucide-react';
import { REPO_HSV_RANGES } from './lib/ecobot';
import { HsvRanges } from './lib/vision';
import { EcoBotRunner } from './components/EcoBotRunner';
import { CalibrateTool } from './components/CalibrateTool';
import { LogicTestRunner } from './components/LogicTestRunner';
import { DatasetClassifier } from './components/DatasetClassifier';
import { CodeAcademy } from './components/CodeAcademy';

const STORAGE_KEY = 'yahboom_ecobot_hsv_ranges_v1';

type TabId = 'runner' | 'dataset' | 'calibrate' | 'tests' | 'learn';

function loadInitialRanges(): HsvRanges {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as HsvRanges;
      if (parsed.yellow?.lower && parsed.blue?.lower) return parsed;
    }
  } catch {
    // ignore storage errors
  }
  return structuredClone(REPO_HSV_RANGES);
}

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>('runner');
  const [hsvRanges, setHsvRanges] = useState<HsvRanges>(loadInitialRanges);

  const handleSaveRanges = (next: HsvRanges) => {
    setHsvRanges(next);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore storage errors
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div>
            <h1 className="font-mono text-lg font-bold tracking-tight text-slate-100">
              Yahboom EcoBot
            </h1>
            <p className="text-xs text-slate-400">
              Color & floor-difference waste sorting robot (Plastic → Yellow, Paper → Blue)
            </p>
          </div>
          <nav className="flex items-center gap-1.5 rounded-xl bg-slate-950 p-1">
            <button
              type="button"
              onClick={() => setTab('runner')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                tab === 'runner'
                  ? 'bg-emerald-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Bot className="h-4 w-4" />
              EcoBot Runner
            </button>
            <button
              type="button"
              onClick={() => setTab('dataset')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                tab === 'dataset'
                  ? 'bg-emerald-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Sparkles className="h-4 w-4" />
              AI Classifier & Dataset
            </button>
            <button
              type="button"
              onClick={() => setTab('calibrate')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                tab === 'calibrate'
                  ? 'bg-emerald-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Sliders className="h-4 w-4" />
              HSV Calibrator
            </button>
            <button
              type="button"
              onClick={() => setTab('tests')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                tab === 'tests'
                  ? 'bg-emerald-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <FlaskConical className="h-4 w-4" />
              Logic Tests
            </button>
            <button
              type="button"
              onClick={() => setTab('learn')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                tab === 'learn'
                  ? 'bg-emerald-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <BookOpen className="h-4 w-4" />
              Learn Code
            </button>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-5">
        {tab === 'runner' && <EcoBotRunner hsvRanges={hsvRanges} />}
        {tab === 'dataset' && <DatasetClassifier />}
        {tab === 'calibrate' && (
          <CalibrateTool hsvRanges={hsvRanges} onSaveRanges={handleSaveRanges} />
        )}
        {tab === 'tests' && <LogicTestRunner />}
        {tab === 'learn' && <CodeAcademy />}
      </main>
    </div>
  );
};

export default App;
