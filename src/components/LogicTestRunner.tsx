import React, { useEffect, useState } from 'react';
import { CheckCircle2, Play, XCircle } from 'lucide-react';
import { TestCaseResult, runLogicTestSuite } from '../lib/testLogic';

export const LogicTestRunner: React.FC = () => {
  const [results, setResults] = useState<TestCaseResult[]>([]);

  const execute = () => {
    setResults(runLogicTestSuite());
  };

  useEffect(() => {
    execute();
  }, []);

  const passedCount = results.filter((r) => r.passed).length;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/80 p-3">
        <div>
          <h2 className="font-mono text-sm font-bold text-slate-100">
            test logic.py — Hardware-Free State Machine & Detector Suite
          </h2>
          <p className="text-xs text-slate-400">
            Validates ColorDetector, ColorClassifier, floor mode Lab segmentation, and Brain transitions on synthetic 640×480 frames.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <span
            className={`rounded-lg px-3 py-1 font-mono text-xs font-semibold ${
              results.length > 0 && passedCount === results.length
                ? 'bg-emerald-500/20 text-emerald-300'
                : 'bg-rose-500/20 text-rose-300'
            }`}
          >
            {passedCount} / {results.length} PASS
          </span>
          <button
            type="button"
            onClick={execute}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-500"
          >
            <Play className="h-4 w-4" />
            Re-run Tests
          </button>
        </div>
      </div>

      {(['color', 'floor'] as const).map((suite) => {
        const items = results.filter((r) => r.suite === suite);
        return (
          <div
            key={suite}
            className="rounded-xl border border-slate-800 bg-slate-900 p-4"
          >
            <h3 className="mb-3 font-mono text-xs font-bold uppercase tracking-wider text-slate-400">
              {suite === 'color'
                ? 'Color Mode (Yellow Plastic / Blue Paper)'
                : 'Floor Mode (Lab Floor Difference + StubML)'}
            </h3>
            <div className="divide-y divide-slate-800/80">
              {items.map((r, i) => (
                <div
                  key={i}
                  className="flex flex-wrap items-center justify-between gap-2 py-2 font-mono text-xs"
                >
                  <div className="flex items-center gap-2">
                    {r.passed ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                    ) : (
                      <XCircle className="h-4 w-4 shrink-0 text-rose-400" />
                    )}
                    <span className={r.passed ? 'text-slate-200' : 'text-rose-300'}>
                      {r.name}
                    </span>
                  </div>
                  <span className="text-slate-500">{r.detail}</span>
                </div>
              ))}
            </div>
          </div>
        );
      })}
    </div>
  );
};
