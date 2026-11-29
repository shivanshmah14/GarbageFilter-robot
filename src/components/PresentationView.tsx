import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronRight,
  Cpu,
  GraduationCap,
  Layers,
  Presentation,
  RotateCcw,
  Sparkles,
  Users,
  Wrench,
  XCircle,
} from 'lucide-react';
import { PRESENTATION_SLIDES } from '../data/academyContent';
import { ALL_CATEGORIES, CATEGORY_COLORS } from '../lib/localClassifier';

interface PresentationViewProps {
  onJumpToNotebook: () => void;
  onJumpToComparison: () => void;
}

const DEMO_WHY_AI_ITEMS = [
  {
    name: 'Clear Plastic Bottle',
    hsvResult: 'FAILS — invisible or reads wall color behind it',
    cocoResult: 'Only says "bottle" (doesn’t know plastic vs. glass)',
    oursResult: 'PLASTIC (92%) → Specific item: plastic bottle (86%)',
  },
  {
    name: 'Brown Cardboard Box',
    hsvResult: 'FAILS — not bright blue paper, gets ignored',
    cocoResult: 'FAILS — COCO-SSD has NO "cardboard" or "paper" class',
    oursResult: 'PAPER (91%) → Specific item: cardboard (87%)',
  },
  {
    name: 'Office Stapler',
    hsvResult: 'FAILS — black/silver looks like shadow',
    cocoResult: 'FAILS — COCO-SSD does NOT know what a stapler is',
    oursResult: 'PLASTIC (89%) → Specific item: stapler (81%)',
  },
  {
    name: 'Kitchen Knife',
    hsvResult: 'FAILS — treats silver blade as background floor',
    cocoResult: 'Sometimes says "knife", NO safety siren or custom classes',
    oursResult: 'KNIFE (93%) → Kitchen knife + SCREAMS "DANGER! DANGER!"',
  },
];

const FAILURE_FIX_CARDS = [
  {
    title: 'Motion Blur on Live Video',
    failure: 'Waving an object quickly smears edges on 30fps video, dropping confidence.',
    fix: 'Use "Manual Only" (analyzes only when clicked) or "Every 20s" still snapshots to freeze a crisp 640×480 photo first.',
  },
  {
    title: 'Tiny Objects (Bottle Cap / Pen)',
    failure: 'COCO-SSD can miss very small objects far from the webcam.',
    fix: 'Our 2×2 & 3×3 multi-scale grid scans subsections automatically, skipping blank walls with pixel variance filtering.',
  },
  {
    title: 'Class Imbalance (42 Plastic vs 8 Knives)',
    failure: 'A naive model memorizes the biggest folder and ignores smaller folders.',
    fix: 'trainRecursiveModel() balances every class with jittered mixup and weights mistakes 3.5× in Pass 2.',
  },
  {
    title: 'Dim Room / Different Camera Angle',
    failure: 'Studio internet photos look brighter than a real bedroom or classroom desk.',
    fix: 'Go to AI Classifier & Dataset → Ctrl+A upload 15–30 real photos from your room; it auto-retrains in ~3 seconds!',
  },
];

const VIVA_QUIZ = [
  {
    q: 'Why do we use MobileNetV2 embeddings instead of training a neural network from raw pixels?',
    options: [
      'Raw pixels would need 50,000+ photos; MobileNetV2 gives 1,280 pre-learned shape features so 202 photos train in 3 seconds.',
      'Because browsers cannot display pixels on a canvas.',
      'MobileNetV2 automatically pushes code to GitHub.',
    ],
    correct: 0,
    why: 'Transfer learning reuses visual filters already trained on ImageNet, making small-dataset browser training fast and accurate.',
  },
  {
    q: 'Why do we NOT let COCO-SSD choose the final object label?',
    options: [
      'COCO-SSD runs only on paid OpenAI servers.',
      'COCO-SSD only knows 80 generic classes and does NOT know plastic, paper, stapler, glue stick, charger, or gun.',
      'COCO-SSD outputs audio instead of coordinates.',
    ],
    correct: 1,
    why: 'We borrow COCO-SSD only for bounding-box locations [x, y, w, h], then let our own trained Gated Recursive Net classify the crop.',
  },
  {
    q: 'What makes our classifier head "Recursive"?',
    options: [
      'It deletes old saved photos every 20 seconds.',
      'It passes the thought vector through the exact same weight-shared gated layer 3 times in a loop (R=3).',
      'It calls ChatGPT three times over the internet.',
    ],
    correct: 1,
    why: 'Reusing the same recursive Dense + Sigmoid Gate weights 3 times lets the network refine ambiguous predictions iteratively.',
  },
  {
    q: 'How would a typical Gemini or ChatGPT cloud-vision solution behave differently from ours?',
    options: [
      'They would be identical in every line of code.',
      'Cloud-vision solutions send photos over the internet and break completely without an API key; ours trains and runs 100% offline in the browser.',
      'ChatGPT only writes HTML and cannot detect images.',
    ],
    correct: 1,
    why: 'Standard GPT-4o / Gemini prompts rely on cloud API calls (cost + internet + latency), whereas our app trains locally via TensorFlow.js.',
  },
  {
    q: 'If the model keeps missing a new plastic glue stick in dim lighting, what is the fastest fix?',
    options: [
      'Switch to Manual Only / 20s crisp snapshot AND Ctrl+A upload 15–20 real photos of it under plastic → glue stick.',
      'Lower the frame width to 10 pixels.',
      'Disable MobileNetV2 completely.',
    ],
    correct: 0,
    why: 'Still snapshots remove motion blur, and adding real-room examples lets 3-pass hard-example mining adapt immediately.',
  },
];

export const PresentationView: React.FC<PresentationViewProps> = ({
  onJumpToNotebook,
  onJumpToComparison,
}) => {
  const [slideIdx, setSlideIdx] = useState(0);
  const [audienceMode, setAudienceMode] = useState<'beginner' | 'teacher'>('beginner');
  const [demoItemIdx, setDemoItemIdx] = useState(0);
  const [revealedFixIdx, setRevealedFixIdx] = useState<number | null>(0);
  const [quizAnswers, setQuizAnswers] = useState<Record<number, number>>({});

  const slide = PRESENTATION_SLIDES[slideIdx];
  const totalSlides = PRESENTATION_SLIDES.length;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === 'ArrowRight') {
        setSlideIdx((s) => Math.min(totalSlides - 1, s + 1));
      } else if (e.key === 'ArrowLeft') {
        setSlideIdx((s) => Math.max(0, s - 1));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [totalSlides]);

  const quizScore = VIVA_QUIZ.reduce(
    (acc, q, idx) => (quizAnswers[idx] === q.correct ? acc + 1 : acc),
    0
  );

  return (
    <div className="space-y-4">
      {/* Presentation Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900 p-3">
        <div className="flex items-center gap-2.5">
          <Presentation className="h-5 w-5 text-purple-400" />
          <div>
            <div className="font-mono text-xs font-bold text-slate-100">
              Interactive Project Presentation • Slide {slideIdx + 1} of {totalSlides}
            </div>
            <div className="text-[11px] text-slate-400">
              Covers: {slide.teacherQuestionCovered}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Audience Mode Switcher */}
          <div className="flex items-center gap-1 rounded-lg bg-slate-950 p-1 text-xs">
            <button
              type="button"
              onClick={() => setAudienceMode('beginner')}
              className={`inline-flex items-center gap-1 rounded px-2.5 py-1 font-medium transition ${
                audienceMode === 'beginner'
                  ? 'bg-emerald-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Users className="h-3.5 w-3.5" />
              Explain Simply (Beginner)
            </button>
            <button
              type="button"
              onClick={() => setAudienceMode('teacher')}
              className={`inline-flex items-center gap-1 rounded px-2.5 py-1 font-medium transition ${
                audienceMode === 'teacher'
                  ? 'bg-purple-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <GraduationCap className="h-3.5 w-3.5" />
              Teacher / Technical View
            </button>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={slideIdx === 0}
              onClick={() => setSlideIdx((s) => Math.max(0, s - 1))}
              className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-3 py-1.5 font-mono text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <button
              type="button"
              disabled={slideIdx === totalSlides - 1}
              onClick={() => setSlideIdx((s) => Math.min(totalSlides - 1, s + 1))}
              className="inline-flex items-center gap-1 rounded-lg bg-purple-600 px-3 py-1.5 font-mono text-xs font-semibold text-white hover:bg-purple-500 disabled:opacity-40"
            >
              Next
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Main Slide Canvas */}
      <div className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 via-slate-900 to-slate-950 p-5 shadow-xl">
        <div className="mb-4 border-b border-slate-800 pb-4">
          <div className="font-mono text-[11px] font-bold uppercase tracking-wider text-purple-400">
            Slide {slide.id} • {slide.subtitle}
          </div>
          <h3 className="mt-1 font-mono text-xl font-bold text-slate-100">{slide.title}</h3>
          <p className="mt-2.5 rounded-xl border border-slate-800 bg-slate-950/80 p-3.5 text-sm leading-relaxed text-slate-200">
            {audienceMode === 'beginner' ? slide.beginnerSummary : slide.technicalSummary}
          </p>
        </div>

        {/* Slide Visual Body */}
        {slide.visualType === 'hero' && (
          <div className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3.5">
                <div className="font-mono text-xs font-bold text-emerald-300">
                  12 Main Categories
                </div>
                <div className="mt-1 text-xs text-slate-300">
                  Plastic, Paper, Food, Metal, Clothes, Electronics, Human, Dog, Cat, Gun, Knife &amp; Other.
                </div>
              </div>
              <div className="rounded-xl border border-purple-500/30 bg-purple-500/10 p-3.5">
                <div className="font-mono text-xs font-bold text-purple-300">
                  40+ Everyday Sub-Items
                </div>
                <div className="mt-1 text-xs text-slate-300">
                  Click any box to see if it&apos;s a stapler, pen, glue stick, charger, phone, fridge, or cardboard!
                </div>
              </div>
              <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5">
                <div className="font-mono text-xs font-bold text-amber-300">
                  Manual + Auto Snapshots
                </div>
                <div className="mt-1 text-xs text-slate-300">
                  Analyze only when clicked or every 20s—and every analyzed photo is saved in your gallery!
                </div>
              </div>
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3.5">
                <div className="font-mono text-xs font-bold text-rose-300">
                  100% Offline &amp; Safe
                </div>
                <div className="mt-1 text-xs text-slate-300">
                  Trains right inside the browser on our database (no API key needed) + weapon danger siren.
                </div>
              </div>
            </div>
            <div className="flex flex-wrap gap-1.5 rounded-xl bg-slate-950 p-3">
              {ALL_CATEGORIES.map((c) => (
                <span
                  key={c}
                  className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-2.5 py-1 font-mono text-xs font-bold uppercase text-slate-100 ring-1 ring-slate-800"
                >
                  <span
                    className="h-2.5 w-2.5 rounded-xs"
                    style={{ backgroundColor: CATEGORY_COLORS[c] }}
                  />
                  {c}
                </span>
              ))}
            </div>
          </div>
        )}

        {slide.visualType === 'why_ai' && (
          <div className="space-y-3">
            <div className="text-xs font-semibold text-slate-300">
              Click an everyday object to compare how different approaches handle it:
            </div>
            <div className="flex flex-wrap gap-2">
              {DEMO_WHY_AI_ITEMS.map((item, idx) => (
                <button
                  key={item.name}
                  type="button"
                  onClick={() => setDemoItemIdx(idx)}
                  className={`rounded-lg px-3 py-1.5 font-mono text-xs font-semibold transition ${
                    demoItemIdx === idx
                      ? 'bg-emerald-600 text-white'
                      : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                  }`}
                >
                  {item.name}
                </button>
              ))}
            </div>
            <div className="grid gap-3 md:grid-cols-3">
              <div className="rounded-xl border border-rose-500/30 bg-rose-950/20 p-3.5">
                <div className="font-mono text-xs font-bold text-rose-300">
                  1. Simple HSV Color Rules
                </div>
                <div className="mt-1.5 text-xs text-slate-200">
                  {DEMO_WHY_AI_ITEMS[demoItemIdx].hsvResult}
                </div>
              </div>
              <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-3.5">
                <div className="font-mono text-xs font-bold text-amber-300">
                  2. Raw COCO-SSD Only
                </div>
                <div className="mt-1.5 text-xs text-slate-200">
                  {DEMO_WHY_AI_ITEMS[demoItemIdx].cocoResult}
                </div>
              </div>
              <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/25 p-3.5">
                <div className="font-mono text-xs font-bold text-emerald-300">
                  3. Our Recursive Hybrid AI
                </div>
                <div className="mt-1.5 text-xs text-slate-100">
                  {DEMO_WHY_AI_ITEMS[demoItemIdx].oursResult}
                </div>
              </div>
            </div>
          </div>
        )}

        {slide.visualType === 'pipeline' && (
          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {[
              ['1. Freeze Crisp Frame', 'Manual button click OR 20s timer captures 640×480 picture so moving hands don’t blur.'],
              ['2. Locate Boxes', 'COCO-SSD + 2×2 / 3×3 Grid finds all objects; pixel-variance filter skips empty walls.'],
              ['3. Visual Fingerprint', 'Frozen MobileNetV2 turns each 224×224 box into 1,280 smart numbers (L2-normalized).'],
              ['4. Recursive Thinking (R=3)', 'Our custom network loops 3 times with sigmoid gates to pick the 12-class parent category.'],
              ['5. Sub-Item & Siren', 'Cosine matcher finds the exact item (e.g. stapler) & plays DANGER siren for guns/knives.'],
              ['6. Save Every Picture', 'Annotated JPG + detected labels are stored in IndexedDB Saved Gallery (+ ZIP download).'],
            ].map(([title, desc]) => (
              <div key={title} className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                <div className="font-mono text-xs font-bold text-emerald-300">{title}</div>
                <div className="mt-1 text-xs text-slate-300">{desc}</div>
              </div>
            ))}
          </div>
        )}

        {slide.visualType === 'model_sketch' && (
          <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950 p-4">
            <div className="font-mono text-xs font-bold uppercase text-purple-300">
              Visual Sketch: How Our 4-Stage Model Processes One Photo
            </div>
            <svg viewBox="0 0 880 190" className="w-full h-auto">
              <defs>
                <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
                  <path d="M0,0 L0,6 L7,3 z" fill="#94a3b8" />
                </marker>
              </defs>
              {/* Box 1 */}
              <rect x="10" y="35" width="145" height="110" rx="10" fill="#0f172a" stroke="#38bdf8" strokeWidth="2" />
              <text x="82" y="65" textAnchor="middle" fill="#38bdf8" fontSize="12" fontWeight="bold" fontFamily="monospace">1. SNAPSHOT</text>
              <text x="82" y="88" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">640×480 Frame</text>
              <text x="82" y="106" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">Manual Click or</text>
              <text x="82" y="120" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">20s Timer + Save</text>

              <line x1="155" y1="90" x2="185" y2="90" stroke="#94a3b8" strokeWidth="2" markerEnd="url(#arrow)" />

              {/* Box 2 */}
              <rect x="190" y="35" width="150" height="110" rx="10" fill="#0f172a" stroke="#facc15" strokeWidth="2" />
              <text x="265" y="65" textAnchor="middle" fill="#facc15" fontSize="12" fontWeight="bold" fontFamily="monospace">2. BOX FINDER</text>
              <text x="265" y="88" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">COCO-SSD + Grid</text>
              <text x="265" y="106" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">Crops to 224×224</text>
              <text x="265" y="120" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">Skips blank walls</text>

              <line x1="340" y1="90" x2="370" y2="90" stroke="#94a3b8" strokeWidth="2" markerEnd="url(#arrow)" />

              {/* Box 3 */}
              <rect x="375" y="35" width="150" height="110" rx="10" fill="#0f172a" stroke="#10b981" strokeWidth="2" />
              <text x="450" y="65" textAnchor="middle" fill="#10b981" fontSize="12" fontWeight="bold" fontFamily="monospace">3. MOBILENET V2</text>
              <text x="450" y="88" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">Frozen Backbone</text>
              <text x="450" y="106" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">Outputs 1,280-dim</text>
              <text x="450" y="120" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">Visual Fingerprint</text>

              <line x1="525" y1="90" x2="555" y2="90" stroke="#94a3b8" strokeWidth="2" markerEnd="url(#arrow)" />

              {/* Box 4 */}
              <rect x="560" y="20" width="165" height="140" rx="10" fill="#1e1b4b" stroke="#c084fc" strokeWidth="2.5" />
              <text x="642" y="48" textAnchor="middle" fill="#d8b4fe" fontSize="12" fontWeight="bold" fontFamily="monospace">4. RECURSIVE NET</text>
              <text x="642" y="68" textAnchor="middle" fill="#e2e8f0" fontSize="10.5" fontFamily="monospace">1280 → 192 neurons</text>
              <rect x="580" y="78" width="124" height="44" rx="6" fill="#0f172a" stroke="#a855f7" strokeWidth="1.5" />
              <text x="642" y="96" textAnchor="middle" fill="#f3e8ff" fontSize="10" fontWeight="bold" fontFamily="monospace">LOOP R = 3 STEPS</text>
              <text x="642" y="112" textAnchor="middle" fill="#c084fc" fontSize="9.5" fontFamily="monospace">h + gate * update</text>
              <text x="642" y="142" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">12-Class Softmax</text>

              <line x1="725" y1="90" x2="755" y2="90" stroke="#94a3b8" strokeWidth="2" markerEnd="url(#arrow)" />

              {/* Box 5 */}
              <rect x="760" y="35" width="110" height="110" rx="10" fill="#0f172a" stroke="#f97316" strokeWidth="2" />
              <text x="815" y="65" textAnchor="middle" fill="#fb923c" fontSize="11.5" fontWeight="bold" fontFamily="monospace">5. SUB-ITEM</text>
              <text x="815" y="88" textAnchor="middle" fill="#e2e8f0" fontSize="10.5" fontFamily="monospace">Cosine Match</text>
              <text x="815" y="106" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">e.g. Stapler</text>
              <text x="815" y="120" textAnchor="middle" fill="#fca5a5" fontSize="10" fontFamily="monospace">+ Gun Siren</text>
            </svg>
          </div>
        )}

        {slide.visualType === 'accuracy_training' && (
          <div className="grid gap-3 md:grid-cols-3">
            {[
              {
                pass: 'Pass 1: Balanced Foundation',
                acc: '~78–83%',
                bar: 80,
                color: '#38bdf8',
                detail:
                  'Equalizes every category (7 humans vs 42 plastics) using jittered mixup so rare folders aren’t ignored.',
              },
              {
                pass: 'Pass 2: Hard-Example Mining',
                acc: '~87–91%',
                bar: 89,
                color: '#a855f7',
                detail:
                  'Finds every photo the model guessed wrong or <72% confident on, and weights them 2× to 3.5× harder!',
              },
              {
                pass: 'Pass 3: Gentle Polish',
                acc: '~90–95%',
                bar: 93,
                color: '#10b981',
                detail:
                  'Fine-tunes at learning rate 0.00045 and saves weights permanently to IndexedDB (ecobot-recursive-model-v3).',
              },
            ].map((p) => (
              <div key={p.pass} className="rounded-xl border border-slate-800 bg-slate-950 p-3.5">
                <div className="flex items-center justify-between font-mono text-xs font-bold text-slate-100">
                  <span>{p.pass}</span>
                  <span style={{ color: p.color }}>{p.acc}</span>
                </div>
                <div className="mt-2 h-2.5 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full"
                    style={{ width: `${p.bar}%`, backgroundColor: p.color }}
                  />
                </div>
                <p className="mt-2 text-xs text-slate-300">{p.detail}</p>
              </div>
            ))}
          </div>
        )}

        {slide.visualType === 'failures_fixes' && (
          <div className="grid gap-3 md:grid-cols-2">
            {FAILURE_FIX_CARDS.map((card, i) => {
              const open = revealedFixIdx === i;
              return (
                <button
                  key={card.title}
                  type="button"
                  onClick={() => setRevealedFixIdx(open ? null : i)}
                  className="rounded-xl border border-slate-800 bg-slate-950 p-3.5 text-left transition hover:border-amber-500/50"
                >
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 font-mono text-xs font-bold text-rose-300">
                      <AlertTriangle className="h-3.5 w-3.5" />
                      Failure: {card.title}
                    </span>
                    <ChevronRight
                      className={`h-4 w-4 text-slate-400 transition ${open ? 'rotate-90' : ''}`}
                    />
                  </div>
                  <p className="mt-1.5 text-xs text-slate-300">{card.failure}</p>
                  {open && (
                    <div className="mt-2.5 flex items-start gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-2.5 text-xs text-emerald-200">
                      <Wrench className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      <span>
                        <strong>Our Fix:</strong> {card.fix}
                      </span>
                    </div>
                  )}
                </button>
              );
            })}
          </div>
        )}

        {slide.visualType === 'compare_ai' && (
          <div className="space-y-3">
            <div className="grid gap-3 md:grid-cols-3">
              <div className="rounded-xl border border-purple-500/40 bg-purple-500/10 p-3.5">
                <div className="font-mono text-xs font-bold text-purple-300">
                  Our App (TF.js Hybrid)
                </div>
                <ul className="mt-2 space-y-1 text-xs text-slate-200">
                  <li>• Works 100% offline, $0 API cost</li>
                  <li>• Trains in browser via Ctrl+A uploads</li>
                  <li>• Has 2-level hierarchy + weapon siren + saved gallery</li>
                </ul>
              </div>
              <div className="rounded-xl border border-slate-700 bg-slate-950 p-3.5">
                <div className="font-mono text-xs font-bold text-sky-300">
                  Typical ChatGPT Solution
                </div>
                <ul className="mt-2 space-y-1 text-xs text-slate-300">
                  <li>• Often outputs Python cv2 script or OpenAI GPT-4o API call</li>
                  <li>• Breaks without paid API key or Python/CUDA setup</li>
                  <li>• Doesn’t train a recursive model inside the browser</li>
                </ul>
              </div>
              <div className="rounded-xl border border-slate-700 bg-slate-950 p-3.5">
                <div className="font-mono text-xs font-bold text-cyan-300">
                  Typical Gemini API Solution
                </div>
                <ul className="mt-2 space-y-1 text-xs text-slate-300">
                  <li>• Sends image to Gemini cloud servers (great zero-shot accuracy)</li>
                  <li>• Needs internet + GEMINI_API_KEY + waits 1–2s per photo</li>
                  <li>• Stops working offline (ours keeps running!)</li>
                </ul>
              </div>
            </div>
            <button
              type="button"
              onClick={onJumpToComparison}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 font-mono text-xs font-semibold text-sky-300 hover:bg-slate-700"
            >
              <Layers className="h-3.5 w-3.5" />
              Open Full Side-by-Side Model Sketch &amp; Table
            </button>
          </div>
        )}

        {slide.visualType === 'how_built' && (
          <div className="space-y-3">
            <div className="grid gap-3 md:grid-cols-4">
              {[
                ['Step A: Original Repo', 'Started from shivanshmah14/yahboom-ecobot (Python + OpenCV CLI scripts).'],
                ['Step B: Browser Simulator', 'Translated HSV/Lab vision & 6-state Brain into TypeScript + 2D Canvas Arena.'],
                ['Step C: Database + ML', 'Added 202-image 12-class dataset, sub-item hierarchy, and 3-pass Gated Recursive Net.'],
                ['Step D: Manual & History', 'Added Manual click mode, Saved Analyzed Pictures gallery, and this Learning Academy.'],
              ].map(([t, d]) => (
                <div key={t} className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                  <div className="font-mono text-xs font-bold text-emerald-300">{t}</div>
                  <div className="mt-1 text-xs text-slate-300">{d}</div>
                </div>
              ))}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-100">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-emerald-400" />
                <span>
                  Want to write the key code lines neatly into your notebook with every single line explained?
                </span>
              </div>
              <button
                type="button"
                onClick={onJumpToNotebook}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 font-mono text-xs font-bold text-white hover:bg-emerald-500"
              >
                <BookOpen className="h-3.5 w-3.5" />
                Open Notebook Step-by-Step Guide
              </button>
            </div>
          </div>
        )}

        {slide.visualType === 'quiz' && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-950 px-3 py-2 font-mono text-xs">
              <span className="inline-flex items-center gap-1.5 font-bold text-emerald-300">
                <Sparkles className="h-4 w-4" />
                Score: {quizScore} / {VIVA_QUIZ.length}
              </span>
              <button
                type="button"
                onClick={() => setQuizAnswers({})}
                className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-700"
              >
                <RotateCcw className="h-3 w-3" />
                Reset Quiz
              </button>
            </div>

            <div className="space-y-3">
              {VIVA_QUIZ.map((item, qIdx) => {
                const chosen = quizAnswers[qIdx];
                const answered = chosen !== undefined;
                return (
                  <div
                    key={qIdx}
                    className="rounded-xl border border-slate-800 bg-slate-950 p-3 text-xs"
                  >
                    <div className="font-mono font-bold text-slate-100">
                      Q{qIdx + 1}. {item.q}
                    </div>
                    <div className="mt-2 grid gap-1.5">
                      {item.options.map((opt, oIdx) => {
                        const isChosen = chosen === oIdx;
                        const isCorrect = oIdx === item.correct;
                        let style =
                          'border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-600';
                        if (answered) {
                          if (isCorrect) {
                            style = 'border-emerald-500 bg-emerald-500/15 text-emerald-200';
                          } else if (isChosen) {
                            style = 'border-rose-500 bg-rose-500/15 text-rose-200';
                          }
                        }
                        return (
                          <button
                            key={oIdx}
                            type="button"
                            onClick={() =>
                              setQuizAnswers((prev) => ({ ...prev, [qIdx]: oIdx }))
                            }
                            className={`flex items-center justify-between rounded-lg border px-3 py-2 text-left transition ${style}`}
                          >
                            <span>{opt}</span>
                            {answered && isCorrect && (
                              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                            )}
                            {answered && isChosen && !isCorrect && (
                              <XCircle className="h-4 w-4 shrink-0 text-rose-400" />
                            )}
                          </button>
                        );
                      })}
                    </div>
                    {answered && (
                      <div className="mt-2 rounded bg-slate-900 px-2.5 py-1.5 text-[11px] text-slate-300">
                        <strong className="text-emerald-300">Why:</strong> {item.why}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Slide Dots Strip */}
      <div className="flex flex-wrap items-center justify-center gap-1.5">
        {PRESENTATION_SLIDES.map((s, i) => (
          <button
            key={s.id}
            type="button"
            onClick={() => setSlideIdx(i)}
            className={`rounded-md px-2.5 py-1 font-mono text-[11px] font-semibold transition ${
              i === slideIdx
                ? 'bg-purple-600 text-white'
                : 'bg-slate-900 text-slate-400 ring-1 ring-slate-800 hover:text-slate-200'
            }`}
          >
            {i + 1}. {s.title.split(' ').slice(0, 2).join(' ')}
          </button>
        ))}
      </div>
    </div>
  );
};
