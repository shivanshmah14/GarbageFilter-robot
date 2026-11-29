import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  Bot,
  BrainCircuit,
  Camera,
  Check,
  Code2,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  Eye,
  EyeOff,
  FileCode2,
  GitBranch,
  GraduationCap,
  Layers,
  NotebookPen,
  Presentation,
  ShieldAlert,
  Wrench,
} from 'lucide-react';
import { ALL_CATEGORIES, CATEGORY_COLORS, CATEGORY_SUBITEMS } from '../lib/localClassifier';
import {
  MODEL_COMPARISON_TABLE,
  NOTEBOOK_STEPS,
  TEACHER_QA,
} from '../data/academyContent';
import { PresentationView } from './PresentationView';

type LessonSection =
  | 'presentation'
  | 'notebook'
  | 'teacher_qa'
  | 'model_compare'
  | 'pipeline_lab'
  | 'code_explorer';

interface PipelineStage {
  id: string;
  step: string;
  title: string;
  file: string;
  input: string;
  process: string;
  output: string;
  why: string;
  failureFix: string;
  snippet: string;
}

const PIPELINE_STAGES: PipelineStage[] = [
  {
    id: 'snapshot',
    step: '01',
    title: 'Webcam, Manual Click & 20s Snapshot',
    file: 'src/components/EcoBotRunner.tsx',
    input: 'Live 30fps <video> stream (moving objects can cause motion blur)',
    process:
      'In Manual Only mode, analyzes ONLY when clicked; or in 20s mode captures every 20s onto a 640×480 canvas and saves every analyzed photo to IndexedDB.',
    output: 'Clean 640×480 canvas passed to detectObjectsInFrame(..., { deepScan: true }) + Saved Gallery.',
    why: 'Continuous video wastes CPU on blurry frames. Freezing one sharp still photo lets the detector run a deep multi-scale scan cleanly and keeps a permanent record.',
    failureFix:
      'If camera looks dark or blurry: switch to Manual Only mode, hold still for 1 second, and click "Take Picture & Analyze Now".',
    snippet: `// EcoBotRunner.tsx — capture crisp still frame for deep analysis
const scale = Math.min(1, 640 / Math.max(vw, vh));
w = Math.max(320, Math.round(vw * scale));
h = Math.max(240, Math.round(vh * scale));
sCtx?.drawImage(videoRef.current, 0, 0, w, h);
const boxes = await sharedLocalClassifier.detectObjectsInFrame(scratch, cropScratchRef.current, { deepScan: true });`,
  },
  {
    id: 'proposals',
    step: '02',
    title: 'Region Proposals + Multi-Scale Grid',
    file: 'src/lib/localClassifier.ts',
    input: '640×480 Snapshot Canvas',
    process:
      'COCO-SSD proposes candidate boxes [x, y, w, h] where objects exist. Then a 2×2 & 3×3 multi-scale grid checks areas COCO might miss (like guns, flat paper, or bottle caps), skipping blank walls using pixel variance.',
    output: 'List of cropped 224×224 candidate regions ready for our database model.',
    why: 'COCO-SSD does NOT have classes like "gun", "glue stick", or "stapler", so we only use COCO to locate boxes, never to decide the final label!',
    failureFix:
      'If a tiny item on a busy desk is missed, move closer so the object fills at least ~15% of a box, or add a few webcam photos via Ctrl+A Upload.',
    snippet: `// localClassifier.ts — COCO proposes boxes + grid catches missing items
const cocoPreds = await coco.detect(canvas, 14, 0.25);
if (cand.fromGrid && !hasVisualDetail(cropCtx, 224, 224)) {
  continue; // skip blank walls/ceilings with low pixel variance
}`,
  },
  {
    id: 'mobilenet',
    step: '03',
    title: 'MobileNetV2 Feature Extractor (1280 Numbers)',
    file: 'src/lib/localClassifier.ts',
    input: '224×224 RGB cropped region',
    process:
      'model.infer(crop, true) runs frozen MobileNetV2 and outputs a 1280-number visual fingerprint vector, then l2Normalize() scales its length to 1.0.',
    output: 'Float32Array[1280] normalized embedding vector.',
    why: 'Training a neural net from scratch on raw pixels needs 50,000+ images. Extracting MobileNetV2 features lets our recursive model learn accurately from ~200 photos in 3 seconds!',
    failureFix:
      'Remember to call tensor.dispose() after extracting raw data so WebGL GPU memory never leaks over long webcam sessions.',
    snippet: `// localClassifier.ts — extract 1280-dim visual fingerprint & free GPU memory
const tensor = model.infer(input, true);
const raw = (await tensor.data()) as Float32Array;
tensor.dispose();
return l2Normalize(new Float32Array(raw));`,
  },
  {
    id: 'recursive',
    step: '04',
    title: 'Gated Recursive Neural Network (Depth R=3)',
    file: 'src/lib/localClassifier.ts',
    input: '1280-dim L2-normalized embedding',
    process:
      'Projects 1280→192 neurons, then applies the SAME weight-shared gated residual block 3 times recursively: h_{t+1} = h_t + sigmoid(W_g*h_t) * relu(W_r*h_t), followed by 12-class softmax.',
    output: 'Parent category probabilities across all 12 database labels (plastic, paper, electronics, gun, knife, etc.).',
    why: 'Trained exclusively on THIS database (202 internet photos + your Ctrl+A Camera Roll uploads) across 3 recursive passes with hard-example mining.',
    failureFix:
      'If two categories get confused (e.g. shiny metal vs plastic), upload 15-30 real photos into that category via Ctrl+A and let it auto-retrain.',
    snippet: `// localClassifier.ts — Weight-shared Gated Recursive Residual Loop (R = 3)
for (let step = 0; step < 3; step++) {
  const update = recursiveBlock.apply(h);
  const gate = recursiveGate.apply(h);
  const gated = tf.layers.multiply().apply([gate, update]);
  h = tf.layers.add().apply([h, gated]);
}`,
  },
  {
    id: 'hierarchy',
    step: '05',
    title: '2-Level Hierarchy (Category → Everyday Item)',
    file: 'src/lib/localClassifier.ts',
    input: 'Predicted parent category (e.g. "plastic") + 1280-dim embedding',
    process:
      'Filters database samples inside that parent category and scores each sub-item (e.g. stapler, pen, glue stick, bottle cap) by top-1 + top-2 cosine similarity.',
    output: 'Top-level box label ("PLASTIC 91%") + clickable breakdown ("Model thinks: STAPLER 78%").',
    why: 'Keeping 12 parent classes makes top-level detection accurate, while Level-2 cosine matching distinguishes dozens of specific everyday objects without starving rare classes.',
    failureFix:
      'When uploading new photos (e.g. markers or earbuds), pick the matching everyday item tag so Level-2 knows what sub-item it is.',
    snippet: `// localClassifier.ts — Fair sub-item ranking inside predicted category
const top1 = matches[0];
const top2 = matches[1] ?? top1;
const blendedSim = 0.65 * top1.sim + 0.35 * top2.sim;`,
  },
  {
    id: 'alerts',
    step: '06',
    title: 'Colored Squares, Danger Siren & Robot Brain',
    file: 'src/components/EcoBotRunner.tsx',
    input: 'Final NMS-filtered DetectedBoxObject[] + OpenCV HSV/Lab blobs',
    process:
      'Draws distinct colored boxes with category names. If gun or knife appears, plays a Web Audio alarm siren and speaks "DANGER! DANGER!". Robot Brain drives SEARCH → APPROACH → CARRY → DEPOSIT.',
    output: 'Visual boxes, clickable inspector cards, danger siren, saved snapshots, and (vx, vz) commands.',
    why: 'Separates safety-critical weapon detection from everyday sorting and keeps non-weapon speech silent so there is no noisy spam.',
    failureFix:
      'Browser audio requires one user click first (clicking Webcam or Test Danger unlocks Web Audio + speechSynthesis).',
    snippet: `// EcoBotRunner.tsx — Preemptive weapon danger alarm
if (hasGun) {
  speakAlert('DANGER! DANGER! Gun detected! DANGER! DANGER!', 'danger-gun', {
    danger: true,
    force: fromSnapshot,
  });
}`,
  },
];

interface AnnotatedFileInfo {
  file: string;
  title: string;
  role: string;
  sections: Array<{ name: string; lineHint: number; explanation: string }>;
}

const SOURCE_FILE_GUIDES: AnnotatedFileInfo[] = [
  {
    file: 'src/lib/localClassifier.ts',
    title: 'Recursive ML Engine & Hierarchy',
    role: 'Loads MobileNetV2, COCO-SSD, and the 202-photo database; trains the 3-step Gated Recursive Neural Network in TensorFlow.js; persists user uploads in IndexedDB; runs multi-scale detection and Level-2 sub-item matching.',
    sections: [
      {
        name: 'ALL_CATEGORIES & CATEGORY_SUBITEMS',
        lineHint: 5,
        explanation:
          'Defines the 12 top-level classes, their bounding-box colors, and all everyday sub-items (pen, stapler, glue stick, charger, laptop, fridge, etc.).',
      },
      {
        name: 'buildRecursiveNetwork()',
        lineHint: 365,
        explanation:
          'Creates the TensorFlow.js functional model where a shared Dense + Gate layer runs 3 recursive steps with residual skip connections.',
      },
      {
        name: 'trainRecursiveModel()',
        lineHint: 412,
        explanation:
          'Balances minority classes using jittered mixup, trains across 3 recursive passes, and applies hard-example mining (2x-4x weight on mistakes).',
      },
      {
        name: 'scoreSubLabelWithinCategory()',
        lineHint: 605,
        explanation:
          'Level-2 hierarchy matcher: inside the winning parent category, scores each everyday object fairly using top-1 + top-2 cosine similarity.',
      },
      {
        name: 'detectObjectsInFrame()',
        lineHint: 745,
        explanation:
          'Runs COCO-SSD box proposals + 2×2 / 3×3 grid scan, classifies every valid crop with ONLY the trained recursive model, and deduplicates with NMS.',
      },
    ],
  },
  {
    file: 'src/components/EcoBotRunner.tsx',
    title: 'Live Camera, Manual/20s Snapshot & Saved Gallery',
    role: 'Runs the 2D simulator, webcam stream, Manual Only & 20s snapshot modes, saved analyzed pictures gallery (with JPG & ZIP download), clickable boxes, and Web Audio + speech danger siren.',
    sections: [
      {
        name: 'playDangerSiren() & speakAlert()',
        lineHint: 90,
        explanation:
          'Uses Web Audio oscillators for an urgent two-tone siren and speechSynthesis to scream "DANGER! DANGER!" whenever a gun or knife appears.',
      },
      {
        name: 'captureAndAnalyzeSnapshot()',
        lineHint: 340,
        explanation:
          'Grabs a high-resolution 640×480 still image, runs deepScan, draws colored boxes, and saves the analyzed JPEG to IndexedDB.',
      },
      {
        name: 'handleCanvasBoxClick()',
        lineHint: 800,
        explanation:
          'Maps mouse click coordinates back to bounding box coordinates, picks the tightest matching box, and opens the everyday item inspector.',
      },
    ],
  },
  {
    file: 'src/components/DatasetClassifier.tsx',
    title: 'Ctrl+A Camera Roll Upload & Trainer UI',
    role: 'Handles chunked mass uploads from Camera Roll (skipping non-image files), tags everyday sub-items, triggers recursive training with live epoch progress, and exports 224×224 ZIP datasets.',
    sections: [
      {
        name: 'prepareImagePayloads()',
        lineHint: 57,
        explanation:
          'Resizes each uploaded photo cleanly to 224×224 JPEG in memory and revokes blob URLs immediately so mass Ctrl+A uploads do not leak memory.',
      },
      {
        name: 'ingestFiles()',
        lineHint: 345,
        explanation:
          'Filters out videos/non-images, processes photos in chunks of 6 with progress updates, saves them to IndexedDB, and triggers auto-retrain.',
      },
      {
        name: 'handleExportZip()',
        lineHint: 495,
        explanation:
          'Packages built-in internet photos + your Camera Roll uploads into dataset/<category>/*.jpg inside ecobot_dataset.zip.',
      },
    ],
  },
  {
    file: 'src/lib/ecobot.ts',
    title: 'Robot State Machine (Port of ecobot.py)',
    role: 'Browser TypeScript port of your original Yahboom ROSMASTER robot controller: ColorDetector, HeuristicFloorClassifier, Drive velocity clamping, and 6-state Brain finite state machine.',
    sections: [
      {
        name: 'ColorDetector',
        lineHint: 90,
        explanation:
          'Supports both HSV yellow/blue color thresholding and Lab floor-difference segmentation with morphological open/close cleanup.',
      },
      {
        name: 'Brain.step()',
        lineHint: 250,
        explanation:
          'Executes SEARCH → APPROACH → CARRY → DEPOSIT → BACK_OFF → TURN_AROUND each frame and outputs safe clamped [vx, vz] commands.',
      },
    ],
  },
  {
    file: 'src/lib/vision.ts',
    title: 'Browser OpenCV Math (HSV, Lab, Morphology)',
    role: 'Pure TypeScript implementation of OpenCV functions (cvtColor HSV/Lab, Gaussian blur, inRange, erode/dilate, connected-component blob extraction) running directly on ImageData.',
    sections: [
      {
        name: 'rgbToOpencvHsv() & rgbToOpencvLab()',
        lineHint: 20,
        explanation:
          'Matches OpenCV exact 0..179 Hue and 0..255 Lab scales so hsv_ranges.json works identically in browser and on Raspberry Pi.',
      },
      {
        name: 'extractBlobs()',
        lineHint: 185,
        explanation:
          'BFS connected-components finder returning bounding boxes, pixel areas, and bottom-center anchors.',
      },
    ],
  },
  {
    file: 'server.ts',
    title: 'Express Server, Stub & Optional Gemini Proxy',
    role: 'Runs port 3000 with Vite middleware, serves a WebSocket-free /@vite/client stub to eliminate proxy WebSocket errors, exposes allowlisted /api/source, and keeps optional Gemini SDK server-side.',
    sections: [
      {
        name: '/api/source',
        lineHint: 144,
        explanation:
          'Strict Map allowlist of project files so Code Explorer can read real code safely without path-traversal risk.',
      },
      {
        name: '/@vite/client stub',
        lineHint: 199,
        explanation:
          'Replaces Vite HMR WebSocket client with a clean ES module providing updateStyle/removeStyle/createHotContext with zero WebSocket connections.',
      },
    ],
  },
];

const RECURSIVE_SIM_ITEMS = [
  {
    name: 'Office Stapler',
    parent: 'plastic' as const,
    steps: [
      { label: 'Step 0 (Raw Projection)', parentProbs: { plastic: 48, metal: 31, none: 14, paper: 7 }, subGuess: 'plastic bottle (38%), stapler (34%)' },
      { label: 'Step 1 (Recursive Gate 1)', parentProbs: { plastic: 67, metal: 21, none: 8, paper: 4 }, subGuess: 'stapler (56%), glue stick (22%)' },
      { label: 'Step 2 (Recursive Gate 2)', parentProbs: { plastic: 82, metal: 11, none: 4, paper: 3 }, subGuess: 'stapler (72%), pen (15%)' },
      { label: 'Step 3 (Final Recursive Output)', parentProbs: { plastic: 91, metal: 5, none: 2, paper: 2 }, subGuess: 'stapler (81%), glue stick (11%), pen (8%)' },
    ],
  },
  {
    name: 'Cardboard Shipping Box',
    parent: 'paper' as const,
    steps: [
      { label: 'Step 0 (Raw Projection)', parentProbs: { paper: 54, plastic: 22, food: 14, none: 10 }, subGuess: 'paper bag (41%), cardboard (39%)' },
      { label: 'Step 1 (Recursive Gate 1)', parentProbs: { paper: 71, plastic: 14, food: 9, none: 6 }, subGuess: 'cardboard (61%), envelope (21%)' },
      { label: 'Step 2 (Recursive Gate 2)', parentProbs: { paper: 86, plastic: 7, food: 4, none: 3 }, subGuess: 'cardboard (79%), notebook (12%)' },
      { label: 'Step 3 (Final Recursive Output)', parentProbs: { paper: 94, plastic: 3, food: 2, none: 1 }, subGuess: 'cardboard (87%), paper bag (8%), notebook (5%)' },
    ],
  },
  {
    name: 'Smartphone on Desk',
    parent: 'electronics' as const,
    steps: [
      { label: 'Step 0 (Raw Projection)', parentProbs: { electronics: 52, metal: 24, plastic: 16, none: 8 }, subGuess: 'tablet (45%), phone (42%)' },
      { label: 'Step 1 (Recursive Gate 1)', parentProbs: { electronics: 73, metal: 13, plastic: 9, none: 5 }, subGuess: 'phone (64%), tablet (27%)' },
      { label: 'Step 2 (Recursive Gate 2)', parentProbs: { electronics: 88, metal: 6, plastic: 4, none: 2 }, subGuess: 'phone (78%), charger (12%)' },
      { label: 'Step 3 (Final Recursive Output)', parentProbs: { electronics: 95, metal: 2, plastic: 2, none: 1 }, subGuess: 'phone (85%), tablet (10%), watch (5%)' },
    ],
  },
  {
    name: 'Kitchen Knife (Danger)',
    parent: 'knife' as const,
    steps: [
      { label: 'Step 0 (Raw Projection)', parentProbs: { knife: 51, metal: 34, gun: 9, none: 6 }, subGuess: 'cutlery (44%), kitchen knife (41%)' },
      { label: 'Step 1 (Recursive Gate 1)', parentProbs: { knife: 72, metal: 19, gun: 6, none: 3 }, subGuess: 'kitchen knife (68%), pocket knife (19%)' },
      { label: 'Step 2 (Recursive Gate 2)', parentProbs: { knife: 86, metal: 9, gun: 3, none: 2 }, subGuess: 'kitchen knife (82%), pocket knife (12%)' },
      { label: 'Step 3 (Final Recursive Output)', parentProbs: { knife: 93, metal: 4, gun: 2, none: 1 }, subGuess: 'kitchen knife (88%) → TRIGGERS DANGER! DANGER!' },
    ],
  },
];

const ROBOT_STATES = [
  {
    state: 'SEARCH',
    vx: '0.00 m/s',
    vz: '+0.45 rad/s',
    desc: 'Spins slowly in place scanning camera blobs until a valid target (plastic/paper) crosses minimum area.',
  },
  {
    state: 'APPROACH',
    vx: '+0.22 m/s',
    vz: 'k * (-errX)',
    desc: 'Proportional steering keeps the waste blob centered horizontally while driving forward until bottom-edge reaches pickup range.',
  },
  {
    state: 'CARRY',
    vx: '+0.18 m/s',
    vz: 'steer to zone',
    desc: 'Pushes the item inside the front forks while searching for the matching drop zone (Yellow for Plastic, Blue for Paper).',
  },
  {
    state: 'DEPOSIT',
    vx: '0.00 m/s',
    vz: '0.00 rad/s',
    desc: 'Stops inside the drop zone briefly to release the item and increment sorted count.',
  },
  {
    state: 'BACK_OFF',
    vx: '-0.18 m/s',
    vz: '0.00 rad/s',
    desc: 'Reverses cleanly out of the drop zone for 0.8s so the item stays behind.',
  },
  {
    state: 'TURN_AROUND',
    vx: '0.00 m/s',
    vz: '+0.80 rad/s',
    desc: 'Rotates away from the drop zone for 1.5s, then returns to SEARCH for the next piece of waste.',
  },
];

export const CodeAcademy: React.FC = () => {
  const [section, setSection] = useState<LessonSection>('presentation');

  // Notebook state
  const [nbStepIdx, setNbStepIdx] = useState<number>(0);
  const [nbViewMode, setNbViewMode] = useState<'step' | 'full_sheet'>('step');
  const [selectedLineIdx, setSelectedLineIdx] = useState<number>(0);
  const [showAllLineNotes, setShowAllLineNotes] = useState<boolean>(true);
  const [nbCopiedKey, setNbCopiedKey] = useState<string | null>(null);
  const [checkedLevels, setCheckedLevels] = useState<Record<string, boolean>>(() => {
    try {
      const raw = localStorage.getItem('ecobot_notebook_done_v1');
      return raw ? (JSON.parse(raw) as Record<string, boolean>) : {};
    } catch {
      return {};
    }
  });

  // Teacher Q&A state
  const [qaTopic, setQaTopic] = useState<'all' | 'model' | 'accuracy_failure' | 'comparison'>('all');
  const [quizSelfTest, setQuizSelfTest] = useState<boolean>(false);
  const [revealedQa, setRevealedQa] = useState<Record<string, boolean>>({});

  // Pipeline & Recursive ML state
  const [activeStageId, setActiveStageId] = useState<string>('snapshot');
  const [simItemIdx, setSimItemIdx] = useState<number>(0);
  const [simStep, setSimStep] = useState<number>(3);
  const [activeRobotState, setActiveRobotState] = useState<number>(0);

  // Code Explorer state
  const [selectedFile, setSelectedFile] = useState<string>(SOURCE_FILE_GUIDES[0].file);
  const [sourceContent, setSourceContent] = useState<string>('');
  const [sourceLoading, setSourceLoading] = useState<boolean>(false);
  const [sourceError, setSourceError] = useState<string | null>(null);
  const [highlightLine, setHighlightLine] = useState<number | null>(null);
  const [copied, setCopied] = useState<boolean>(false);

  useEffect(() => {
    if (section !== 'code_explorer') return;
    let active = true;
    setSourceLoading(true);
    setSourceError(null);
    fetch(`/api/source?file=${encodeURIComponent(selectedFile)}`)
      .then(async (r) => {
        const data = (await r.json()) as { content?: string; error?: string };
        if (!r.ok || !data.content) {
          throw new Error(data.error || `HTTP ${r.status}`);
        }
        if (active) setSourceContent(data.content);
      })
      .catch((err) => {
        if (active) {
          setSourceError(err instanceof Error ? err.message : 'Failed to load file.');
        }
      })
      .finally(() => {
        if (active) setSourceLoading(false);
      });
    return () => {
      active = false;
    };
  }, [section, selectedFile]);

  const activeStage =
    PIPELINE_STAGES.find((s) => s.id === activeStageId) ?? PIPELINE_STAGES[0];
  const simItem = RECURSIVE_SIM_ITEMS[simItemIdx];
  const simStepData = simItem.steps[simStep];
  const activeGuide =
    SOURCE_FILE_GUIDES.find((g) => g.file === selectedFile) ?? SOURCE_FILE_GUIDES[0];
  const activeNbStep = NOTEBOOK_STEPS[nbStepIdx] ?? NOTEBOOK_STEPS[0];

  const sourceLines = sourceContent ? sourceContent.split('\n') : [];

  const copyText = async (text: string, key: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setNbCopiedKey(key);
      window.setTimeout(() => setNbCopiedKey(null), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleCopySource = async () => {
    if (!sourceContent) return;
    try {
      await navigator.clipboard.writeText(sourceContent);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const toggleLevelChecked = (id: string) => {
    setCheckedLevels((prev) => {
      const next = { ...prev, [id]: !prev[id] };
      try {
        localStorage.setItem('ecobot_notebook_done_v1', JSON.stringify(next));
      } catch {
        // ignore storage errors
      }
      return next;
    });
  };

  const buildNotebookStepText = (step: (typeof NOTEBOOK_STEPS)[number], includeNotes: boolean) => {
    if (!includeNotes) {
      return `// ${step.levelLabel.toUpperCase()}: ${step.title} (${step.file})\n${step.lines
        .map((l) => l.code)
        .join('\n')}`;
    }
    return [
      `====================================================`,
      `${step.levelLabel.toUpperCase()} (${step.phase})`,
      `${step.title}`,
      `File: ${step.file}`,
      `What I'm Talking About: ${step.whatImTalkingAbout}`,
      `Flow Connection: ${step.connectsFromPrevious}`,
      `Notebook Summary: ${step.notebookSummary}`,
      `Why Important: ${step.whyImportant}`,
      `----------------------------------------------------`,
      ...step.lines.map((l, i) => `Line ${i + 1}: ${l.code}\n   -> Meaning: ${l.explain}`),
    ].join('\n');
  };

  const handleDownloadFullNotebookTxt = () => {
    const content = [
      `YAHBOOM ECOBOT — COMPLETE STEP-BY-STEP NOTEBOOK STUDY PACK`,
      `=========================================================`,
      ``,
      ...NOTEBOOK_STEPS.map((s) => buildNotebookStepText(s, true) + '\n'),
      `=========================================================`,
      `TEACHER VIVA QUESTIONS & ANSWERS`,
      `=========================================================`,
      ...TEACHER_QA.map(
        (qa) =>
          `\n${qa.question}\nShort Answer: ${qa.shortAnswer}\n${qa.detailedPoints
            .map((p) => `  - ${p}`)
            .join('\n')}`
      ),
    ].join('\n');

    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ecobot-notebook-study-guide.txt';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const filteredQA =
    qaTopic === 'all' ? TEACHER_QA : TEACHER_QA.filter((q) => q.topic === qaTopic);

  return (
    <div className="space-y-4">
      {/* Header + Honest GitHub Status */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 font-mono text-base font-bold text-slate-100">
              <BookOpen className="h-5 w-5 text-emerald-400" />
              EcoBot Learning Hub, Notebook Pack &amp; Interactive Presentation
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Interactive presentation for beginners, step-by-step code to copy into your notebook with every line explained, Teacher Q&amp;A prep, and Gemini vs. ChatGPT model comparison.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5 rounded-lg bg-slate-950 p-1 text-xs">
            {(
              [
                ['presentation', '1. Presentation', Presentation],
                ['notebook', '2. Copy for Notebook', NotebookPen],
                ['teacher_qa', '3. Teacher Q&A', GraduationCap],
                ['model_compare', '4. Model Sketch & AI Compare', Layers],
                ['pipeline_lab', '5. ML Lab & Robot Brain', BrainCircuit],
                ['code_explorer', '6. Live Source Files', Code2],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                type="button"
                onClick={() => setSection(id)}
                className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 font-medium transition ${
                  section === id
                    ? 'bg-emerald-600 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* GitHub Clarification Banner */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
          <div className="flex items-start gap-2">
            <GitBranch className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <div>
              <span className="font-semibold">GitHub Status:</span> Your original repo (
              <span className="font-mono">shivanshmah14/yahboom-ecobot</span>) is untouched.
              Because this cloud sandbox has no GitHub login or <span className="font-mono">.git</span> remote, the updated code lives here in AI Studio — export it when ready or copy every step in{' '}
              <button
                type="button"
                onClick={() => setSection('notebook')}
                className="font-semibold underline hover:text-white"
              >
                2. Copy for Notebook
              </button>{' '}
              or{' '}
              <button
                type="button"
                onClick={() => setSection('code_explorer')}
                className="font-semibold underline hover:text-white"
              >
                6. Live Source Files
              </button>
              .
            </div>
          </div>
          <a
            href="https://github.com/shivanshmah14/yahboom-ecobot"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 rounded bg-slate-900 px-2.5 py-1 font-mono text-[11px] text-amber-200 ring-1 ring-amber-500/40 hover:bg-slate-800"
          >
            Original Repo
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>
      </div>

      {/* SECTION 1: INTERACTIVE PRESENTATION */}
      {section === 'presentation' && (
        <PresentationView
          onJumpToNotebook={() => setSection('notebook')}
          onJumpToComparison={() => setSection('model_compare')}
        />
      )}

      {/* SECTION 2: CHRONOLOGICAL LEVEL 1 -> LEVEL 12 NOTEBOOK MODE */}
      {section === 'notebook' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900 p-3">
            <div>
              <div className="font-mono text-sm font-bold text-emerald-300">
                Chronological Notebook Guide: Level 1 → Level {NOTEBOOK_STEPS.length} (
                {NOTEBOOK_STEPS.filter((s) => checkedLevels[s.id]).length}/{NOTEBOOK_STEPS.length}{' '}
                Copied)
              </div>
              <div className="text-xs text-slate-400">
                Starts at Level 1 (imports &amp; setup) and walks chronologically all the way to Level 12 (saving photos &amp; robot movement), telling you exactly what each part is talking about before every line.
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-1 rounded-lg bg-slate-950 p-1 text-xs">
                <button
                  type="button"
                  onClick={() => setNbViewMode('step')}
                  className={`rounded px-2.5 py-1 font-mono font-medium ${
                    nbViewMode === 'step'
                      ? 'bg-emerald-600 text-white'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Step-by-Step (Level 1→12)
                </button>
                <button
                  type="button"
                  onClick={() => setNbViewMode('full_sheet')}
                  className={`rounded px-2.5 py-1 font-mono font-medium ${
                    nbViewMode === 'full_sheet'
                      ? 'bg-emerald-600 text-white'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Full Chronological Sheet
                </button>
              </div>
              <button
                type="button"
                onClick={() => setShowAllLineNotes((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 font-mono text-xs text-slate-200 hover:bg-slate-700"
              >
                {showAllLineNotes ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                {showAllLineNotes ? 'Hide Line Notes' : 'Show All Line Notes'}
              </button>
              <button
                type="button"
                onClick={() =>
                  void copyText(
                    NOTEBOOK_STEPS.map((s) => buildNotebookStepText(s, true)).join('\n\n'),
                    'all-steps'
                  )
                }
                className="inline-flex items-center gap-1.5 rounded-lg bg-purple-600/90 px-3 py-1.5 font-mono text-xs font-semibold text-white hover:bg-purple-500"
              >
                {nbCopiedKey === 'all-steps' ? (
                  <Check className="h-3.5 w-3.5" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {nbCopiedKey === 'all-steps' ? 'Copied All 12 Levels!' : 'Copy All 12 Levels'}
              </button>
              <button
                type="button"
                onClick={handleDownloadFullNotebookTxt}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 font-mono text-xs font-semibold text-white hover:bg-emerald-500"
              >
                <Download className="h-3.5 w-3.5" />
                Download Notebook (.txt)
              </button>
            </div>
          </div>

          {nbViewMode === 'step' ? (
            <div className="grid gap-4 lg:grid-cols-12">
              {/* Left Chronological Level Selector */}
              <div className="space-y-1.5 lg:col-span-4">
                {NOTEBOOK_STEPS.map((st, idx) => {
                  const active = idx === nbStepIdx;
                  const done = Boolean(checkedLevels[st.id]);
                  return (
                    <button
                      key={st.id}
                      type="button"
                      onClick={() => {
                        setNbStepIdx(idx);
                        setSelectedLineIdx(0);
                      }}
                      className={`w-full rounded-xl border p-2.5 text-left transition ${
                        active
                          ? 'border-emerald-400 bg-emerald-500/15'
                          : done
                          ? 'border-emerald-900/60 bg-slate-900/70 hover:border-slate-700'
                          : 'border-slate-800 bg-slate-900 hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono text-[10px]">
                        <span className="font-bold text-emerald-400">
                          {st.levelLabel.toUpperCase()} • {st.phase.split(':')[0]}
                        </span>
                        <span className={done ? 'font-bold text-emerald-300' : 'text-slate-500'}>
                          {done ? 'Copied ✓' : `${st.lines.length} lines`}
                        </span>
                      </div>
                      <div className="mt-1 font-mono text-xs font-bold text-slate-100">
                        {st.title}
                      </div>
                      <div className="mt-0.5 truncate font-mono text-[10px] text-slate-400">
                        {st.file}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Right Level Detail + Context + Line-by-Line Box */}
              <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900 p-4 lg:col-span-8">
                <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-800 pb-3">
                  <div>
                    <div className="font-mono text-xs font-bold text-emerald-400">
                      {activeNbStep.phase} • {activeNbStep.file}
                    </div>
                    <h3 className="mt-0.5 font-mono text-base font-bold text-slate-100">
                      {activeNbStep.title}
                    </h3>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      onClick={() => toggleLevelChecked(activeNbStep.id)}
                      className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 font-mono text-xs font-semibold ${
                        checkedLevels[activeNbStep.id]
                          ? 'bg-emerald-600 text-white'
                          : 'bg-slate-800 text-slate-200 hover:bg-slate-700'
                      }`}
                    >
                      <Check className="h-3.5 w-3.5" />
                      {checkedLevels[activeNbStep.id] ? 'Copied to Notebook ✓' : 'Mark Copied'}
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void copyText(buildNotebookStepText(activeNbStep, false), 'step-code')
                      }
                      className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 font-mono text-xs text-slate-200 hover:bg-slate-700"
                    >
                      {nbCopiedKey === 'step-code' ? (
                        <Check className="h-3.5 w-3.5 text-emerald-400" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      Copy Code Only
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void copyText(buildNotebookStepText(activeNbStep, true), 'step-notes')
                      }
                      className="inline-flex items-center gap-1 rounded-lg bg-purple-600/90 px-2.5 py-1.5 font-mono text-xs font-semibold text-white hover:bg-purple-500"
                    >
                      {nbCopiedKey === 'step-notes' ? (
                        <Check className="h-3.5 w-3.5" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      Copy Code + Notes
                    </button>
                  </div>
                </div>

                {/* Crystal-Clear Context Banner: Tell me what I'm talking about */}
                <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs">
                  <div className="font-mono text-[10px] font-bold uppercase text-amber-300">
                    What You Are Talking About in {activeNbStep.levelLabel} (Read Before Writing!)
                  </div>
                  <p className="mt-1 leading-relaxed text-amber-100">
                    {activeNbStep.whatImTalkingAbout}
                  </p>
                  <div className="mt-2 border-t border-amber-500/20 pt-1.5 text-[11px] text-amber-200/90">
                    <span className="font-semibold">Chronological Link:</span>{' '}
                    {activeNbStep.connectsFromPrevious}
                  </div>
                </div>

                <div className="grid gap-2 text-xs sm:grid-cols-2">
                  <div className="rounded-lg bg-slate-950 p-3">
                    <div className="font-mono text-[10px] font-bold uppercase text-sky-400">
                      What to Write at Top of Notebook Page
                    </div>
                    <p className="mt-1 text-slate-200">{activeNbStep.notebookSummary}</p>
                  </div>
                  <div className="rounded-lg bg-slate-950 p-3">
                    <div className="font-mono text-[10px] font-bold uppercase text-purple-400">
                      Why Teacher Cares About This Step
                    </div>
                    <p className="mt-1 text-slate-300">{activeNbStep.whyImportant}</p>
                  </div>
                </div>

                {/* Line-by-Line Interactive Block */}
                <div className="space-y-1.5 rounded-xl border border-slate-800 bg-slate-950 p-3">
                  <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-slate-400">
                    <span>Write these lines in order (click any line to focus):</span>
                    <span>
                      Line {selectedLineIdx + 1} / {activeNbStep.lines.length}
                    </span>
                  </div>
                  {activeNbStep.lines.map((line, lIdx) => {
                    const selected = lIdx === selectedLineIdx;
                    return (
                      <div
                        key={lIdx}
                        onClick={() => setSelectedLineIdx(lIdx)}
                        className={`cursor-pointer rounded-lg border p-2 transition ${
                          selected
                            ? 'border-emerald-500/60 bg-emerald-950/25'
                            : 'border-slate-800/80 bg-slate-900/60 hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-start gap-2 font-mono text-[11px]">
                          <span className="w-6 shrink-0 select-none text-right text-slate-500">
                            {lIdx + 1}.
                          </span>
                          <code className="overflow-x-auto whitespace-pre-wrap break-all text-emerald-300">
                            {line.code}
                          </code>
                        </div>
                        {(showAllLineNotes || selected) && (
                          <div className="mt-1.5 ml-8 rounded bg-slate-950/90 px-2.5 py-1.5 text-xs text-slate-200">
                            <span className="font-mono text-[10px] font-bold uppercase text-amber-300">
                              Meaning:{' '}
                            </span>
                            {line.explain}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                <div className="flex items-center justify-between pt-1">
                  <button
                    type="button"
                    disabled={nbStepIdx === 0}
                    onClick={() => {
                      setNbStepIdx((i) => Math.max(0, i - 1));
                      setSelectedLineIdx(0);
                    }}
                    className="rounded-lg bg-slate-800 px-3 py-1.5 font-mono text-xs text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                  >
                    ← Previous ({nbStepIdx > 0 ? NOTEBOOK_STEPS[nbStepIdx - 1].levelLabel : 'Start'})
                  </button>
                  <button
                    type="button"
                    disabled={nbStepIdx === NOTEBOOK_STEPS.length - 1}
                    onClick={() => {
                      setNbStepIdx((i) => Math.min(NOTEBOOK_STEPS.length - 1, i + 1));
                      setSelectedLineIdx(0);
                    }}
                    className="rounded-lg bg-emerald-600 px-3 py-1.5 font-mono text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
                  >
                    Next (
                    {nbStepIdx < NOTEBOOK_STEPS.length - 1
                      ? NOTEBOOK_STEPS[nbStepIdx + 1].levelLabel
                      : 'Done'}
                    ) →
                  </button>
                </div>
              </div>
            </div>
          ) : (
            /* FULL CHRONOLOGICAL NOTEBOOK SHEET (LEVEL 1 TO LEVEL 12 IN ONE CONTINUOUS SCRIPT) */
            <div className="space-y-4">
              {NOTEBOOK_STEPS.map((st) => (
                <div
                  key={st.id}
                  className="rounded-xl border border-slate-800 bg-slate-900 p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
                    <div>
                      <div className="font-mono text-[11px] font-bold text-emerald-400">
                        {st.phase} • {st.file}
                      </div>
                      <h3 className="font-mono text-sm font-bold text-slate-100">{st.title}</h3>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => toggleLevelChecked(st.id)}
                        className={`inline-flex items-center gap-1 rounded px-2.5 py-1 font-mono text-[11px] font-semibold ${
                          checkedLevels[st.id]
                            ? 'bg-emerald-600 text-white'
                            : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                        }`}
                      >
                        <Check className="h-3 w-3" />
                        {checkedLevels[st.id] ? 'Copied ✓' : 'Mark Copied'}
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          void copyText(buildNotebookStepText(st, true), `sheet-${st.id}`)
                        }
                        className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 font-mono text-[11px] text-slate-200 hover:bg-slate-700"
                      >
                        {nbCopiedKey === `sheet-${st.id}` ? (
                          <Check className="h-3 w-3 text-emerald-400" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        Copy {st.levelLabel}
                      </button>
                    </div>
                  </div>

                  <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-100">
                    <span className="font-mono text-[10px] font-bold uppercase text-amber-300">
                      What I&apos;m Talking About:{' '}
                    </span>
                    {st.whatImTalkingAbout}
                  </div>

                  <div className="space-y-1.5 rounded-lg bg-slate-950 p-3">
                    {st.lines.map((line, lIdx) => (
                      <div key={lIdx} className="border-b border-slate-900 pb-1.5 last:border-b-0 last:pb-0">
                        <div className="flex items-start gap-2 font-mono text-[11px]">
                          <span className="w-6 shrink-0 select-none text-right text-slate-500">
                            {lIdx + 1}.
                          </span>
                          <code className="whitespace-pre-wrap break-all text-emerald-300">
                            {line.code}
                          </code>
                        </div>
                        {showAllLineNotes && (
                          <div className="mt-1 ml-8 text-xs text-slate-300">
                            <span className="font-mono text-[10px] font-bold text-amber-300">
                              →{' '}
                            </span>
                            {line.explain}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* SECTION 3: TEACHER VIVA Q&A FLASHCARDS */}
      {section === 'teacher_qa' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900 p-3">
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              {(
                [
                  ['all', 'All Questions (8)'],
                  ['model', 'Model & Why'],
                  ['accuracy_failure', 'Accuracy, Failures & Fixes'],
                  ['comparison', 'How Built & Gemini vs ChatGPT'],
                ] as const
              ).map(([t, lbl]) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setQaTopic(t)}
                  className={`rounded-lg px-3 py-1.5 font-mono font-medium transition ${
                    qaTopic === t
                      ? 'bg-purple-600 text-white'
                      : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => {
                setQuizSelfTest((v) => !v);
                setRevealedQa({});
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-mono text-xs font-semibold ${
                quizSelfTest
                  ? 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/50'
                  : 'bg-slate-800 text-slate-200 hover:bg-slate-700'
              }`}
            >
              {quizSelfTest ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              {quizSelfTest ? 'Teacher Test Active (Click Card to Reveal)' : 'Quiz Myself (Hide Answers)'}
            </button>
          </div>

          <div className="grid gap-3 md:grid-cols-2">
            {filteredQA.map((qa) => {
              const show = !quizSelfTest || revealedQa[qa.id];
              return (
                <div
                  key={qa.id}
                  className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900 p-4"
                >
                  <div>
                    <div className="font-mono text-sm font-bold text-emerald-300">
                      {qa.question}
                    </div>
                    {!show ? (
                      <button
                        type="button"
                        onClick={() =>
                          setRevealedQa((prev) => ({ ...prev, [qa.id]: true }))
                        }
                        className="mt-3 w-full rounded-lg border border-dashed border-amber-500/40 bg-amber-500/10 py-6 font-mono text-xs font-semibold text-amber-200 hover:bg-amber-500/20"
                      >
                        Try answering out loud first — Click to Reveal Answer
                      </button>
                    ) : (
                      <div className="mt-2.5 space-y-2">
                        <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5 text-xs font-medium text-slate-100">
                          <span className="font-mono text-[10px] font-bold uppercase text-purple-400">
                            Heart-Learn Summary:{' '}
                          </span>
                          {qa.shortAnswer}
                        </div>
                        <ul className="space-y-1.5 text-xs text-slate-300">
                          {qa.detailedPoints.map((pt, idx) => (
                            <li key={idx} className="flex items-start gap-1.5">
                              <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
                              <span>{pt}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* SECTION 4: MODEL ARCHITECTURE SKETCH + GEMINI VS CHATGPT COMPARISON */}
      {section === 'model_compare' && (
        <div className="space-y-4">
          {/* How we got the code + Why this stack */}
          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 text-xs">
              <h3 className="font-mono text-sm font-bold text-emerald-300">
                How We Got This Code &amp; Why This Tech Stack Is Best
              </h3>
              <ul className="mt-2 space-y-2 text-slate-300">
                <li>
                  <span className="font-semibold text-slate-100">1. Origin:</span> Started from your{' '}
                  <span className="font-mono text-emerald-300">shivanshmah14/yahboom-ecobot</span>{' '}
                  Python/OpenCV CLI robot code, then iteratively co-engineered into a full-stack web app.
                </li>
                <li>
                  <span className="font-semibold text-slate-100">2. Why TypeScript + React + TensorFlow.js:</span>{' '}
                  Every student or teacher can open it in any browser immediately (no Python CUDA/OpenCV install errors), TypeScript catches bugs before runtime, and WebGL trains our recursive model locally on your device.
                </li>
                <li>
                  <span className="font-semibold text-slate-100">3. Why Modular Files:</span>{' '}
                  Robot kinematics (<span className="font-mono">ecobot.ts</span>), vision math (<span className="font-mono">vision.ts</span>), ML engine (<span className="font-mono">localClassifier.ts</span>), and saved photos (<span className="font-mono">snapshotHistory.ts</span>) are cleanly separated.
                </li>
              </ul>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 text-xs">
              <h3 className="font-mono text-sm font-bold text-purple-300">
                Would Gemini or ChatGPT Give the Exact Same Solution?
              </h3>
              <ul className="mt-2 space-y-2 text-slate-300">
                <li>
                  <span className="font-semibold text-rose-300">No — here is why:</span> A generic single prompt to ChatGPT or Gemini almost always gives either a desktop Python script OR a cloud API call that breaks without a paid key.
                </li>
                <li>
                  <span className="font-semibold text-sky-300">What ChatGPT typically produces:</span>{' '}
                  Python <span className="font-mono">cv2 + YOLO</span> terminal script or an OpenAI GPT-4o Vision API wrapper (needs paid key + internet, cannot run Ctrl+A browser training).
                </li>
                <li>
                  <span className="font-semibold text-cyan-300">What Gemini typically produces:</span>{' '}
                  A React/Express app calling <span className="font-mono">@google/genai</span> cloud vision (great zero-shot accuracy, but fails completely if you have no <span className="font-mono">GEMINI_API_KEY</span>).
                </li>
                <li>
                  <span className="font-semibold text-emerald-300">What WE built together:</span>{' '}
                  An offline-first 4-stage hybrid pipeline that trains a 3-pass Gated Recursive Neural Network directly inside your browser!
                </li>
              </ul>
            </div>
          </div>

          {/* Visual Sketch Comparing the 4 Model Pipelines */}
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <h3 className="mb-3 font-mono text-sm font-bold text-slate-100">
              Visual Sketch of the Models: Side-by-Side Architecture Comparison
            </h3>
            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-3">
              <svg viewBox="0 0 900 320" className="w-full min-w-[700px] h-auto">
                <defs>
                  <marker id="arr2" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto">
                    <path d="M0,0 L0,6 L6,3 z" fill="#94a3b8" />
                  </marker>
                </defs>

                {/* Row 1: Our Hybrid Recursive Model */}
                <text x="12" y="24" fill="#c084fc" fontSize="12" fontWeight="bold" fontFamily="monospace">A. OUR HYBRID BROWSER MODEL (Active — 100% Offline, Custom Recursive Net)</text>
                <rect x="12" y="34" width="125" height="44" rx="7" fill="#0f172a" stroke="#38bdf8" strokeWidth="1.5" />
                <text x="74" y="60" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">640×480 Snap</text>
                <line x1="137" y1="56" x2="165" y2="56" stroke="#94a3b8" strokeWidth="1.5" markerEnd="url(#arr2)" />

                <rect x="170" y="34" width="145" height="44" rx="7" fill="#0f172a" stroke="#facc15" strokeWidth="1.5" />
                <text x="242" y="60" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">COCO + Grid Boxes</text>
                <line x1="315" y1="56" x2="343" y2="56" stroke="#94a3b8" strokeWidth="1.5" markerEnd="url(#arr2)" />

                <rect x="348" y="34" width="150" height="44" rx="7" fill="#0f172a" stroke="#10b981" strokeWidth="1.5" />
                <text x="423" y="60" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">MobileNetV2 (1280)</text>
                <line x1="498" y1="56" x2="526" y2="56" stroke="#94a3b8" strokeWidth="1.5" markerEnd="url(#arr2)" />

                <rect x="531" y="34" width="165" height="44" rx="7" fill="#1e1b4b" stroke="#c084fc" strokeWidth="2" />
                <text x="613" y="60" textAnchor="middle" fill="#f3e8ff" fontSize="11" fontWeight="bold" fontFamily="monospace">Recursive R=3 Head</text>
                <line x1="696" y1="56" x2="724" y2="56" stroke="#94a3b8" strokeWidth="1.5" markerEnd="url(#arr2)" />

                <rect x="729" y="34" width="155" height="44" rx="7" fill="#0f172a" stroke="#f97316" strokeWidth="1.5" />
                <text x="806" y="60" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">Sub-Item + Save</text>

                {/* Row 2: Typical ChatGPT / Gemini Cloud API */}
                <text x="12" y="114" fill="#38bdf8" fontSize="12" fontWeight="bold" fontFamily="monospace">B. TYPICAL GEMINI / CHATGPT API SOLUTION (Cloud Only — Needs Key &amp; Internet)</text>
                <rect x="12" y="124" width="160" height="44" rx="7" fill="#0f172a" stroke="#64748b" strokeWidth="1.5" />
                <text x="92" y="150" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">JPEG Base64 Frame</text>
                <line x1="172" y1="146" x2="220" y2="146" stroke="#94a3b8" strokeWidth="1.5" markerEnd="url(#arr2)" />

                <rect x="225" y="124" width="290" height="44" rx="7" fill="#0f172a" stroke="#38bdf8" strokeWidth="1.5" strokeDasharray="5,3" />
                <text x="370" y="150" textAnchor="middle" fill="#7dd3fc" fontSize="11" fontFamily="monospace">Internet → Google/OpenAI Server + API Key</text>
                <line x1="515" y1="146" x2="565" y2="146" stroke="#94a3b8" strokeWidth="1.5" markerEnd="url(#arr2)" />

                <rect x="570" y="124" width="314" height="44" rx="7" fill="#0f172a" stroke="#ef4444" strokeWidth="1.5" />
                <text x="727" y="150" textAnchor="middle" fill="#fca5a5" fontSize="11" fontFamily="monospace">JSON Label (Fails if No API Key)</text>

                {/* Row 3: YOLOv8 / Raw COCO-SSD */}
                <text x="12" y="204" fill="#facc15" fontSize="12" fontWeight="bold" fontFamily="monospace">C. SINGLE-SHOT DETECTOR (YOLOv8 or Raw COCO-SSD — Fixed Classes Unless GPU Retrained)</text>
                <rect x="12" y="214" width="160" height="44" rx="7" fill="#0f172a" stroke="#64748b" strokeWidth="1.5" />
                <text x="92" y="240" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">Camera Frame</text>
                <line x1="172" y1="236" x2="220" y2="236" stroke="#94a3b8" strokeWidth="1.5" markerEnd="url(#arr2)" />

                <rect x="225" y="214" width="290" height="44" rx="7" fill="#0f172a" stroke="#facc15" strokeWidth="1.5" />
                <text x="370" y="240" textAnchor="middle" fill="#fde047" fontSize="11" fontFamily="monospace">Single Convolutional Feature Pyramid</text>
                <line x1="515" y1="236" x2="565" y2="236" stroke="#94a3b8" strokeWidth="1.5" markerEnd="url(#arr2)" />

                <rect x="570" y="214" width="314" height="44" rx="7" fill="#0f172a" stroke="#64748b" strokeWidth="1.5" />
                <text x="727" y="240" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">Boxes + 80 Fixed Classes Only</text>

                {/* Row 4: OpenCV HSV / Lab */}
                <text x="12" y="286" fill="#10b981" fontSize="11.5" fontWeight="bold" fontFamily="monospace">D. CLASSICAL OPENCV MATH (ecobot.py): Frame → HSV / Lab Floor Diff → Fast Blobs (1–3ms, Toy Colors Only)</text>
              </svg>
            </div>
          </div>

          {/* Full Comparison Table */}
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900 p-4">
            <h3 className="mb-3 font-mono text-sm font-bold text-slate-100">
              Complete Differences Table: Our Model vs. ChatGPT vs. Gemini vs. YOLO vs. OpenCV
            </h3>
            <table className="w-full min-w-[820px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 font-mono text-[11px] uppercase text-slate-400">
                  <th className="py-2 pr-3">Model / Solution</th>
                  <th className="py-2 pr-3">How It Works</th>
                  <th className="py-2 pr-3">Offline?</th>
                  <th className="py-2 pr-3">Custom Items?</th>
                  <th className="py-2 pr-3">Accuracy &amp; Speed</th>
                  <th className="py-2 pr-3">Failure Mode</th>
                  <th className="py-2">How To Fix</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-slate-300">
                {MODEL_COMPARISON_TABLE.map((row, idx) => (
                  <tr key={row.model} className={idx === 0 ? 'bg-purple-500/10' : ''}>
                    <td className="py-2.5 pr-3 font-mono font-bold text-slate-100">
                      {row.model}
                      <div className="mt-0.5 text-[10px] font-normal text-slate-400">
                        {row.origin}
                      </div>
                    </td>
                    <td className="py-2.5 pr-3">{row.howItWorks}</td>
                    <td className="py-2.5 pr-3 font-semibold text-emerald-300">{row.offline}</td>
                    <td className="py-2.5 pr-3">{row.customItems}</td>
                    <td className="py-2.5 pr-3">
                      <div className="font-semibold text-slate-100">{row.accuracy}</div>
                      <div className="text-[11px] text-slate-400">{row.speed}</div>
                    </td>
                    <td className="py-2.5 pr-3 text-rose-300">{row.failureMode}</td>
                    <td className="py-2.5 text-emerald-200">{row.howToFix}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SECTION 5: PIPELINE, RECURSIVE ML DEMO & ROBOT BRAIN */}
      {section === 'pipeline_lab' && (
        <div className="space-y-4">
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-6">
            {PIPELINE_STAGES.map((st) => {
              const selected = st.id === activeStage.id;
              return (
                <button
                  key={st.id}
                  type="button"
                  onClick={() => setActiveStageId(st.id)}
                  className={`flex flex-col justify-between rounded-xl border p-3 text-left transition ${
                    selected
                      ? 'border-emerald-400 bg-emerald-500/15 ring-1 ring-emerald-400/50'
                      : 'border-slate-800 bg-slate-900 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="rounded bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] font-bold text-emerald-400">
                      STEP {st.step}
                    </span>
                    <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
                  </div>
                  <div className="mt-2 font-mono text-xs font-bold text-slate-100">
                    {st.title}
                  </div>
                  <div className="mt-1 truncate font-mono text-[10px] text-slate-400">
                    {st.file}
                  </div>
                </button>
              );
            })}
          </div>

          <div className="grid gap-4 lg:grid-cols-12">
            <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900 p-4 lg:col-span-7">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-mono text-sm font-bold text-emerald-300">
                  Step {activeStage.step}: {activeStage.title}
                </h3>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedFile(activeStage.file);
                    setSection('code_explorer');
                  }}
                  className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 font-mono text-[11px] text-sky-300 hover:bg-slate-700"
                >
                  <FileCode2 className="h-3 w-3" />
                  Open {activeStage.file}
                </button>
              </div>

              <div className="grid gap-2 text-xs sm:grid-cols-3">
                <div className="rounded-lg bg-slate-950 p-2.5">
                  <div className="font-mono text-[10px] font-bold uppercase text-sky-400">
                    Input
                  </div>
                  <div className="mt-1 text-slate-300">{activeStage.input}</div>
                </div>
                <div className="rounded-lg bg-slate-950 p-2.5">
                  <div className="font-mono text-[10px] font-bold uppercase text-purple-400">
                    What Happens
                  </div>
                  <div className="mt-1 text-slate-300">{activeStage.process}</div>
                </div>
                <div className="rounded-lg bg-slate-950 p-2.5">
                  <div className="font-mono text-[10px] font-bold uppercase text-emerald-400">
                    Output
                  </div>
                  <div className="mt-1 text-slate-300">{activeStage.output}</div>
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs text-slate-300">
                <span className="font-semibold text-slate-100">Why we built it this way: </span>
                {activeStage.why}
              </div>

              <div className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
                <Wrench className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                <div>
                  <span className="font-semibold">Failure Mode &amp; Fix: </span>
                  {activeStage.failureFix}
                </div>
              </div>
            </div>

            <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900 p-4 lg:col-span-5">
              <div>
                <div className="mb-2 flex items-center justify-between font-mono text-xs text-slate-400">
                  <span>Actual Code From {activeStage.file}</span>
                  <Camera className="h-3.5 w-3.5 text-emerald-400" />
                </div>
                <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] leading-relaxed text-emerald-300">
                  <code>{activeStage.snippet}</code>
                </pre>
              </div>

              <div className="mt-3 rounded-lg bg-slate-950 p-3">
                <div className="mb-2 font-mono text-[11px] font-semibold uppercase text-slate-400">
                  All {ALL_CATEGORIES.length} Trained Database Categories &amp; Sub-Items
                </div>
                <div className="flex max-h-36 flex-wrap gap-1.5 overflow-y-auto">
                  {ALL_CATEGORIES.map((cat) => (
                    <span
                      key={cat}
                      className="inline-flex items-center gap-1 rounded bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-200 ring-1 ring-slate-800"
                      title={CATEGORY_SUBITEMS[cat].join(', ')}
                    >
                      <span
                        className="inline-block h-2 w-2 rounded-xs"
                        style={{ backgroundColor: CATEGORY_COLORS[cat] }}
                      />
                      <span className="font-bold uppercase">{cat}:</span>{' '}
                      <span className="text-slate-400">
                        {CATEGORY_SUBITEMS[cat].slice(0, 3).join(', ')}
                        {CATEGORY_SUBITEMS[cat].length > 3 ? '…' : ''}
                      </span>
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Interactive Recursive Depth Stepper */}
          <div className="grid gap-4 rounded-xl border border-slate-800 bg-slate-900 p-4 lg:grid-cols-12">
            <div className="space-y-3 lg:col-span-6">
              <div>
                <h3 className="font-mono text-sm font-bold text-purple-300">
                  Interactive Demo: Watch the Gated Recursive Network Think
                </h3>
                <p className="mt-1 text-xs text-slate-400">
                  Unlike a single-pass classifier, our TensorFlow.js head applies the same weight-shared layer 3 recursive times:{' '}
                  <span className="font-mono text-slate-200">
                    h(t+1) = h(t) + sigmoid(Wg·h(t)) · relu(Wr·h(t))
                  </span>
                  . Step through R=0 → R=3 below!
                </p>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {RECURSIVE_SIM_ITEMS.map((item, i) => (
                  <button
                    key={item.name}
                    type="button"
                    onClick={() => {
                      setSimItemIdx(i);
                      setSimStep(0);
                    }}
                    className={`rounded-lg px-2.5 py-1.5 font-mono text-xs transition ${
                      simItemIdx === i
                        ? 'bg-purple-600 text-white'
                        : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                    }`}
                  >
                    {item.name}
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {simItem.steps.map((s, idx) => (
                  <button
                    key={s.label}
                    type="button"
                    onClick={() => setSimStep(idx)}
                    className={`rounded-md px-2.5 py-1 font-mono text-xs ${
                      simStep === idx
                        ? 'bg-emerald-600 text-white'
                        : 'bg-slate-950 text-slate-400 ring-1 ring-slate-800 hover:text-slate-200'
                    }`}
                  >
                    Pass R={idx}
                  </button>
                ))}
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
                <div className="font-mono font-bold text-slate-200">{simStepData.label}</div>
                <div className="mt-1.5 text-slate-400">
                  Level-2 Sub-Item Match inside{' '}
                  <span className="font-bold uppercase text-slate-100">{simItem.parent}</span>:{' '}
                  <span className="font-mono text-emerald-300">{simStepData.subGuess}</span>
                </div>
              </div>
            </div>

            <div className="space-y-2.5 rounded-xl border border-slate-800 bg-slate-950 p-4 lg:col-span-6">
              <div className="font-mono text-xs font-semibold text-slate-300">
                Level-1 Parent Class Confidence at Recursive Depth R={simStep}
              </div>
              {Object.entries(simStepData.parentProbs).map(([lbl, pct]) => (
                <div key={lbl} className="space-y-1">
                  <div className="flex justify-between font-mono text-xs">
                    <span className="font-bold uppercase text-slate-200">{lbl}</span>
                    <span className="text-slate-400">{pct}%</span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full transition-all duration-300"
                      style={{
                        width: `${pct}%`,
                        backgroundColor:
                          CATEGORY_COLORS[lbl as keyof typeof CATEGORY_COLORS] || '#10b981',
                      }}
                    />
                  </div>
                </div>
              ))}

              <div className="mt-3 border-t border-slate-800 pt-2.5 font-mono text-[11px] text-slate-400">
                <span className="font-semibold text-purple-300">3-Pass Training Loop:</span> Pass 1 trains on class-balanced mixup embeddings → Pass 2 boosts mistakes by 2×–4× (Hard-Example Mining) → Pass 3 fine-tunes at lr=0.00045.
              </div>
            </div>
          </div>

          {/* 6-State Robot Brain */}
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <h3 className="flex items-center gap-2 font-mono text-sm font-bold text-emerald-300">
              <Bot className="h-4 w-4" />
              How EcoBot&apos;s 6-State Robot Brain Works (from ecobot.py → src/lib/ecobot.ts)
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Click any state below to see the exact wheel speeds (vx, vz) and transition logic running in 2D Arena Sim.
            </p>

            <div className="mt-3 grid gap-2 sm:grid-cols-3 lg:grid-cols-6">
              {ROBOT_STATES.map((st, idx) => (
                <button
                  key={st.state}
                  type="button"
                  onClick={() => setActiveRobotState(idx)}
                  className={`rounded-lg border p-2.5 text-left font-mono transition ${
                    activeRobotState === idx
                      ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                      : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <div className="text-xs font-bold">{st.state}</div>
                  <div className="mt-1 text-[10px] text-slate-400">vx: {st.vx}</div>
                </button>
              ))}
            </div>

            <div className="mt-3 grid gap-3 rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs md:grid-cols-3">
              <div>
                <div className="font-mono text-[10px] uppercase text-slate-500">Active State</div>
                <div className="mt-1 font-mono text-base font-bold text-emerald-300">
                  {ROBOT_STATES[activeRobotState].state}
                </div>
              </div>
              <div>
                <div className="font-mono text-[10px] uppercase text-slate-500">
                  Clamped Wheel Commands
                </div>
                <div className="mt-1 font-mono text-slate-200">
                  vx = {ROBOT_STATES[activeRobotState].vx} • vz ={' '}
                  {ROBOT_STATES[activeRobotState].vz}
                </div>
              </div>
              <div>
                <div className="font-mono text-[10px] uppercase text-slate-500">Behavior</div>
                <div className="mt-1 text-slate-300">{ROBOT_STATES[activeRobotState].desc}</div>
              </div>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 text-xs">
              <h4 className="flex items-center gap-2 font-mono text-sm font-bold text-amber-300">
                <Cpu className="h-4 w-4" />
                Why HSV &amp; Lab Color Spaces Beat Raw RGB
              </h4>
              <ul className="mt-2 space-y-2 text-slate-300">
                <li>
                  <span className="font-semibold text-slate-100">HSV (Hue, Saturation, Value):</span>{' '}
                  Separates color tint (Hue 0–179) from brightness (Value). Yellow stays Hue 18–38 even when a cloud passes over a window!
                </li>
                <li>
                  <span className="font-semibold text-slate-100">CIE Lab Floor Difference:</span>{' '}
                  Samples the bottom 15% of the camera image (the floor right in front of the wheels) to learn the floor&apos;s average (L, a, b), then flags any blob with ΔE &gt; floor_thresh as an object—even brown cardboard!
                </li>
                <li>
                  <span className="font-semibold text-slate-100">Morphology Open + Close:</span>{' '}
                  Open (erode → dilate) deletes single-pixel camera noise; Close (dilate → erode) fills holes inside shiny bottles.
                </li>
              </ul>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 text-xs">
              <h4 className="flex items-center gap-2 font-mono text-sm font-bold text-rose-300">
                <ShieldAlert className="h-4 w-4" />
                Safety Siren &amp; WebSocket Proxy Fix Explained
              </h4>
              <ul className="mt-2 space-y-2 text-slate-300">
                <li>
                  <span className="font-semibold text-slate-100">Weapon Danger Priority:</span>{' '}
                  When <span className="font-mono text-rose-300">gun</span> or{' '}
                  <span className="font-mono text-rose-300">knife</span> passes both Recursive Model probability and cosine similarity gates, <span className="font-mono">playDangerSiren()</span> generates a 980Hz/680Hz sawtooth alarm and speaks &quot;DANGER! DANGER!&quot;.
                </li>
                <li>
                  <span className="font-semibold text-slate-100">Why @vite/client:454:31 Happened:</span>{' '}
                  Even with <span className="font-mono">hmr: false</span>, Vite&apos;s dev script opens a WebSocket that Cloud Run closes. Intercepting <span className="font-mono">/@vite/client</span> in <span className="font-mono">server.ts</span> keeps CSS injection working with zero WebSockets.
                </li>
                <li className="flex items-center gap-1.5 text-amber-200">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                  Verified via HTTP that <span className="font-mono">/@vite/client</span> returns 0 WebSocket calls while preserving CSS hot-style injection.
                </li>
              </ul>
            </div>
          </div>
        </div>
      )}

      {/* SECTION 6: LIVE ANNOTATED CODE EXPLORER */}
      {section === 'code_explorer' && (
        <div className="grid gap-4 lg:grid-cols-12">
          {/* File Selector & Plain-English Section Guide */}
          <div className="space-y-3 lg:col-span-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
              <div className="mb-2 font-mono text-xs font-bold uppercase text-slate-400">
                Select Actual App File
              </div>
              <div className="space-y-1">
                {SOURCE_FILE_GUIDES.map((g) => (
                  <button
                    key={g.file}
                    type="button"
                    onClick={() => {
                      setSelectedFile(g.file);
                      setHighlightLine(null);
                    }}
                    className={`w-full rounded-lg border px-2.5 py-2 text-left transition ${
                      selectedFile === g.file
                        ? 'border-emerald-400 bg-emerald-500/15 text-emerald-200'
                        : 'border-slate-800 bg-slate-950 text-slate-300 hover:border-slate-700'
                    }`}
                  >
                    <div className="font-mono text-xs font-bold">{g.file}</div>
                    <div className="text-[11px] text-slate-400">{g.title}</div>
                  </button>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
              <div className="font-mono text-xs font-bold text-slate-100">
                What This File Does
              </div>
              <p className="mt-1 text-xs leading-relaxed text-slate-300">{activeGuide.role}</p>

              <div className="mt-3 font-mono text-[11px] font-bold uppercase text-slate-400">
                Key Functions (Click to Jump)
              </div>
              <div className="mt-1.5 space-y-2">
                {activeGuide.sections.map((sec) => (
                  <button
                    key={sec.name}
                    type="button"
                    onClick={() => setHighlightLine(sec.lineHint)}
                    className="w-full rounded-lg border border-slate-800 bg-slate-950 p-2 text-left hover:border-sky-500/50"
                  >
                    <div className="flex items-center justify-between font-mono text-xs font-bold text-sky-300">
                      <span>{sec.name}</span>
                      <span className="text-[10px] text-slate-500">~L{sec.lineHint}</span>
                    </div>
                    <div className="mt-1 text-[11px] leading-snug text-slate-400">
                      {sec.explanation}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Live Source Viewer */}
          <div className="flex flex-col rounded-xl border border-slate-800 bg-slate-900 p-3 lg:col-span-8">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="font-mono text-xs font-bold text-slate-100">
                  {selectedFile}
                </span>
                <span className="ml-2 font-mono text-[11px] text-slate-500">
                  ({sourceLines.length} lines)
                </span>
              </div>
              <button
                type="button"
                onClick={() => void handleCopySource()}
                disabled={!sourceContent}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-2.5 py-1 font-mono text-xs text-slate-200 hover:bg-slate-700 disabled:opacity-40"
              >
                {copied ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                    Copied!
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    Copy File
                  </>
                )}
              </button>
            </div>

            {sourceLoading ? (
              <div className="flex h-96 items-center justify-center rounded-lg bg-slate-950 font-mono text-xs text-slate-400">
                Loading {selectedFile}...
              </div>
            ) : sourceError ? (
              <div className="rounded-lg bg-rose-500/10 p-4 font-mono text-xs text-rose-300">
                {sourceError}
              </div>
            ) : (
              <div className="max-h-[640px] overflow-auto rounded-lg border border-slate-800 bg-slate-950 font-mono text-[11px] leading-5">
                {sourceLines.map((lineText, idx) => {
                  const lineNum = idx + 1;
                  const isNearJump =
                    highlightLine !== null &&
                    lineNum >= highlightLine &&
                    lineNum <= highlightLine + 12;
                  return (
                    <div
                      key={lineNum}
                      className={`flex px-2 ${
                        isNearJump ? 'bg-sky-500/15 text-sky-100' : 'text-slate-300'
                      }`}
                    >
                      <span className="w-10 shrink-0 select-none pr-3 text-right text-slate-600">
                        {lineNum}
                      </span>
                      <span className="whitespace-pre">{lineText || ' '}</span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
