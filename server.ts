import express from 'express';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = 3000;

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function classifyWithRetry(
  ai: GoogleGenAI,
  mimeType: string,
  base64Data: string,
  maxRetries = 2
) {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: {
          parts: [
            {
              inlineData: {
                mimeType,
                data: base64Data,
              },
            },
            {
              text:
                'Classify the main object in this photo into one of these exact labels: ' +
                '"plastic", "paper", "food", "metal", "clothes", "electronics", "human", "dog", "cat", "gun", "knife", or "none".',
            },
          ],
        },
        config: {
          systemInstruction:
            'You are the vision classifier for the Yahboom EcoBot multi-object camera system. ' +
            'Always respond with valid JSON matching the schema.',
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              label: {
                type: Type.STRING,
                description:
                  'Must be exactly one of: plastic, paper, food, metal, clothes, electronics, human, dog, cat, gun, knife, none.',
              },
              confidence: {
                type: Type.NUMBER,
                description: 'Confidence between 0.0 and 1.0.',
              },
              itemDescription: {
                type: Type.STRING,
                description: 'Short 2-5 word description of what is visible.',
              },
              reason: {
                type: Type.STRING,
                description: 'One brief sentence explaining why.',
              },
            },
            required: ['label', 'confidence', 'itemDescription', 'reason'],
          },
        },
      });

      const rawText = (response.text ?? '{}').trim();
      const parsed = JSON.parse(rawText) as {
        label?: string;
        confidence?: number;
        itemDescription?: string;
        reason?: string;
      };

      const validLabels = new Set([
        'plastic',
        'paper',
        'food',
        'metal',
        'clothes',
        'electronics',
        'human',
        'dog',
        'cat',
        'gun',
        'knife',
        'none',
      ]);
      const normalized = (parsed.label ?? 'none').toLowerCase().trim();
      const label = validLabels.has(normalized) ? normalized : 'none';
      const confidence =
        typeof parsed.confidence === 'number'
          ? Math.max(0, Math.min(1, parsed.confidence))
          : 0.85;

      return {
        label,
        confidence,
        itemDescription: parsed.itemDescription ?? 'Detected object',
        reason: parsed.reason ?? '',
        dropZone:
          label === 'plastic' ? 'yellow' : label === 'paper' ? 'blue' : 'none',
      };
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isTransient =
        msg.includes('429') ||
        msg.includes('503') ||
        msg.includes('RESOURCE_EXHAUSTED') ||
        msg.includes('UNAVAILABLE');
      if (attempt < maxRetries && isTransient) {
        await new Promise((r) => setTimeout(r, 600 * Math.pow(2, attempt)));
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true });
  });

  const ALLOWED_SOURCE_FILES = new Map<string, string>([
    ['src/lib/localClassifier.ts', path.join(__dirname, 'src', 'lib', 'localClassifier.ts')],
    ['src/components/EcoBotRunner.tsx', path.join(__dirname, 'src', 'components', 'EcoBotRunner.tsx')],
    ['src/components/DatasetClassifier.tsx', path.join(__dirname, 'src', 'components', 'DatasetClassifier.tsx')],
    ['src/lib/ecobot.ts', path.join(__dirname, 'src', 'lib', 'ecobot.ts')],
    ['src/lib/vision.ts', path.join(__dirname, 'src', 'lib', 'vision.ts')],
    ['src/lib/simulator.ts', path.join(__dirname, 'src', 'lib', 'simulator.ts')],
    ['server.ts', path.join(__dirname, 'server.ts')],
    ['vite.config.ts', path.join(__dirname, 'vite.config.ts')],
  ]);

  app.get('/api/source', async (req, res) => {
    const fileKey = typeof req.query.file === 'string' ? req.query.file : '';
    const resolved = ALLOWED_SOURCE_FILES.get(fileKey);
    if (!resolved) {
      res.status(404).json({ error: 'File not in allowlist.' });
      return;
    }
    try {
      const content = await fs.readFile(resolved, 'utf8');
      res.json({ file: fileKey, content });
    } catch {
      res.status(500).json({ error: 'Unable to read source file.' });
    }
  });

  app.post('/api/classify', async (req, res) => {
    try {
      const { mimeType, data } = req.body as {
        mimeType?: string;
        data?: string;
      };
      if (!data || typeof data !== 'string') {
        res.status(400).json({ error: 'Missing base64 image data.' });
        return;
      }
      const safeMime =
        mimeType && mimeType.startsWith('image/') ? mimeType : 'image/jpeg';

      const ai = getGeminiClient();
      const result = await classifyWithRetry(ai, safeMime, data);
      res.json(result);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Classification failed.';
      let status = 500;
      if (msg.includes('GEMINI_API_KEY')) status = 500;
      else if (msg.includes('403') || msg.includes('PERMISSION_DENIED')) status = 403;
      else if (msg.includes('400') || msg.includes('API_KEY_INVALID')) status = 400;
      else if (msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED')) status = 429;
      res.status(status).json({ error: msg });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    app.get('/@vite/client', (_req, res) => {
      res.type('application/javascript').send(`
const sheetsMap = new Map();
export function updateStyle(id, content) {
  let style = sheetsMap.get(id);
  if (!style) {
    style = document.createElement('style');
    style.setAttribute('type', 'text/css');
    style.setAttribute('data-vite-dev-id', id);
    style.textContent = content;
    document.head.appendChild(style);
    sheetsMap.set(id, style);
  } else {
    style.textContent = content;
  }
}
export function removeStyle(id) {
  const style = sheetsMap.get(id);
  if (style) {
    style.remove();
    sheetsMap.delete(id);
  }
}
export function createHotContext() {
  return {
    accept() {},
    acceptExports() {},
    dispose() {},
    prune() {},
    invalidate() {},
    decline() {},
    on() {},
    off() {},
    send() {},
    data: {},
  };
}
export function injectQuery(url) {
  return url;
}
export const ErrorOverlay = typeof HTMLElement !== 'undefined' ? class extends HTMLElement {} : class {};
`);
    });
    const { createServer } = await import('vite');
    const vite = await createServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('/{*splat}', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Yahboom EcoBot server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
