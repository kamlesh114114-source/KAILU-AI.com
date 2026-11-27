
import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';

import { INTELLIGENCE_ROADMAP, modelRouter } from './server/ai/modelRouter.ts';
import { analyzePriceSeries } from './server/finance/quantitativeEngine.ts';

import {
  NexusModelError,
  type InferenceMode,
  type NexusChatMessage,
  type NexusContextPayload,
  type SpecializationTrack,
} from './server/ai/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);

const ALLOWED_DIVISIONS = new Set<SpecializationTrack>([
  'general',
  'finance',
  'business',
]);

const ALLOWED_MIME_TYPES = new Set([
  'text/plain',
  'text/csv',
  'text/markdown',
  'application/json',
  'application/pdf',
  'image/png',
  'image/jpeg',
  'image/webp',
]);

// --------------------------------------------------
// MESSAGE VALIDATION
// --------------------------------------------------

function sanitizeMessages(rawMessages: unknown): NexusChatMessage[] {
  if (!Array.isArray(rawMessages) || rawMessages.length === 0) {
    throw new NexusModelError({
      code: 'VALIDATION_ERROR',
      httpStatus: 400,
      provider: modelRouter.getAdapter().id,
      message: 'Request must include a non-empty messages array.',
      diagnostic: 'Cannot run inference with an empty conversation payload.',
    });
  }

  return rawMessages.slice(-24).map((raw) => {
    const msg = raw as {
      role?: unknown;
      text?: unknown;
      attachments?: {
        name?: unknown;
        mimeType?: unknown;
        data?: unknown;
        isText?: unknown;
      }[];
    };

    if (
      !msg ||
      (msg.role !== 'user' && msg.role !== 'model') ||
      typeof msg.text !== 'string'
    ) {
      throw new NexusModelError({
        code: 'VALIDATION_ERROR',
        httpStatus: 400,
        provider: modelRouter.getAdapter().id,
        message: 'Invalid message format in conversation history.',
        diagnostic:
          'Each message must specify role ("user" or "model") and string text.',
      });
    }

    const attachments = Array.isArray(msg.attachments)
      ? msg.attachments.slice(0, 3).map((att) => {
          if (
            !att ||
            typeof att.name !== 'string' ||
            typeof att.mimeType !== 'string' ||
            typeof att.data !== 'string'
          ) {
            throw new NexusModelError({
              code: 'VALIDATION_ERROR',
              httpStatus: 400,
              provider: modelRouter.getAdapter().id,
              message: 'Invalid attachment payload.',
              diagnostic:
                'Attachment must include name, mimeType, and data.',
            });
          }

          const safeName = att.name
            .replace(/[^\w.\- ]/g, '_')
            .slice(0, 120);

          if (!ALLOWED_MIME_TYPES.has(att.mimeType)) {
            throw new NexusModelError({
              code: 'VALIDATION_ERROR',
              httpStatus: 400,
              provider: modelRouter.getAdapter().id,
              message: `Unsupported file type: ${att.mimeType}`,
              diagnostic: `File "${safeName}" has unsupported MIME type "${att.mimeType}".`,
            });
          }

          if (att.data.length > 7_500_000) {
            throw new NexusModelError({
              code: 'VALIDATION_ERROR',
              httpStatus: 400,
              provider: modelRouter.getAdapter().id,
              message: `File "${safeName}" exceeds the 5 MB attachment limit.`,
              diagnostic: `File "${safeName}" is larger than the 5 MB limit.`,
            });
          }

          return {
            name: safeName,
            mimeType: att.mimeType,
            data: att.data,
            isText: Boolean(att.isText),
          };
        })
      : undefined;

    return {
      role: msg.role,
      text: msg.text.slice(0, 32_000),
      attachments,
    };
  });
}

// --------------------------------------------------
// SERVER
// --------------------------------------------------

async function startServer() {
  const app = express();

  app.disable('x-powered-by');
  app.use(express.json({ limit: '12mb' }));

  // ------------------------------------------------
  // QUANTITATIVE FINANCE ENGINE
  // ------------------------------------------------

  app.post(
    '/api/finance/quantitative-analysis',
    (req: Request, res: Response) => {
      try {
        const body = req.body as {
          prices?: unknown;
          benchmarkPrices?: unknown;
          periodsPerYear?: unknown;
          annualRiskFreeRate?: unknown;
        };

        if (
          !Array.isArray(body.prices) ||
          !body.prices.every((value) => typeof value === 'number')
        ) {
          res.status(400).json({
            success: false,
            error: 'Prices must be an array of numbers.',
          });
          return;
        }

        if (
          body.benchmarkPrices !== undefined &&
          (!Array.isArray(body.benchmarkPrices) ||
            !body.benchmarkPrices.every(
              (value) => typeof value === 'number',
            ))
        ) {
          res.status(400).json({
            success: false,
            error: 'Benchmark prices must be an array of numbers.',
          });
          return;
        }

        const result = analyzePriceSeries({
          prices: body.prices as number[],
          benchmarkPrices: body.benchmarkPrices as number[] | undefined,
          periodsPerYear:
            typeof body.periodsPerYear === 'number'
              ? body.periodsPerYear
              : 252,
          annualRiskFreeRate:
            typeof body.annualRiskFreeRate === 'number'
              ? body.annualRiskFreeRate
              : 0,
        });

        res.json({
          success: true,
          engine: 'KAILU Quantitative Finance Engine',
          methodology: 'Historical price-series analysis',
          result,
        });
      } catch (error) {
        res.status(400).json({
          success: false,
          error:
            error instanceof Error
              ? error.message
              : 'Quantitative analysis failed.',
        });
      }
    },
  );

  // ------------------------------------------------
  // SYSTEM HEALTH
  // ------------------------------------------------

  app.get('/api/health', (_req: Request, res: Response) => {
    const config = modelRouter.getSnapshot();

    res.json({
      ok: true,
      service: 'KAILU AI',
      architecture: 'hybrid-adapter',
      config,
    });
  });

  // ------------------------------------------------
  // AI STATUS
  // ------------------------------------------------

  app.get('/api/ai/status', async (req: Request, res: Response) => {
    const modeQuery =
      req.query.mode === 'local' || req.query.mode === 'cloud'
        ? (req.query.mode as InferenceMode)
        : undefined;

    const modelQuery =
      typeof req.query.model === 'string'
        ? req.query.model
        : undefined;

    const config = modelRouter.getSnapshot();

    const health = await modelRouter.checkHealth({
      mode: modeQuery,
      model: modelQuery,
    });

    res.json({
      config: modelRouter.getSnapshot(),
      health,
      roadmapCount: INTELLIGENCE_ROADMAP.length,
      requestedMode: modeQuery ?? config.mode,
    });
  });

  // ------------------------------------------------
  // AI CONFIGURATION
  // ------------------------------------------------

  app.post('/api/ai/config', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        mode?: InferenceMode;
        localEndpoint?: string;
        localModel?: string;
        cloudModel?: string;
      };

      const config = modelRouter.updateConfig({
        mode: body?.mode,
        localEndpoint: body?.localEndpoint,
        localModel: body?.localModel,
        cloudModel: body?.cloudModel,
      });

      const health = await modelRouter.checkHealth();

      res.json({
        config: modelRouter.getSnapshot(),
        health,
        previousMode: config.mode,
      });
    } catch (err) {
      if (err instanceof NexusModelError) {
        res.status(err.httpStatus).json({
          error: err.message,
          code: err.code,
          diagnostic: err.diagnostic,
          provider: err.provider,
        });
        return;
      }

      res.status(400).json({
        error: 'Invalid configuration request.',
        code: 'INVALID_CONFIG',
        diagnostic:
          err instanceof Error
            ? err.message
            : 'Unable to update AI configuration.',
      });
    }
  });

  // ------------------------------------------------
  // AI CONNECTION TEST
  // ------------------------------------------------

  app.post('/api/ai/test', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        mode?: InferenceMode;
        model?: string;
        localEndpoint?: string;
      };

      const mode =
        body?.mode === 'local' || body?.mode === 'cloud'
          ? body.mode
          : modelRouter.getSnapshot().mode;

      const health = await modelRouter.checkHealth({
        mode,
        model:
          typeof body?.model === 'string'
            ? body.model
            : undefined,
        localEndpoint:
          typeof body?.localEndpoint === 'string'
            ? body.localEndpoint
            : undefined,
      });

      res.json({
        config: modelRouter.getSnapshot(),
        health,
      });
    } catch (err) {
      if (err instanceof NexusModelError) {
        res.status(err.httpStatus).json({
          error: err.message,
          code: err.code,
          diagnostic: err.diagnostic,
          provider: err.provider,
        });
        return;
      }

      res.status(500).json({
        error: 'Connection test failed.',
        code: 'INVALID_CONFIG',
        diagnostic:
          err instanceof Error
            ? err.message
            : 'Unexpected connection test error.',
      });
    }
  });

  // ------------------------------------------------
  // INTELLIGENCE ROADMAP
  // ------------------------------------------------

  app.get('/api/ai/roadmap', (_req: Request, res: Response) => {
    res.json({
      modules: INTELLIGENCE_ROADMAP,
    });
  });

  // ------------------------------------------------
  // AI CHAT STREAMING
  // ------------------------------------------------

  app.post('/api/chat/stream', async (req: Request, res: Response) => {
    const body = req.body as {
      messages?: unknown;
      division?: string;
      mode?: InferenceMode;
      model?: string;
      context?: NexusContextPayload;
    };

    let messages: NexusChatMessage[];

    try {
      messages = sanitizeMessages(body?.messages);
    } catch (err) {
      const nexusErr = err as NexusModelError;

      res.status(nexusErr.httpStatus).json({
        error: nexusErr.message,
        code: nexusErr.code,
        diagnostic: nexusErr.diagnostic,
        provider: nexusErr.provider,
      });

      return;
    }

    const division: SpecializationTrack =
      typeof body?.division === 'string' &&
      ALLOWED_DIVISIONS.has(
        body.division as SpecializationTrack,
      )
        ? (body.division as SpecializationTrack)
        : 'general';

    const requestedMode: InferenceMode | undefined =
      body?.mode === 'local' || body?.mode === 'cloud'
        ? body.mode
        : undefined;

    const requestedModel =
      typeof body?.model === 'string'
        ? body.model.trim()
        : undefined;

    const abortController = new AbortController();

    res.on('close', () => {
      if (!res.writableEnded) {
        abortController.abort();
      }
    });

    let sseStarted = false;

    const startSseIfNeeded = (meta: {
      provider: string;
      mode: string;
      model: string;
    }) => {
      if (sseStarted) return;

      sseStarted = true;

      res.setHeader(
        'Content-Type',
        'text/event-stream; charset=utf-8',
      );
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('Connection', 'keep-alive');

      res.flushHeaders?.();

      res.write(`data: ${JSON.stringify({ meta })}\n\n`);
    };

    const writeEvent = (payload: Record<string, unknown>) => {
      if (!res.writableEnded) {
        res.write(`data: ${JSON.stringify(payload)}\n\n`);
      }
    };

    const activeSnapshot = modelRouter.getSnapshot();

    const resolvedMeta = {
      provider:
        requestedMode === 'cloud'
          ? 'nexus-cloud'
          : requestedMode === 'local'
            ? 'ollama-local'
            : activeSnapshot.activeProvider,
      mode: requestedMode ?? activeSnapshot.mode,
      model:
        requestedModel ??
        modelRouter.getActiveModel(requestedMode),
    };

    try {
      await modelRouter.streamChat({
        messages,
        division,
        mode: requestedMode,
        model: requestedModel,
        context: body?.context,
        signal: abortController.signal,

        onChunk: (chunk) => {
          startSseIfNeeded(resolvedMeta);

          if (chunk.text) {
            writeEvent({ text: chunk.text });
          }

          if (chunk.done) {
            writeEvent({ done: true });
          }
        },
      });

      if (!abortController.signal.aborted) {
        startSseIfNeeded(resolvedMeta);

        if (!res.writableEnded) {
          res.end();
        }
      }
    } catch (err) {
      if (abortController.signal.aborted) {
        if (!res.writableEnded) res.end();
        return;
      }

      const nexusErr =
        err instanceof NexusModelError
          ? err
          : new NexusModelError({
              code: 'STREAM_INTERRUPTED',
              httpStatus: 502,
              provider: resolvedMeta.provider as
                | 'ollama-local'
                | 'nexus-cloud',
              message:
                err instanceof Error
                  ? err.message
                  : 'Inference error.',
              diagnostic:
                err instanceof Error
                  ? err.message
                  : 'Inference request failed.',
            });

      if (!sseStarted) {
        res.status(nexusErr.httpStatus).json({
          error: nexusErr.message,
          code: nexusErr.code,
          diagnostic: nexusErr.diagnostic,
          provider: nexusErr.provider,
          model: resolvedMeta.model,
        });
      } else {
        writeEvent({
          error: nexusErr.message,
          code: nexusErr.code,
          diagnostic: nexusErr.diagnostic,
          provider: nexusErr.provider,
        });

        if (!res.writableEnded) {
          res.end();
        }
      }
    }
  });

  // ------------------------------------------------
  // FRONTEND SERVING
  // ------------------------------------------------

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } =
      await import('vite');

    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });

    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');

    app.use(express.static(distPath));

    app.get('/{*splat}', (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  // ------------------------------------------------
  // START KAILU AI
  // ------------------------------------------------

  app.listen(PORT, '0.0.0.0', () => {
    const snap = modelRouter.getSnapshot();

    console.log(
      `KAILU AI server running at http://0.0.0.0:${PORT} (mode=${snap.mode}, provider=${snap.activeProvider}, model=${snap.activeModel || 'unset'})`,
    );
  });
}

startServer().catch((err) => {
  console.error('Failed to start KAILU AI server:', err);
  process.exit(1);
});
