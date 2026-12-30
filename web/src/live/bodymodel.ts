import type { Answer, Shot } from './samworker';

/**
 * The 3D body models of the local tracker (studio/live_server.py), for the Motion Twin: InstantHMR on every camera picture, corrected by
 * SAM 3D Body a few times a second. Only on this computer, and only while that program runs; otherwise the twin follows MediaPipe.
 */
const SERVER = 'http://localhost:8799';
const REST = 350;       // least ms between SAM's corrections, so it leaves room for the small model
const SILENT = 4000;    // ms without an answer after which the tracker counts as gone

/** Send the person's part of a picture to one of the models: a square around the box, no finer than the model needs. */
export function send(to: Worker, path: string, most: number, t: number, image: VideoFrame, box: number[], W: number, H: number) {
  const side = 1.3 * Math.max(box[2] - box[0], box[3] - box[1]), mx = (box[0] + box[2]) / 2, my = (box[1] + box[3]) / 2;
  const x = Math.floor(Math.max(mx - side / 2, 0)), y = Math.floor(Math.max(my - side / 2, 0)), w = Math.ceil(Math.min(mx + side / 2, W)) - x, h = Math.ceil(Math.min(my + side / 2, H)) - y;
  const s: Shot = { t, path, part: [x, y, w, h], scale: Math.min(1, most / side), box, image };
  to.postMessage(s, [image]);
}
export function boxOf(xs: number[], ys: number[], margin: number, W: number, H: number) {
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), pad = margin * Math.max(x1 - x0, y1 - y0);
  const box = [Math.max(x0 - pad, 0), Math.max(y0 - pad, 0), Math.min(x1 + pad, W), Math.min(y1 + pad, H)];
  return box[2] - box[0] > 20 && box[3] - box[1] > 20 ? box : null;
}

/** MediaPipe's 33 landmarks as the body model sees them: metres around the hips (x right, y up, z to the camera), and picture pixels. */
export interface Joints { t: number; world: Float32Array; px: Float32Array }

export class BodyModel {
  ready = false;
  private quick: Worker[] = []; private sam: Worker | null = null; private turn = 0;
  private samSent = 0; private samAt = 0; private heard = 0; private offered = 0; private newest: Joints | null = null; private last = 0;

  /** Is the tracker running? Starts measuring a new person. Asks nothing on the public site. */
  async connect() {
    this.ready = false;
    if (!['localhost', '127.0.0.1'].includes(location.hostname)) return;
    try { this.ready = (await fetch(`${SERVER}/reset`, { method: 'POST', signal: AbortSignal.timeout(3000) })).ok; } catch { return; }
    if (!this.sam) {
      const line = (on: (a: Answer) => void) => {
        const w = new Worker(new URL('./samworker.ts', import.meta.url), { type: 'module' });
        w.postMessage({ server: SERVER });
        w.onmessage = (e: MessageEvent<Answer | { error: string; offline: boolean }>) => { if ('error' in e.data) { console.warn('body tracker:', e.data.error); if (e.data.offline) this.ready = false; } else on(e.data); };
        return w;
      };
      this.quick = [0, 1].map(() => line((a) => {      // two lines, taking turns: while one picture is measured the next is on its way
        this.heard = performance.now();
        if (a.t > this.last) { this.last = a.t; this.newest = { t: a.t, world: new Float32Array(a.data, 4, 99), px: new Float32Array(a.data, 400, 66) }; }
      }));
      this.sam = line((a) => { this.samAt = a.t; });
    }
    this.offered = this.samSent = this.samAt = 0; this.newest = null;
  }

  /** Offer a camera picture taken at t (ms) with the person in `box` (px). */
  offer(video: HTMLVideoElement, t: number, box: number[]) {
    const now = performance.now(), W = video.videoWidth, H = video.videoHeight;
    if (now - this.offered > 1000) this.heard = now;      // after a pause (nobody there, or MediaPipe was asked for) the silence is not the tracker's
    this.offered = now;
    if (now - this.heard > SILENT) { console.warn('body tracker: no answer'); this.ready = false; return; }
    const frame = new VideoFrame(video, { timestamp: 1000 * t });
    if (this.samAt >= this.samSent ? t - this.samSent > REST : t - this.samSent > 2000) { send(this.sam!, '/track?live=1&bare=1&', 640, t, frame.clone(), box, W, H); this.samSent = t; }
    send(this.quick[this.turn++ % 2], '/joints?', 448, t, frame, box, W, H);
  }
  /** The newest answer, once. */
  take() { const j = this.newest; this.newest = null; return j; }
}
