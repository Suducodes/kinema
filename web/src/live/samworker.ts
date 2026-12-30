/**
 * Talks to the local tracker off the page's main thread, which is busy drawing: there, every step of a request waits ~50 ms for its turn.
 * Always works on the newest camera frame and starts on it the moment the last answer is in.
 */
/** `path`: which model. `part` of the picture to send (x, y, width, height), made smaller by `scale`. */
export interface Shot { t: number; path: string; part: number[]; scale: number; box: number[]; image: VideoFrame }
/** `data`: see POST /track and /follow in studio/live_server.py. */
export interface Answer { t: number; ms: number; data: ArrayBuffer }
const post = (m: Answer | { error: string; offline: boolean }, move: Transferable[] = []) => (self as unknown as Worker).postMessage(m, move);
let server = '', waiting: Shot | null = null, busy = false, canvas: OffscreenCanvas | null = null;

self.onmessage = (e: MessageEvent<Shot | { server: string }>) => {
  if ('server' in e.data) { ({ server } = e.data); return; }
  waiting?.image.close();
  waiting = e.data;
  if (!busy) void run();
};

async function run() {
  busy = true;
  while (waiting) {
    const { t, path, part: [x, y, w, h], scale, box, image } = waiting; waiting = null;
    try {
      const cw = Math.round(w * scale), ch = Math.round(h * scale), cut = [x, y, ch / h, image.displayWidth, image.displayHeight];
      if (canvas?.width !== cw || canvas.height !== ch) canvas = new OffscreenCanvas(cw, ch);
      const g = canvas.getContext('2d', { willReadFrequently: true })!;
      g.imageSmoothingQuality = 'medium'; g.drawImage(image, x, y, w, h, 0, 0, cw, ch);
      image.close();
      const jpg = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.85 });
      const res = await fetch(`${server}${path}cut=${cut.join(',')}&box=${box.map((x) => x.toFixed(1)).join(',')}`, { method: 'POST', body: jpg, headers: { 'Content-Type': 'image/jpeg' } });
      if (!res.ok) throw new Error(await res.text() || `tracker answered ${res.status}`);
      const data = await res.arrayBuffer();
      post({ t, ms: Number(res.headers.get('X-Ms')), data }, [data]);
    } catch (err) {
      post({ error: (err as Error).message, offline: err instanceof TypeError });
      await new Promise((r) => setTimeout(r, 1000));
    }
  }
  busy = false;
}
