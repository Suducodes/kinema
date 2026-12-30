import * as THREE from 'three';
import { FilesetResolver, HandLandmarker, PoseLandmarker, type MPMask } from '@mediapipe/tasks-vision';
import { BodyModel, boxOf } from './bodymodel';
import { landmarkFilter } from './filters';
import type { Frame, Side } from './body';

/**
 * Camera -> landmarks with MediaPipe Pose Landmarker (runs on this device; no video leaves it), or, when the local tracker program
 * runs, from its 3D body models (bodymodel.ts); MediaPipe then only finds the person and the hands.
 * What follows is about MediaPipe's landmarks.
 * World landmarks come out in metres around the hips with x right, y down, z away from the camera;
 * a 180 degree turn about x gives our frame (x right, y up, z toward the camera), a proper rotation,
 * so left stays left. Each coordinate gets a One Euro filter, smoothed harder the less the model can
 * see the point. Legs out of view settle into a relaxed standing pose instead of following the
 * model's guesses, so a camera that only sees the upper body gives a calm twin.
 */
export interface Tracked {
  /** Which tracker measured this body. */
  by: 'MediaPipe' | 'body model';
  frame: Frame; image: { x: number; y: number; v: number }[]; quality: number;
  /** How well the feet are seen (0-1): below ~0.5 the person should step back. */
  feet: number;
  /** Where the person is in the image (0-255, row by row from the top), while `setMasks` is on. */
  mask: { data: Uint8Array<ArrayBuffer>; w: number; h: number } | null;
  /** Tracked hands in the image (for the overlay). */
  handImage: Partial<Record<Side, { x: number; y: number }[]>>;
}
/** Google's published hand model, fetched once by the browser (only the model comes from the network). */
const HAND_MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
export type Facing = 'user' | 'environment';

const GLANCE = 1000;      // body model: ms between MediaPipe's looks: is the person there, and how well are they seen
const MISSES = 10;        // body model: looks in a row without a person before MediaPipe is believed: it blinks on fast moves
const UP = new THREE.Vector3(0, 1, 0);
const smooth = (e0: number, e1: number, x: number) => { const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1); return t * t * (3 - 2 * t); };

export class Tracker {
  private landmarker: PoseLandmarker | null = null;
  private files: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>> | null = null;
  private hand: HandLandmarker | null = null;
  private handLoading: Promise<void> | null = null;
  private handF: Record<Side, ReturnType<typeof landmarkFilter>[]> = {
    R: Array.from({ length: 63 }, () => landmarkFilter(20, 0)), L: Array.from({ length: 63 }, () => landmarkFilter(20, 0)) };
  private handSeen: Record<Side, { pts: THREE.Vector3[]; img: { x: number; y: number }[]; t: number } | null> = { R: null, L: null };
  /** Track the hands too (fingers, forearm rotation, wrist): a second model, so it costs some frame rate. */
  handsOn = false;
  private stream: MediaStream | null = null;
  private filters = Array.from({ length: 99 }, (_, k) => landmarkFilter(Math.floor(k / 3), k % 3));
  private last = Array.from({ length: 33 }, () => new THREE.Vector3());
  private readonly raw = Array.from({ length: 33 }, () => new THREE.Vector3());
  private lastVideoTime = -1;
  /** Image calibration for jumps: hip height in the image while standing, and image body height. */
  private hipY0: number | null = null;
  private heelY0 = 0;
  private bodyImg = 0;
  userHeight = 1.72;
  facing: Facing = 'user';
  readonly model = new BodyModel();
  /** Follow MediaPipe even when the body model is there. */
  basic = false;
  private look = { t: -1e9, missed: 0, box: null as number[] | null, vis: [] as number[] };
  private handLog: { t: number; hands: Partial<Record<Side, THREE.Vector3[]>>; img: Tracked['handImage'] }[] = [];

  async init(base: string, onStatus: (s: string) => void) {
    if (this.landmarker) return;
    onStatus('Loading the pose model');
    const files = this.files = await FilesetResolver.forVisionTasks(`${base}mediapipe/wasm`);
    const make = (delegate: 'GPU' | 'CPU') => PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: `${base}models/pose_landmarker_full.task`, delegate },
      runningMode: 'VIDEO', numPoses: 1,
      minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    try { this.landmarker = await make('GPU'); } catch { this.landmarker = await make('CPU'); }
  }

  /** Load the hand model on first use (resolves when ready; failure turns hand tracking off). */
  loadHands(): Promise<void> {
    if (this.hand || !this.files) return Promise.resolve();
    this.handLoading ??= (async () => {
      const make = (delegate: 'GPU' | 'CPU') => HandLandmarker.createFromOptions(this.files!, {
        baseOptions: { modelAssetPath: HAND_MODEL, delegate }, runningMode: 'VIDEO', numHands: 2,
        minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
      });
      try { this.hand = await make('GPU'); } catch { this.hand = await make('CPU'); }
    })().catch((e) => { this.handsOn = false; this.handLoading = null; throw e; });
    return this.handLoading;
  }

  /** Open a camera. 640x480 is plenty (the model resizes its input) and keeps webcams at 30 fps. */
  async start(video: HTMLVideoElement, facing: Facing = this.facing, w = 640, h = 480) {
    this.stop();
    this.facing = facing;
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facing }, width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: 30 } }, audio: false,
    });
    video.srcObject = this.stream;
    video.muted = true; video.playsInline = true;
    await video.play();
    this.reset();
  }

  private masksOn = false;
  /** Also cut the person out of the image (the X-ray mirror needs it; it costs some frame rate). */
  setMasks(on: boolean) {
    if (on === this.masksOn || !this.landmarker) return;
    this.masksOn = on;
    this.landmarker.setOptions({ outputSegmentationMasks: on }).catch((e) => { this.masksOn = false; console.error(e); });
  }

  stop() { this.stream?.getTracks().forEach((t) => t.stop()); this.stream = null; }

  get running() { return !!this.stream; }

  /** Number of cameras (known after permission is granted). */
  async cameraCount() {
    try { return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput').length; } catch { return 1; }
  }

  reset() { this.filters.forEach((f) => f.reset()); this.last.forEach((p) => p.set(0, 0, 0)); this.lastVideoTime = -1; this.hipY0 = null; this.look = { t: -1e9, missed: 0, box: null, vis: [] }; this.handLog = []; }

  /** Remember the standing posture in the image (for measuring jump height). */
  calibrateImage(image: { x: number; y: number }[]) {
    const hip = (image[23].y + image[24].y) / 2;
    const heel = (image[29].y + image[30].y) / 2;
    this.hipY0 = hip; this.heelY0 = heel;
    this.bodyImg = Math.max(heel - image[0].y, 0.05);
  }

  /** Track the newest video frame (undefined when it was already seen, null when nobody is in view). `grab`: copies the new
   * frame and returns the copy to track, so the caller can draw exactly the image the landmarks belong to. */
  detect(video: HTMLVideoElement, tMs: number, grab?: () => HTMLCanvasElement): Tracked | null | undefined {
    if (this.landmarker && this.model.ready && !this.basic) return this.detectBody(video, tMs);
    if (!this.landmarker || video.readyState < 2 || video.currentTime === this.lastVideoTime) return undefined;
    this.lastVideoTime = video.currentTime;
    const res = this.landmarker.detectForVideo(grab ? grab() : video, tMs);
    const mask = this.readMask(res.segmentationMasks);
    const wl = res.worldLandmarks?.[0], il = res.landmarks?.[0];
    if (!wl || !il) return null;
    const t = tMs / 1000, raw = this.raw;
    const vis = il.map((p) => Math.min(p.visibility ?? 1, 1));
    for (let i = 0; i < 33; i++) raw[i].set(wl[i].x, -wl[i].y, -wl[i].z);

    this.settleLegs(vis);
    const world: THREE.Vector3[] = [];
    for (let i = 0; i < 33; i++) {
      const v = vis[i], leg = i >= 25;
      if (!leg && v < 0.25 && this.last[i].lengthSq() > 0) { world.push(this.last[i].clone()); continue; }
      const cut = 0.35 + 0.65 * v;   // a poorly seen point is smoothed harder
      const p = new THREE.Vector3(
        this.filters[i * 3].filter(raw[i].x, t, cut),
        this.filters[i * 3 + 1].filter(raw[i].y, t, cut),
        this.filters[i * 3 + 2].filter(raw[i].z, t, cut));
      this.last[i].copy(p);
      world.push(p);
    }
    const image = il.map((p) => ({ x: p.x, y: p.y, v: p.visibility ?? 1 }));
    const hands = this.trackHands(video, tMs, t, image);
    return this.tracked('MediaPipe', world, vis, image, t, mask, hands, this.handImages(hands));
  }

  /** Legs the camera cannot see blend toward relaxed standing, built down from what is seen above them. */
  private settleLegs(vis: number[]) {
    const raw = this.raw;
    const hipL = raw[23], hipR = raw[24], lat = hipR.clone().sub(hipL).setY(0).normalize();
    const fwd = new THREE.Vector3().crossVectors(UP, lat), H = this.userHeight;
    const settle = (i: number, from: THREE.Vector3, offset: THREE.Vector3) => raw[i].lerp(from.clone().add(offset), 1 - smooth(0.3, 0.65, vis[i]));
    const down = (d: number) => new THREE.Vector3(0, -d, 0);
    for (const [hip, knee, ank, heel, toe] of [[23, 25, 27, 29, 31], [24, 26, 28, 30, 32]]) {
      settle(knee, raw[hip], down(0.245 * H));
      settle(ank, raw[knee], down(0.246 * H));
      settle(heel, raw[ank], fwd.clone().multiplyScalar(-0.05).add(down(0.045)));
      settle(toe, raw[ank], fwd.clone().multiplyScalar(0.15).add(down(0.06)));
    }
  }

  /** The same from the body model, whose answer comes a moment after the picture; `t` is still the time of the picture. */
  private detectBody(video: HTMLVideoElement, tMs: number): Tracked | null | undefined {
    const W = video.videoWidth, H = video.videoHeight, look = this.look;
    if (video.readyState >= 2 && video.currentTime !== this.lastVideoTime) {
      this.lastVideoTime = video.currentTime;
      if (!look.box || tMs - look.t > GLANCE) {
        const il = this.landmarker!.detectForVideo(video, tMs).landmarks?.[0];
        if (il) Object.assign(look, { t: tMs, missed: 0, box: boxOf(il.map((p) => p.x * W), il.map((p) => p.y * H), 0.1, W, H), vis: il.map((p) => Math.min(p.visibility ?? 1, 1)) });
        else if (++look.missed >= MISSES) look.box = null;
      }
      if (!look.box) return null;
      const near = this.handLog.some((h) => h.hands.R || h.hands.L);   // no hand lately (too far away): only a glance now and then
      if (this.handsOn && this.hand && this.lastImage && (near || tMs - (this.handLog[this.handLog.length - 1]?.t ?? 0) > GLANCE)) {
        const hands = this.trackHands(video, tMs, tMs / 1000, this.lastImage);
        this.handLog.push({ t: tMs, hands, img: this.handImages(hands) });
        if (this.handLog.length > 30) this.handLog.shift();
      }
      this.model.offer(video, tMs, look.box);
    }
    const j = this.model.take();
    if (!j || !look.box) return undefined;
    const image = Array.from({ length: 33 }, (_, i) => {
      const x = j.px[2 * i] / W, y = j.px[2 * i + 1] / H, inside = smooth(-0.03, 0.01, Math.min(x, 1 - x, y, 1 - y)), known = smooth(-0.15, -0.05, Math.min(x, 1 - x, y, 1 - y));
      this.raw[i].fromArray(j.world, 3 * i);
      return { x, y, v: inside * look.vis[i], known };
    });
    this.lastImage = image;
    look.box = boxOf(image.map((p) => p.x * W), image.map((p) => p.y * H), 0.15, W, H) ?? look.box;   // between MediaPipe's looks, the last body shows where to look
    this.settleLegs(image.map((p) => p.known));   // the model places hidden feet well, and those just outside the picture, but not whole legs
    const h = this.handsOn ? this.handLog.find((x) => x.t === j.t) : undefined;
    return this.tracked('body model', this.raw.map((p) => p.clone()), image.map((p) => p.v), image, j.t / 1000, null, h?.hands ?? {}, h?.img ?? {});
  }
  private lastImage: Tracked['image'] | null = null;

  private handImages(hands: Partial<Record<Side, THREE.Vector3[]>>) {
    const out: Tracked['handImage'] = {};
    for (const s of ['R', 'L'] as Side[]) if (hands[s]) out[s] = this.handSeen[s]!.img;
    return out;
  }

  private tracked(by: Tracked['by'], world: THREE.Vector3[], vis: number[], image: Tracked['image'], t: number, mask: Tracked['mask'],
    hands: Partial<Record<Side, THREE.Vector3[]>>, handImage: Tracked['handImage']): Tracked {
    let lift: number | null = null;
    if (this.hipY0 !== null) {
      const hip = (image[23].y + image[24].y) / 2;
      const heel = (image[29].y + image[30].y) / 2;   // in a jump the feet rise too; walking to the camera, only the hips do
      lift = (Math.min(this.hipY0 - hip, this.heelY0 - heel) / this.bodyImg) * this.userHeight * 0.93;
    }
    const key = [11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
    const quality = key.reduce((a, i) => a + vis[i], 0) / key.length;
    const feet = [27, 28, 29, 30].reduce((a, i) => a + vis[i], 0) / 4;
    return { by, frame: { world, visibility: vis, lift, t, hands, joints: by === 'body model' }, image, mask, quality, feet, handImage };
  }

  private maskData = new Uint8Array(0);
  /** The first person's mask at half size (the model makes it at 256 px, so nothing is lost). */
  private readMask(masks?: MPMask[]): Tracked['mask'] {
    if (!masks?.length) return null;
    const m = masks[0], src = m.getAsFloat32Array(), w = m.width >> 1, h = m.height >> 1, W = m.width;
    if (this.maskData.length !== w * h) this.maskData = new Uint8Array(w * h);
    for (let y = 0, o = 0; y < h; y++) for (let x = 0; x < w; x++, o++) this.maskData[o] = src[2 * y * W + 2 * x] * 255;
    masks.forEach((x) => x.close());
    return { data: this.maskData as Uint8Array<ArrayBuffer>, w, h };
  }

  /** Hands: each detected hand goes to the body side whose pose wrist is nearest in the image. */
  private trackHands(video: HTMLVideoElement, tMs: number, t: number, pose: { x: number; y: number; v: number }[]) {
    const out: Partial<Record<Side, THREE.Vector3[]>> = {};
    if (!this.handsOn || !this.hand) return out;
    const res = this.hand.detectForVideo(video, tMs);
    const taken = new Set<Side>();
    res.landmarks.forEach((img, k) => {
      const d = (i: number) => Math.hypot(img[0].x - pose[i].x, img[0].y - pose[i].y);
      let side: Side = d(16) < d(15) ? 'R' : 'L';
      if (taken.has(side)) side = side === 'R' ? 'L' : 'R';
      if (Math.min(d(15), d(16)) > 0.2 || taken.has(side)) return;
      taken.add(side);
      const wl = res.worldLandmarks[k], f = this.handF[side];
      const prev = this.handSeen[side];
      if (!prev || t - prev.t > 0.5) f.forEach((x) => x.reset());
      const pts = wl.map((p, i) => new THREE.Vector3(f[i * 3].filter(p.x, t), f[i * 3 + 1].filter(-p.y, t), f[i * 3 + 2].filter(-p.z, t)));
      this.handSeen[side] = { pts, img: img.map((p) => ({ x: p.x, y: p.y })), t };
    });
    // a hand missed for a moment keeps its last shape; after 0.4 s the fingers return to rest
    for (const s of ['R', 'L'] as Side[]) { const h = this.handSeen[s]; if (h && t - h.t < 0.4) out[s] = h.pts; }
    return out;
  }
}
