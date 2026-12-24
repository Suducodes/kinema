import * as THREE from 'three';

/**
 * The X-ray mirror's glass skin: the camera frame drawn twice around the anatomy. Behind it, the person's outline is a dark
 * interior; in front, everything outside the outline is the plain frame again (so no muscle spills past the body) and inside
 * it a faint veil of the person's own skin and clothes with a lit edge.
 */
const FRAG = /* glsl */`
  uniform sampler2D uFrame; uniform sampler2D uMask; uniform float uPerson; uniform vec2 uPx; varying vec2 vUv;
  float mask(vec2 p) { return uPerson * smoothstep(0.35, 0.65, texture2D(uMask, vec2(p.x, 1.0 - p.y)).r); }
  void main() {
    vec3 c = texture2D(uFrame, vUv).rgb;
    float m = mask(vUv), lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    vec3 room = c * mix(1.0, 0.45, uPerson);
    #ifdef FRONT
      float near = 0.0;   // how much of the neighbourhood is outside: the glass is thickest at the outline
      for (int i = 0; i < 12; i++) { float a = float(i) * 0.5236; near += mask(vUv + uPx * (i % 2 == 0 ? 9.0 : 4.5) * vec2(cos(a), sin(a))); }
      float rim = m * (1.0 - near / 12.0);
      vec3 veil = mix(c, vec3(lum), 0.4);
      float a = 0.16 + 0.5 * smoothstep(0.0, 0.6, rim);
      vec3 inside = veil * a + vec3(0.45, 0.8, 1.0) * 0.75 * smoothstep(0.05, 0.6, rim);
      gl_FragColor = vec4(mix(room, inside, m), mix(1.0, a, m));   // premultiplied
    #else
      gl_FragColor = vec4(mix(room, vec3(0.012, 0.02, 0.03) + lum * vec3(0.05, 0.075, 0.1), m), 1.0);
    #endif
    #include <colorspace_fragment>
  }`;

export class GlassSkin {
  readonly group = new THREE.Group();
  private readonly canvas = document.createElement('canvas');
  private readonly ctx = this.canvas.getContext('2d')!;
  private readonly frame = new THREE.CanvasTexture(this.canvas);
  private mask = new THREE.DataTexture(new Uint8Array(1), 1, 1, THREE.RedFormat);
  private readonly u = { uFrame: { value: this.frame }, uMask: { value: this.mask }, uPerson: { value: 0 }, uPx: { value: new THREE.Vector2() } };
  private readonly geo = new THREE.PlaneGeometry(1, 1);
  private readonly planes: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>[];

  constructor() {
    this.frame.colorSpace = THREE.SRGBColorSpace; this.frame.generateMipmaps = false; this.frame.minFilter = THREE.LinearFilter;
    this.planes = [false, true].map((front) => {
      const m = new THREE.Mesh(this.geo, new THREE.ShaderMaterial({
        uniforms: this.u, defines: front ? { FRONT: '' } : {}, fragmentShader: FRAG, depthWrite: false, depthTest: false, transparent: front, premultipliedAlpha: true,
        blending: front ? THREE.NormalBlending : THREE.NoBlending,
        vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      }));
      m.renderOrder = front ? 5 : -10; m.position.z = front ? 4 : -4; m.frustumCulled = false;
      this.group.add(m);
      return m;
    });
  }

  grab(video: HTMLVideoElement) {
    const w = video.videoWidth, h = video.videoHeight;
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; this.frame.dispose(); this.u.uPx.value.set(1 / w, 1 / h); }
    this.ctx.drawImage(video, 0, 0);
    this.frame.needsUpdate = true;
    return this.canvas;
  }

  setMask(m: { data: Uint8Array<ArrayBuffer>; w: number; h: number } | null) {
    this.u.uPerson.value = m ? 1 : 0;
    if (!m) return;
    if (this.mask.image.width !== m.w || this.mask.image.height !== m.h || this.mask.image.data !== m.data) {
      this.mask.dispose();
      this.mask = new THREE.DataTexture(m.data, m.w, m.h, THREE.RedFormat);
      this.mask.minFilter = this.mask.magFilter = THREE.LinearFilter; this.mask.unpackAlignment = 1;
      this.u.uMask.value = this.mask;
    }
    this.mask.needsUpdate = true;
  }

  /** Lay the frame out over this rectangle of the twin's plane (m). */
  place(x0: number, x1: number, y0: number, y1: number) {
    for (const m of this.planes) { m.position.x = (x0 + x1) / 2; m.position.y = (y0 + y1) / 2; m.scale.set(x1 - x0, y1 - y0, 1); }
  }

  dispose() { this.frame.dispose(); this.mask.dispose(); this.geo.dispose(); for (const m of this.planes) m.material.dispose(); }
}
