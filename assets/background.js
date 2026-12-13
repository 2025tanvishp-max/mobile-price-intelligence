/* Gnomon background (WebGL2). Shader and engine from the supplied Gnomon prompt,
   wrapped so that Streamlit reruns never create a second copy. Purely decorative. */
(() => {
  if (document.getElementById('gnomon')) return;
  const canvas = document.createElement('canvas');
  canvas.id = 'gnomon';
  canvas.setAttribute('aria-hidden', 'true');
  document.body.prepend(canvas);

  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false });
  if (!gl) return;  // the CSS gradient on #gnomon stays as a still fallback

  const CONFIG = {
    bgColor: '#000000', colorA: '#1a0400', colorB: '#5c0f00', colorC: '#b02a10', colorD: '#ff4d2e',
    scale: 1, speed: 0.33, angle: 3.93, sweep: 0.1, drift: 0.2, sourceFar: 1, sourceSoft: 0.34,
    sourceStretch: 4.6, ring: 0, keyAmt: 1.4, floorAmt: 0.015, radiusA: 0.3, radiusB: 0.24, spread: 0.4,
    contact: 0.06, decay: 0.5, shadowAmt: 0.45, grain: 0.05, grainAnim: 0, dither: 1.2, vignette: 0.3,
    edgeCrush: 0.72, pointerRadius: 0.2, pointerShadow: 0.55, glow: 0.2, parallax: 0.005, maxDpr: 1
  };

  const VERT = `#version 300 es
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;
  const FRAG = `#version 300 es
precision highp float;
out vec4 fragColor;

uniform vec2  iResolution;
uniform float iTime;
uniform vec2  iMouse;          // the head of the pointer chain, in the same space as uv
uniform float uScale;          // zoom of the whole picture — uv and the pointer together
uniform vec2  iLag;            // one follower behind it
uniform vec2  iTail;           // and one behind that — about a second of history, no arrays
uniform float iEnergy;         // how disturbed the scene is: charges fast, releases over ~2 s
uniform float iIntro;          // 0 to 1 once the pointer is first seen, so nothing pops in

uniform vec3  uBgColor, uColorA, uColorB, uColorC, uColorD;
uniform float uSpeed, uAngle, uSweep, uDrift;
uniform float uSourceFar, uSourceSoft, uKeyAmt, uFloorAmt;
uniform float uSourceStretch;  // the SHAPE of the source: 1 a round pool, >1 a beam down the light axis
uniform float uRing;           // pushes the falloff off centre — the same term draws a halo, not a blob
uniform float uRadiusA, uRadiusB, uSpread, uContact, uDecay, uShadowAmt;
uniform float uGrain, uDither, uVignette, uEdgeCrush;
uniform float uPointerRadius, uPointerShadow, uGlow, uParallax;

float hash1(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// four overlapping stops — never butt-jointed, or the ramp shows a crease
vec3 ramp4(float t) {
  vec3 c = mix(uColorA, uColorB, smoothstep(0.00, 0.38, t));
  c = mix(c, uColorC, smoothstep(0.34, 0.74, t));
  c = mix(c, uColorD, smoothstep(0.70, 1.00, t));
  return c;
}

float triDither(vec2 fc) { return (hash1(fc) + hash1(fc + 17.0) - 1.0) / 255.0; }

/* one occluder's shadow. Two lines carry it: the width grows with the distance down-light, and
   the depth is scaled by r/w so the same missing light is only ever spread thinner, never
   invented. Take that second factor out and these read as painted grey ellipses. */
float shade(vec2 p, vec2 c, float r, vec2 dir, vec2 nrm) {
  float along  = dot(p - c, dir);
  float across = dot(p - c, nrm);
  float w = max(1e-3, r + uSpread * max(0.0, along));
  float pen = exp(-(across * across) / (w * w));
  float start = smoothstep(-uContact, uContact, along);     // the contact point stays tight
  float far = exp(-max(0.0, along) * uDecay);
  return pen * start * far * (r / w);
}


// ---- house grain. ONE look across the collection: an integer hash (no sin() streaks),
// triangular so it reads as film rather than static, weighted into the midtones so it
// never crusts a black or a white. Static by default; uGrainAnim re-seeds it 24×/s.
uniform float uGrainAnim;
float houseGrain(vec2 fc) {
  uvec2 q = uvec2(fc) * uvec2(1597334677u, 3812015801u)
          + uint(floor(iTime * 24.0 * uGrainAnim)) * 2654435769u;
  uint n = q.x ^ q.y; n = n * 1664525u + 1013904223u; n ^= n >> 16u; n *= 2246822519u; n ^= n >> 13u;
  float a = float(n & 0xffffu) / 65535.0;
  n *= 3266489917u; n ^= n >> 16u;
  float b = float(n & 0xffffu) / 65535.0;
  return a + b - 1.0;
}
void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * iResolution) / iResolution.y;
  uv *= uScale;                             // scale: zoom of the whole picture
  vec2 iM = iMouse * uScale;                // the pointer, in the same zoomed space
  float t = iTime * uSpeed;

  vec2 p  = uv - iM * uParallax;
  vec2 ml = iLag - iM * uParallax;

  float a = uAngle + sin(t * 0.13) * uSweep;
  vec2 dir = vec2(cos(a), sin(a));          // the way the light travels
  vec2 nrm = vec2(-dir.y, dir.x);

  /* the source itself, placed off-frame up-light. The brightness gradient across the floor and
     the direction every shadow points are then the SAME vector, which is what an eye checks. */
  vec2 src = -dir * uSourceFar;
  vec2 ds = p - src;
  /* the source has a shape as well as a place. uSourceStretch stretches it ALONG the light axis,
     which turns the round pool into a beam without moving where the light comes from; uRing moves
     the falloff off the centre, so the same one term draws a halo instead of a blob. Both are
     identity — at stretch 1, ring 0 the two lines below are exp(-|ds|²/soft²) exactly as before. */
  float sd = length(vec2(dot(ds, dir) / max(0.05, uSourceStretch), dot(ds, nrm))) - uRing;
  float key = uKeyAmt * exp(-(sd * sd) / max(1e-4, uSourceSoft * uSourceSoft));
  float lit = key + uFloorAmt;

  vec2 ca = vec2(sin(t * 0.19) * 0.5, cos(t * 0.23) * 0.34) + vec2(-0.3, 0.15) * uDrift;
  vec2 cb = vec2(cos(t * 0.27 + 2.4) * 0.45, sin(t * 0.17 + 1.2) * 0.4) + vec2(0.4, -0.2) * uDrift;

  float charge = (0.4 + 0.6 * iEnergy) * iIntro;
  float sh = shade(p, ca, uRadiusA, dir, nrm)
           + shade(p, cb, uRadiusB, dir, nrm)
           + shade(p, ml, uPointerRadius, dir, nrm) * uPointerShadow * iIntro;

  lit *= 1.0 - uShadowAmt * clamp(sh, 0.0, 1.0);

  // and a little light carried by the hand itself, so the dark side still pays to visit
  vec2 dm = p - ml;
  lit += exp(-dot(dm, dm) / max(1e-4, uPointerRadius * uPointerRadius * 6.0)) * uGlow * charge;

  vec3 col = ramp4(clamp(lit, 0.0, 1.0));
  col = mix(col, uBgColor, 0.16 * dot(uv, uv));                  // the far floor cools to the ground

  /* the FRAME's edge, not the picture's. vignette is radial and rides the scaled uv, so it leaves
     the long sides of a wide window almost untouched; this one is measured in the window itself
     and lands equally on all four, which is what "crushed corners" actually asks for. */
  { vec2 q = abs(gl_FragCoord.xy / iResolution * 2.0 - 1.0);
    col *= 1.0 - uEdgeCrush * smoothstep(0.35, 1.0, max(q.x, q.y)); }

  col *= 1.0 - uVignette * dot(uv, uv);
  { float hgL = clamp(dot(col, vec3(0.299, 0.587, 0.114)), 0.0, 1.0);
    col += houseGrain(gl_FragCoord.xy) * uGrain * mix(1.0, 4.0 * hgL * (1.0 - hgL), 0.6); }
  col += triDither(gl_FragCoord.xy) * uDither;

  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    return sh;
  };
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl.VERTEX_SHADER, VERT));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.bindVertexArray(gl.createVertexArray());

  const loc = n => gl.getUniformLocation(program, n);
  const L = { res: loc('iResolution'), time: loc('iTime'), intro: loc('iIntro'), energy: loc('iEnergy'),
              mouse: loc('iMouse'), lag: loc('iLag'), tail: loc('iTail') };
  for (const [k, v] of Object.entries(CONFIG)) {
    if (k === 'maxDpr') continue;
    const u = loc('u' + k[0].toUpperCase() + k.slice(1));
    if (typeof v === 'string') gl.uniform3f(u, ...[1, 3, 5].map(i => parseInt(v.slice(i, i + 2), 16) / 255));
    else gl.uniform1f(u, v);
  }

  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const P = { tx: 0, ty: 0, hx: 0, hy: 0, mx: 0, my: 0, sx: 0, sy: 0, e: 0 };
  let seeded = false, prevT = performance.now(), clock = 0, intro = 0;

  const draw = () => {
    gl.uniform1f(L.time, clock);
    gl.uniform1f(L.intro, intro);
    gl.uniform1f(L.energy, P.e);
    gl.uniform2f(L.mouse, P.hx, P.hy);
    gl.uniform2f(L.lag, P.mx, P.my);
    gl.uniform2f(L.tail, P.sx, P.sy);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  const resize = () => {
    const dpr = Math.min(devicePixelRatio || 1, CONFIG.maxDpr);
    canvas.width = Math.max(1, Math.round(innerWidth * dpr));
    canvas.height = Math.max(1, Math.round(innerHeight * dpr));
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(L.res, canvas.width, canvas.height);
    draw();
  };
  addEventListener('resize', () => requestAnimationFrame(resize), { passive: true });
  resize();
  if (still) return;  // reduced motion: one still frame

  const aim = e => {
    P.tx = (e.clientX / innerWidth - 0.5) * (innerWidth / innerHeight);
    P.ty = 0.5 - e.clientY / innerHeight;
    if (!seeded) { seeded = true; P.hx = P.mx = P.sx = P.tx; P.hy = P.my = P.sy = P.ty; }
  };
  addEventListener('pointermove', aim, { passive: true });
  addEventListener('pointerdown', aim, { passive: true });

  const frame = now => {
    requestAnimationFrame(frame);
    const raw = now - prevT;
    prevT = now;
    if (document.hidden) return;
    const dt = raw > 50 ? 0.05 : raw < 4.167 ? 0.004167 : raw * 0.001;
    clock += dt;
    const kh = 1 - Math.exp(-5.6 * dt), km = 1 - Math.exp(-2.4 * dt), ks = 1 - Math.exp(-1.15 * dt);
    P.hx += (P.tx - P.hx) * kh; P.hy += (P.ty - P.hy) * kh;
    P.mx += (P.hx - P.mx) * km; P.my += (P.hy - P.my) * km;
    P.sx += (P.mx - P.sx) * ks; P.sy += (P.my - P.sy) * ks;
    const want = Math.min(Math.hypot(P.hx - P.sx, P.hy - P.sy) * 5.5, 1);
    P.e += (want - P.e) * (1 - Math.exp(-(want > P.e ? 4.5 : 0.42) * dt));
    intro += ((seeded ? 1 : 0) - intro) * (1 - Math.exp(-3.0 * dt));
    draw();
  };
  requestAnimationFrame(frame);
})();
