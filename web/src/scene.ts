// The top-down pitch, drawn with three.js through an orthographic camera looking straight
// down (x to the right, y up, metres from the centre spot), so Phase 1 can swap in a 3D
// eye-view camera. Players are discs in their team's colour with their shirt number,
// officials dark diamonds, the ball a white disc that grows with height. A and B wear
// rings and trails; a cross marks their midpoint at t0.
import * as THREE from "three";

import type { Draft } from "./label";
import { ballAt, contactPoint, frameIndex, isOfficial, positionAt, type Point } from "./replay";
import type { IncidentView, Person } from "./types";

const COLOUR = {
  background: 0x1d3b27,
  pitch: 0x2e6b3f,
  lines: 0xe6efe6,
  left: 0x3b82f6,
  right: 0xf97316,
  leftKeeper: 0x1e3a8a,
  rightKeeper: 0x9a3412,
  official: 0x111111,
  officialRing: 0xfacc15,
  a: 0xfde047,
  b: 0x22d3ee,
  hover: 0xffffff,
  ball: 0xffffff,
  ballDead: 0x9ca3af,
  contact: 0xf472b6,
};

// Standard pitch markings (Laws of the Game), for drawing only.
const MARKINGS = {
  centreCircleM: 9.15,
  penaltyAreaDepthM: 16.5,
  penaltyAreaWidthM: 40.32,
  goalAreaDepthM: 5.5,
  goalAreaWidthM: 18.32,
  penaltySpotM: 11,
  goalWidthM: 7.32,
  goalDepthM: 1.5,
};

const BODY_DRAWN_M = 0.45; // drawn larger than the engine's 0.30 m body, to be seen and clicked
const BALL_DRAWN_M = 0.25;
const INCIDENT_HALF_HEIGHT_M = 12; // the incident view shows about 24 m top to bottom
const MIN_HALF_HEIGHT_M = 3;

// Layers, nearest the camera last.
const Z = { pitch: 0, lines: 0.01, trails: 0.02, rings: 0.03, bodies: 0.04, ball: 0.06, text: 0.1 };

export class PitchScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1000);
  private readonly pitch = new THREE.Group();
  private readonly incident = new THREE.Group(); // replaced for each candidate
  private readonly bodies = new Map<number, THREE.Group>();
  private readonly ball = new THREE.Group();
  private readonly ballDisc: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicMaterial>;
  private readonly ringA = ring(COLOUR.a, 0.62, 0.9);
  private readonly ringB = ring(COLOUR.b, 0.62, 0.9);
  private readonly ringHover = ring(COLOUR.hover, 0.95, 1.08);
  private readonly tagA = textSprite("A", "#fde047", 1.1);
  private readonly tagB = textSprite("B", "#22d3ee", 1.1);
  private readonly cross = contactCross();
  private trails = new THREE.Group();
  private trailKey = "";
  private view: IncidentView | null = null;
  private centre: Point = { x: 0, y: 0 };
  private halfHeightM = INCIDENT_HALF_HEIGHT_M;
  private zoomedOut = false;
  private pitchSize = "";

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.scene.background = new THREE.Color(COLOUR.background);
    this.camera.position.set(0, 0, 100);
    this.ballDisc = new THREE.Mesh(
      new THREE.CircleGeometry(BALL_DRAWN_M, 24),
      new THREE.MeshBasicMaterial({ color: COLOUR.ball }),
    );
    const ballEdge = ring(0x111111, BALL_DRAWN_M, BALL_DRAWN_M + 0.06);
    // The ball draws over everything, shirt numbers included.
    for (const part of [this.ballDisc, ballEdge]) {
      Object.assign(part.material, { transparent: true, depthTest: false });
      part.renderOrder = 20;
    }
    this.ball.add(this.ballDisc, ballEdge);
    this.ball.position.z = Z.ball;
    for (const r of [this.ringA, this.ringB, this.ringHover]) r.position.z = Z.rings;
    this.scene.add(this.pitch, this.incident, this.ball);
    this.scene.add(this.ringA, this.ringB, this.ringHover, this.tagA, this.tagB, this.cross);
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  /** Show a new candidate: everyone in its replay, framed on its contact point at t0. */
  setIncident(view: IncidentView): void {
    this.view = view;
    this.drawPitch(view.pitch_length_m, view.pitch_width_m);
    disposeChildren(this.incident);
    this.bodies.clear();
    for (const person of view.people) {
      const marker = bodyMarker(person);
      this.bodies.set(person.track_id, marker);
      this.incident.add(marker);
    }
    this.trails = new THREE.Group();
    this.incident.add(this.trails);
    this.trailKey = "";
    const t0 = frameIndex(view, view.t0_frame);
    this.centre = contactPoint(view, t0, view.player_a, view.player_b) ?? { x: 0, y: 0 };
    this.zoomedOut = false;
    this.halfHeightM = INCIDENT_HALF_HEIGHT_M;
    this.fit();
  }

  /** Draw replay index `i` with the draft's A, B and t0, and `hover` ringed. */
  update(i: number, draft: Draft, hover: number | null): void {
    const view = this.view;
    if (!view) return;
    for (const person of view.people) {
      const marker = this.bodies.get(person.track_id);
      const at = positionAt(person, i);
      if (!marker) continue;
      marker.visible = at !== null;
      if (at) marker.position.set(at.x, at.y, 0);
    }
    const ball = ballAt(view, i);
    this.ball.visible = ball !== null;
    if (ball) {
      this.ball.position.set(ball.x, ball.y, Z.ball);
      this.ball.scale.setScalar(1 + ball.z / 2.5);
      this.ballDisc.material.color.set(ball.alive ? COLOUR.ball : COLOUR.ballDead);
    }
    const where = (track: number | null): Point | null => {
      if (track === null) return ball;
      const person = view.people.find((p) => p.track_id === track);
      return person ? positionAt(person, i) : null;
    };
    this.pin(this.ringA, this.tagA, where(draft.playerA));
    this.pin(this.ringB, this.tagB, where(draft.playerB));
    this.pin(this.ringHover, null, hover === null ? null : where(hover));
    const contact = contactPoint(view, frameIndex(view, draft.t0Frame), draft.playerA, draft.playerB);
    this.cross.visible = contact !== null;
    if (contact) this.cross.position.set(contact.x, contact.y, Z.text);
    this.drawTrails(view, draft);
    this.renderer.render(this.scene, this.camera);
  }

  /** The pitch point under a screen position. */
  toPitch(clientX: number, clientY: number): Point {
    const rect = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector3(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
      0,
    ).unproject(this.camera);
    return { x: ndc.x, y: ndc.y };
  }

  /** Metres per screen pixel at the current zoom. */
  metresPerPixel(): number {
    return (2 * this.halfHeightM) / Math.max(this.canvas.clientHeight, 1);
  }

  /** Zoom by `factor` (below 1 zooms in), keeping the pitch point under the cursor still. */
  zoomBy(factor: number, clientX: number, clientY: number): void {
    const before = this.toPitch(clientX, clientY);
    this.halfHeightM = Math.min(
      Math.max(this.halfHeightM * factor, MIN_HALF_HEIGHT_M),
      this.fullHalfHeight(),
    );
    this.fit();
    const after = this.toPitch(clientX, clientY);
    this.centre = { x: this.centre.x + before.x - after.x, y: this.centre.y + before.y - after.y };
    this.fit();
  }

  panBy(dxPixels: number, dyPixels: number): void {
    const m = this.metresPerPixel();
    this.centre = { x: this.centre.x - dxPixels * m, y: this.centre.y + dyPixels * m };
    this.fit();
  }

  /** Switch between the incident close-up and the whole pitch. */
  toggleZoom(): void {
    const view = this.view;
    if (!view) return;
    this.zoomedOut = !this.zoomedOut;
    if (this.zoomedOut) {
      this.centre = { x: 0, y: 0 };
      this.halfHeightM = this.fullHalfHeight();
    } else {
      const t0 = frameIndex(view, view.t0_frame);
      this.centre = contactPoint(view, t0, view.player_a, view.player_b) ?? { x: 0, y: 0 };
      this.halfHeightM = INCIDENT_HALF_HEIGHT_M;
    }
    this.fit();
  }

  private fullHalfHeight(): number {
    const view = this.view;
    const length = view?.pitch_length_m ?? 105;
    const width = view?.pitch_width_m ?? 68;
    const aspect = this.canvas.clientWidth / Math.max(this.canvas.clientHeight, 1);
    return Math.max(width / 2 + 3, (length / 2 + 4) / Math.max(aspect, 0.1));
  }

  private resize(): void {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (w === 0 || h === 0) return;
    this.renderer.setSize(w, h, false);
    this.fit();
  }

  private fit(): void {
    const aspect = this.canvas.clientWidth / Math.max(this.canvas.clientHeight, 1);
    const h = this.halfHeightM;
    Object.assign(this.camera, { left: -h * aspect, right: h * aspect, top: h, bottom: -h });
    this.camera.position.set(this.centre.x, this.centre.y, 100);
    this.camera.updateProjectionMatrix();
    this.renderer.render(this.scene, this.camera);
  }

  private pin(marker: THREE.Object3D, tag: THREE.Sprite | null, at: Point | null): void {
    marker.visible = at !== null;
    if (tag) tag.visible = at !== null;
    if (!at) return;
    marker.position.set(at.x, at.y, Z.rings);
    tag?.position.set(at.x + 0.9, at.y + 0.9, Z.text);
  }

  private drawTrails(view: IncidentView, draft: Draft): void {
    const key = `${draft.playerA}:${draft.playerB}`;
    if (key === this.trailKey) return;
    this.trailKey = key;
    disposeChildren(this.trails);
    const person = (track: number) => view.people.find((p) => p.track_id === track);
    const a = person(draft.playerA);
    if (a) this.trails.add(trail(a.x_m, a.y_m, COLOUR.a, 0.7));
    const b = draft.playerB === null ? null : person(draft.playerB);
    if (b) this.trails.add(trail(b.x_m, b.y_m, COLOUR.b, 0.7));
    this.trails.add(trail(view.ball.x_m, view.ball.y_m, COLOUR.ball, 0.45));
  }

  private drawPitch(length: number, width: number): void {
    const size = `${length}x${width}`;
    if (size === this.pitchSize) return;
    this.pitchSize = size;
    disposeChildren(this.pitch);
    const grass = new THREE.Mesh(
      new THREE.PlaneGeometry(length + 8, width + 8),
      new THREE.MeshBasicMaterial({ color: COLOUR.pitch }),
    );
    grass.position.z = Z.pitch;
    this.pitch.add(grass, pitchLines(length, width));
  }
}

function bodyMarker(person: Person): THREE.Group {
  const group = new THREE.Group();
  if (isOfficial(person.role)) {
    const diamond = new THREE.Mesh(
      new THREE.CircleGeometry(BODY_DRAWN_M * 1.25, 4),
      new THREE.MeshBasicMaterial({ color: COLOUR.official }),
    );
    diamond.position.z = Z.bodies;
    const edge = ring(COLOUR.officialRing, BODY_DRAWN_M * 1.25, BODY_DRAWN_M * 1.25 + 0.12, 4);
    edge.position.z = Z.bodies + 0.001;
    const tag = textSprite(person.role === "referee" ? "R" : "AR", "#facc15", 0.8);
    tag.position.set(0, -1.0, Z.text);
    group.add(diamond, edge, tag);
    return group;
  }
  const keeper = person.role === "goalkeeper";
  const colour =
    person.team === "left"
      ? keeper ? COLOUR.leftKeeper : COLOUR.left
      : keeper ? COLOUR.rightKeeper : COLOUR.right;
  const disc = new THREE.Mesh(
    new THREE.CircleGeometry(BODY_DRAWN_M, 28),
    new THREE.MeshBasicMaterial({ color: colour }),
  );
  disc.position.z = Z.bodies;
  group.add(disc);
  if (person.jersey !== null) {
    const shirt = textSprite(String(person.jersey), "#ffffff", 0.6);
    shirt.position.z = Z.text;
    group.add(shirt);
  }
  return group;
}

function ring(colour: number, inner: number, outer: number, segments = 32): THREE.Mesh {
  return new THREE.Mesh(
    new THREE.RingGeometry(inner, outer, segments),
    new THREE.MeshBasicMaterial({ color: colour }),
  );
}

function textSprite(text: string, colour: string, heightM: number): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.font = "bold 48px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 8;
    ctx.strokeStyle = "rgba(0,0,0,0.75)";
    ctx.strokeText(text, 64, 34);
    ctx.fillStyle = colour;
    ctx.fillText(text, 64, 34);
  }
  const material = new THREE.SpriteMaterial({
    map: new THREE.CanvasTexture(canvas),
    transparent: true,
    depthTest: false,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(heightM * 2, heightM, 1);
  sprite.renderOrder = 10;
  return sprite;
}

function contactCross(): THREE.LineSegments {
  const s = 0.5;
  const geometry = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-s, -s, 0),
    new THREE.Vector3(s, s, 0),
    new THREE.Vector3(-s, s, 0),
    new THREE.Vector3(s, -s, 0),
  ]);
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: COLOUR.contact }));
}

function trail(xs: (number | null)[], ys: (number | null)[], colour: number, opacity: number) {
  const points: THREE.Vector3[] = [];
  for (let i = 1; i < xs.length; i++) {
    const [x0, y0, x1, y1] = [xs[i - 1], ys[i - 1], xs[i], ys[i]];
    if (x0 == null || y0 == null || x1 == null || y1 == null) continue;
    points.push(new THREE.Vector3(x0, y0, Z.trails), new THREE.Vector3(x1, y1, Z.trails));
  }
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  const material = new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity });
  return new THREE.LineSegments(geometry, material);
}

function pitchLines(length: number, width: number): THREE.LineSegments {
  const L = length / 2;
  const W = width / 2;
  const m = MARKINGS;
  const segments: [number, number, number, number][] = [
    [-L, -W, L, -W],
    [L, -W, L, W],
    [L, W, -L, W],
    [-L, W, -L, -W],
    [0, -W, 0, W],
  ];
  for (const side of [-1, 1]) {
    const goal = side * L;
    const box = (depth: number, half: number) => {
      const inner = goal - side * depth;
      segments.push([goal, -half, inner, -half], [inner, -half, inner, half], [inner, half, goal, half]);
    };
    box(m.penaltyAreaDepthM, m.penaltyAreaWidthM / 2);
    box(m.goalAreaDepthM, m.goalAreaWidthM / 2);
    const back = goal + side * m.goalDepthM;
    const post = m.goalWidthM / 2;
    segments.push([goal, -post, back, -post], [back, -post, back, post], [back, post, goal, post]);
    const spot = goal - side * m.penaltySpotM;
    segments.push([spot - 0.15, 0, spot + 0.15, 0]);
  }
  const points: THREE.Vector3[] = [];
  for (const [x0, y0, x1, y1] of segments) {
    points.push(new THREE.Vector3(x0, y0, Z.lines), new THREE.Vector3(x1, y1, Z.lines));
  }
  const circle = 64;
  for (let k = 0; k < circle; k++) {
    const a0 = (2 * Math.PI * k) / circle;
    const a1 = (2 * Math.PI * (k + 1)) / circle;
    const r = m.centreCircleM;
    points.push(
      new THREE.Vector3(r * Math.cos(a0), r * Math.sin(a0), Z.lines),
      new THREE.Vector3(r * Math.cos(a1), r * Math.sin(a1), Z.lines),
    );
  }
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: COLOUR.lines }));
}

function disposeChildren(group: THREE.Group): void {
  group.traverse((object) => {
    if (object instanceof THREE.Mesh || object instanceof THREE.LineSegments) {
      object.geometry.dispose();
      const material = object.material as THREE.Material;
      material.dispose();
    }
    if (object instanceof THREE.Sprite) {
      object.material.map?.dispose();
      object.material.dispose();
    }
  });
  group.clear();
}
