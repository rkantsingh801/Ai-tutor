/**
 * Photorealistic 2D Facial + Upper-Body Landmark Mesh & Audio-Synced Animator.
 * Animates lips, jaw, teeth/cavity, eye blinks, eyebrows, cheeks, neck, shoulders, and torso.
 */
(() => {
    "use strict";

    class CharacterAnimator {
        constructor(canvasEl, options = {}) {
            this.canvas = canvasEl;
            this.ctx = canvasEl.getContext("2d");
            this.rig = null;
            this.image = null;
            this.imageLoaded = false;
            this.deformedPoints = [];
            this.mouthSlitTriangles = new Set();

            // Audio & viseme timeline state
            this.audioEl = null;
            this.visemes = [];
            this.fps = 60;
            this.isSpeaking = false;
            this.isThinking = false;

            // Facial articulation channels
            this.jawOpen = 0;
            this.mouthWide = 0;
            this.mouthPucker = 0;
            this.fricative = 0;
            this.browLift = 0;
            this.smile = 0.14;

            // Upper-body & posture channels
            this.bodyGesture = 0;
            this.engage = 0;
            this.headNod = 0;
            this.headTilt = 0;
            this.headSwayX = 0;
            this.shoulderBias = 0;
            this.breathPhase = 0;

            // Blinking timers
            this.blinkAmount = 0;
            this.nextBlinkAt = performance.now() + 2500;
            this.blinkStartAt = 0;
            this.blinkDuration = 150;
            this.rafId = null;

            this.onStateChange = options.onStateChange || (() => {});
            this.onProgress = options.onProgress || (() => {});
            this._loop = this._loop.bind(this);
            this._startLoop();
        }

        setCharacter(rig, imageUrl) {
            this.rig = rig || null;
            this.mouthSlitTriangles.clear();
            this.imageLoaded = false;

            if (!this.rig || !Array.isArray(this.rig.points)) {
                this._drawPlaceholder();
                return;
            }

            // Identify Delaunay sliver triangles spanning the closed mouth slit
            // or directly bridging upper_lip and lower_lip vertices
            const upperSet = new Set(this.rig.inner_upper || []);
            const lowerSet = new Set(this.rig.inner_lower || []);
            const innerAll = new Set([...upperSet, ...lowerSet]);
            const roles = this.rig.roles || [];
            const tris = this.rig.triangles || [];
            for (let t = 0; t < tris.length; t += 1) {
                const [i0, i1, i2] = tris[t];
                const hasUpper = upperSet.has(i0) || upperSet.has(i1) || upperSet.has(i2);
                const hasLower = lowerSet.has(i0) || lowerSet.has(i1) || lowerSet.has(i2);
                const allInner = innerAll.has(i0) && innerAll.has(i1) && innerAll.has(i2);
                const r0 = roles[i0]?.role;
                const r1 = roles[i1]?.role;
                const r2 = roles[i2]?.role;
                const hasUpperRole = r0 === "upper_lip" || r1 === "upper_lip" || r2 === "upper_lip";
                const hasLowerRole = r0 === "lower_lip" || r1 === "lower_lip" || r2 === "lower_lip";
                if ((hasUpper && hasLower) || (hasUpperRole && hasLowerRole) || allInner) {
                    this.mouthSlitTriangles.add(t);
                }
            }

            this.deformedPoints = this.rig.points.map(([x, y]) => [x, y]);

            const resolvedUrl = imageUrl || this.rig.character?.image_url || "/static/characters/ramakant.jpg";
            const img = new Image();
            img.onload = () => {
                this.image = img;
                this.imageLoaded = true;
                this._resizeCanvas();
            };
            img.src = resolvedUrl;
        }

        _resizeCanvas() {
            if (!this.canvas || !this.rig) return;
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            const targetW = this.rig.width || 457;
            const targetH = this.rig.height || 545;
            if (this.canvas.width !== Math.round(targetW * dpr) || this.canvas.height !== Math.round(targetH * dpr)) {
                this.canvas.width = Math.round(targetW * dpr);
                this.canvas.height = Math.round(targetH * dpr);
            }
            this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }

        setThinking(thinking) {
            this.isThinking = Boolean(thinking);
            this.onStateChange({ speaking: this.isSpeaking, thinking: this.isThinking });
        }

        attachSpeech(audioEl, visemes = [], fps = 60) {
            this.audioEl = audioEl || null;
            this.visemes = Array.isArray(visemes) ? visemes : [];
            this.fps = fps || 60;
            this.isThinking = false;
            this.isSpeaking = true;
            this.onStateChange({ speaking: true, thinking: false });
        }

        stopSpeech() {
            this.isSpeaking = false;
            this.isThinking = false;
            this.audioEl = null;
            this.onStateChange({ speaking: false, thinking: false });
        }

        _drawPlaceholder() {
            if (!this.canvas || !this.ctx) return;
            const w = this.canvas.width || 360;
            const h = this.canvas.height || 430;
            this.ctx.fillStyle = "#e2e8f0";
            this.ctx.fillRect(0, 0, w, h);
        }

        _updateBlink(now) {
            if (this.blinkStartAt > 0) {
                const elapsed = now - this.blinkStartAt;
                if (elapsed >= this.blinkDuration) {
                    this.blinkStartAt = 0;
                    this.blinkAmount = 0;
                    this.nextBlinkAt = now + 2600 + Math.random() * 2700;
                } else {
                    const p = elapsed / this.blinkDuration;
                    this.blinkAmount = Math.sin(p * Math.PI);
                }
            } else if (now >= this.nextBlinkAt) {
                this.blinkStartAt = now;
            }
        }

        _sampleTargets(now) {
            const tSec = now * 0.001;
            let tJaw = 0;
            let tWide = 0;
            let tPuck = 0;
            let tFric = 0;
            let tBrow = 0;
            let tBody = 0;
            let tSmile = 0.14 + Math.sin(tSec * 0.7) * 0.03;

            const audioActive = this.isSpeaking
                && this.audioEl
                && !this.audioEl.paused
                && !this.audioEl.ended;

            if (audioActive && this.visemes.length > 0) {
                const frameIdx = Math.min(
                    this.visemes.length - 1,
                    Math.max(0, Math.floor(this.audioEl.currentTime * this.fps))
                );
                const frame = this.visemes[frameIdx] || [0, 0, 0, 0, 0, 0];
                tJaw = frame[0] || 0;
                tWide = frame[1] || 0;
                tPuck = frame[2] || 0;
                tFric = frame[3] || 0;
                tBrow = frame[4] || 0;
                tBody = frame[5] !== undefined ? frame[5] : (0.3 + tJaw * 0.5);
                tSmile = 0.19 + tWide * 0.14;

                const dur = Number.isFinite(this.audioEl.duration) && this.audioEl.duration > 0
                    ? this.audioEl.duration
                    : (this.visemes.length / this.fps);
                this.onProgress({
                    currentTime: this.audioEl.currentTime,
                    duration: dur,
                    progress: Math.min(1, Math.max(0, this.audioEl.currentTime / Math.max(0.1, dur))),
                    energy: tJaw,
                });
            } else if (this.isSpeaking) {
                const wave1 = Math.max(0, Math.sin(tSec * 13.0) * 0.55 + 0.35 * Math.sin(tSec * 22.0));
                tJaw = Math.min(0.9, wave1 * 0.9);
                tWide = Math.max(0, Math.cos(tSec * 7.5) * 0.55);
                tPuck = Math.max(0, Math.sin(tSec * 5.2) * 0.5);
                tBrow = wave1 * 0.5;
                tBody = 0.45 + Math.sin(tSec * 2.2) * 0.25;
                tSmile = 0.22;
            }

            // Smooth lip articulation (snappy opening/closure for distinct speech)
            const jawAlpha = tJaw > this.jawOpen ? 0.78 : 0.64;
            this.jawOpen += (tJaw - this.jawOpen) * jawAlpha;
            this.mouthWide += (tWide - this.mouthWide) * 0.60;
            this.mouthPucker += (tPuck - this.mouthPucker) * 0.60;
            this.fricative += (tFric - this.fricative) * 0.58;
            this.browLift += ((this.isThinking ? 0.36 : tBrow) - this.browLift) * 0.22;
            this.smile += (tSmile - this.smile) * 0.14;

            // Body & posture dynamics
            const targetEngage = this.isSpeaking ? 1.0 : (this.isThinking ? 0.4 : 0.0);
            this.engage += (targetEngage - this.engage) * 0.06;
            this.bodyGesture += (tBody - this.bodyGesture) * 0.09;

            // Natural breathing cycle + conversational cadence
            const breathRate = this.isSpeaking ? 2.1 : 1.35;
            this.breathPhase = Math.sin(tSec * breathRate);

            let targetNod = this.breathPhase * 0.7;
            let targetTilt = Math.sin(tSec * 0.6) * 0.005;
            let targetSwayX = Math.sin(tSec * 0.8) * 0.9;
            let targetShoulderBias = Math.sin(tSec * 0.9) * 0.4;

            if (this.isSpeaking) {
                targetNod = this.breathPhase * 0.8 + tJaw * 2.5 + Math.sin(tSec * 2.7) * 1.4;
                targetTilt = Math.sin(tSec * 1.55) * 0.022 + Math.cos(tSec * 0.9) * 0.011;
                targetSwayX = Math.sin(tSec * 1.25) * 3.4 + (this.bodyGesture - 0.3) * 1.8 * Math.sin(tSec * 1.7);
                targetShoulderBias = Math.sin(tSec * 1.45) * 2.6 + tBrow * 1.5;
            } else if (this.isThinking) {
                targetNod = -1.2 + Math.sin(tSec * 1.8) * 0.5;
                targetTilt = 0.024;
                targetSwayX = 2.0;
                targetShoulderBias = 1.1;
            }

            this.headNod += (targetNod - this.headNod) * 0.12;
            this.headTilt += (targetTilt - this.headTilt) * 0.08;
            this.headSwayX += (targetSwayX - this.headSwayX) * 0.08;
            this.shoulderBias += (targetShoulderBias - this.shoulderBias) * 0.08;

            if (this.isSpeaking && this.audioEl && this.audioEl.ended) {
                this.onProgress({ currentTime: this.audioEl.duration || 0, duration: this.audioEl.duration || 0, progress: 1, energy: 0 });
                this.stopSpeech();
            }
        }

        _deformVertices() {
            const rig = this.rig;
            const basePts = rig.points;
            const roles = rig.roles;
            const mouthW = rig.mouth_width || 56;
            const maxAperture = Math.max(17.0, mouthW * 0.50);
            const aperture = this.jawOpen * maxAperture;
            const spread = this.mouthWide * (mouthW * 0.15) - this.mouthPucker * (mouthW * 0.19);
            const browShiftY = -this.browLift * (mouthW * 0.095);

            // Body breathing & posture vectors
            const chestLiftY = -(this.breathPhase * 1.7 + this.engage * 2.0 + this.bodyGesture * 2.2);
            const headFollowX = this.headSwayX * 0.45;
            const headFollowY = this.headNod * 0.35;

            for (let i = 0; i < basePts.length; i += 1) {
                const [bx, by] = basePts[i];
                const info = roles[i];
                const role = info.role;
                const w = info.weight || 0;
                let dx = 0;
                let dy = 0;

                if (role === "upper_lip") {
                    dy = -(aperture * 0.35 * w) - (this.fricative * 1.8 * w) + headFollowY * 0.25;
                    dx = spread * 0.26 * (bx < rig.mouth_center[0] ? -1 : 1) + headFollowX * 0.25;
                } else if (role === "philtrum") {
                    dy = -(aperture * 0.19 * w) + headFollowY * 0.25;
                    dx = headFollowX * 0.25;
                } else if (role === "lower_lip") {
                    dy = aperture * 0.82 * w - this.smile * 0.9 + headFollowY * 0.25;
                    dx = spread * 0.26 * (bx < rig.mouth_center[0] ? -1 : 1) + headFollowX * 0.25;
                } else if (role === "corner_l") {
                    dx = -spread * 0.95 - this.smile * 2.5 + headFollowX * 0.25;
                    dy = -this.smile * 2.6 + aperture * 0.11 + headFollowY * 0.25;
                } else if (role === "corner_r") {
                    dx = spread * 0.95 + this.smile * 2.5 + headFollowX * 0.25;
                    dy = -this.smile * 2.6 + aperture * 0.11 + headFollowY * 0.25;
                } else if (role === "jaw") {
                    dy = aperture * 0.78 * w + headFollowY * 0.32;
                    dx = headFollowX * 0.28;
                } else if (role === "cheek_l") {
                    dx = -this.smile * 1.8 - this.jawOpen * 1.4 + headFollowX * 0.25;
                    dy = -this.smile * 2.3 + aperture * 0.16 + headFollowY * 0.25;
                } else if (role === "cheek_r") {
                    dx = this.smile * 1.8 + this.jawOpen * 1.4 + headFollowX * 0.25;
                    dy = -this.smile * 2.3 + aperture * 0.16 + headFollowY * 0.25;
                } else if ((role === "eye_upper_l" || role === "eye_upper_r") && info.pair >= 0) {
                    const [lx, ly] = basePts[info.pair];
                    dx = (lx - bx) * this.blinkAmount * 0.9 + headFollowX * 0.25;
                    dy = (ly - by) * this.blinkAmount * 0.94 + headFollowY * 0.25;
                } else if (role === "brow_l" || role === "brow_r") {
                    dy = browShiftY * w - this.blinkAmount * 0.9 + headFollowY * 0.25;
                    dx = headFollowX * 0.25;
                } else if (role === "head_mid" || role === "head_upper") {
                    dx = headFollowX * w;
                    dy = headFollowY * w;
                } else if (role === "neck") {
                    dx = headFollowX * 0.45 * w;
                    dy = (chestLiftY * 0.45 + headFollowY * 0.25) * w;
                } else if (role === "shoulder_l") {
                    dx = (-this.breathPhase * 1.1 + this.headSwayX * 0.4) * w;
                    dy = (chestLiftY - this.shoulderBias * 1.15) * w;
                } else if (role === "shoulder_r") {
                    dx = (this.breathPhase * 1.1 + this.headSwayX * 0.4) * w;
                    dy = (chestLiftY + this.shoulderBias * 0.95) * w;
                } else if (role === "torso") {
                    dx = this.headSwayX * 0.35 * w;
                    dy = chestLiftY * 0.85 * w;
                }

                this.deformedPoints[i][0] = bx + dx;
                this.deformedPoints[i][1] = by + dy;
            }
        }

        _drawOralCavity(ctx) {
            if (this.jawOpen < 0.025) return;
            const rig = this.rig;
            const upperIdx = rig.inner_upper || [];
            const lowerIdx = rig.inner_lower || [];
            if (!upperIdx.length || !lowerIdx.length) return;

            const poly = [
                ...upperIdx.map((idx) => this.deformedPoints[idx]),
                ...lowerIdx.map((idx) => this.deformedPoints[idx]),
            ];
            if (poly.length < 4) return;

            let minY = Infinity;
            let maxY = -Infinity;
            let minX = Infinity;
            let maxX = -Infinity;
            let cxPoly = 0;
            let cyPoly = 0;
            poly.forEach(([x, y]) => {
                cxPoly += x;
                cyPoly += y;
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            });
            cxPoly /= poly.length;
            cyPoly /= poly.length;

            // Radially pad cavity polygon slightly (under-bleeds under the warped lip triangles)
            // so static closed-mouth crease lines from the base frame cannot peek along the lip seam.
            const clipBleed = 1.5;
            const paddedPoly = poly.map(([x, y]) => {
                const vx = x - cxPoly;
                const vy = y - cyPoly;
                const len = Math.hypot(vx, vy) || 1;
                return [x + (vx / len) * clipBleed, y + (vy / len) * clipBleed];
            });

            ctx.save();
            ctx.beginPath();
            ctx.moveTo(paddedPoly[0][0], paddedPoly[0][1]);
            for (let i = 1; i < paddedPoly.length; i += 1) {
                ctx.lineTo(paddedPoly[i][0], paddedPoly[i][1]);
            }
            ctx.closePath();
            ctx.clip();

            const palette = rig.lip_palette || { cavity: "#261012", shadow: "#5a282c", teeth: "#ece7de" };
            const grad = ctx.createLinearGradient(0, minY, 0, maxY);
            grad.addColorStop(0, "#140709");
            grad.addColorStop(0.45, palette.cavity);
            grad.addColorStop(1, palette.shadow);
            ctx.fillStyle = grad;
            ctx.fillRect(minX - 4, minY - 4, (maxX - minX) + 8, (maxY - minY) + 8);

            // Recessed natural upper teeth arc + upper lip cast shadow
            const teethVis = Math.min(0.95, this.jawOpen * 0.92 + this.mouthWide * 0.5 + this.fricative * 0.6);
            if (teethVis > 0.12 && (maxY - minY) > 2.2) {
                const mouthH = maxY - minY;
                const teethH = Math.min(7.8, mouthH * 0.48);
                const teethGrad = ctx.createLinearGradient(minX, minY, maxX, minY);
                teethGrad.addColorStop(0, "rgba(175, 165, 155, 0.35)");
                teethGrad.addColorStop(0.22, palette.teeth);
                teethGrad.addColorStop(0.78, palette.teeth);
                teethGrad.addColorStop(1, "rgba(175, 165, 155, 0.35)");
                ctx.globalAlpha = teethVis;
                ctx.fillStyle = teethGrad;
                ctx.beginPath();
                ctx.roundRect(minX + (maxX - minX) * 0.13, minY - 1.0, (maxX - minX) * 0.74, teethH + 1.0, 3);
                ctx.fill();

                // Soft shadow from upper lip onto teeth top edge
                const lipShadow = ctx.createLinearGradient(0, minY, 0, minY + 3.2);
                lipShadow.addColorStop(0, "rgba(18, 8, 10, 0.65)");
                lipShadow.addColorStop(1, "rgba(18, 8, 10, 0.0)");
                ctx.fillStyle = lipShadow;
                ctx.fillRect(minX, minY, maxX - minX, 3.2);
                ctx.globalAlpha = 1.0;
            }

            if (this.jawOpen > 0.32 && (maxY - minY) > 5.0) {
                const cx = (minX + maxX) * 0.5;
                ctx.fillStyle = "rgba(140, 68, 72, 0.78)";
                ctx.beginPath();
                ctx.ellipse(cx, maxY + 1, (maxX - minX) * 0.36, (maxY - minY) * 0.42, 0, Math.PI, Math.PI * 2);
                ctx.fill();
            }

            ctx.strokeStyle = "rgba(20, 8, 10, 0.35)";
            ctx.lineWidth = 1.4;
            ctx.stroke();
            ctx.restore();
        }

        _drawTexturedTriangle(ctx, sx0, sy0, sx1, sy1, sx2, sy2, dx0, dy0, dx1, dy1, dx2, dy2) {
            const denom = (sx0 - sx2) * (sy1 - sy2) - (sx1 - sx2) * (sy0 - sy2);
            if (Math.abs(denom) < 0.5) return;

            const a = ((dx0 - dx2) * (sy1 - sy2) - (dx1 - dx2) * (sy0 - sy2)) / denom;
            const b = ((dy0 - dy2) * (sy1 - sy2) - (dy1 - dy2) * (sy0 - sy2)) / denom;
            const c = ((dx1 - dx2) * (sx0 - sx2) - (dx0 - dx2) * (sx1 - sx2)) / denom;
            const d = ((dy1 - dy2) * (sx0 - sx2) - (dy0 - dy2) * (sx1 - sx2)) / denom;
            const e = dx2 - a * sx2 - c * sy2;
            const f = dy2 - b * sx2 - d * sy2;

            const cx = (dx0 + dx1 + dx2) / 3;
            const cy = (dy0 + dy1 + dy2) / 3;
            const pad = 0.32;
            const ex = (px, py) => {
                const vx = px - cx;
                const vy = py - cy;
                const len = Math.hypot(vx, vy) || 1;
                return [px + (vx / len) * pad, py + (vy / len) * pad];
            };
            const [p0x, p0y] = ex(dx0, dy0);
            const [p1x, p1y] = ex(dx1, dy1);
            const [p2x, p2y] = ex(dx2, dy2);

            ctx.save();
            ctx.beginPath();
            ctx.moveTo(p0x, p0y);
            ctx.lineTo(p1x, p1y);
            ctx.lineTo(p2x, p2y);
            ctx.closePath();
            ctx.clip();

            ctx.transform(a, b, c, d, e, f);
            ctx.drawImage(this.image, 0, 0, this.rig.width, this.rig.height);
            ctx.restore();
        }

        _renderFrame(now) {
            if (!this.canvas || !this.ctx || !this.rig || !this.imageLoaded) return;

            this._updateBlink(now);
            this._sampleTargets(now);
            this._deformVertices();

            const ctx = this.ctx;
            const w = this.rig.width;
            const h = this.rig.height;

            ctx.fillStyle = this.rig.bg_color || "#fefefe";
            ctx.fillRect(0, 0, w, h);

            ctx.save();
            // Whole upper-body posture engagement & natural subtle sway around lower chest
            const pivotX = this.rig.face_center ? this.rig.face_center[0] : w * 0.5;
            const pivotY = h * 0.92;
            const postureScale = 1.018 + this.engage * 0.022 + this.breathPhase * 0.004;
            ctx.translate(pivotX + this.headSwayX * 0.55, pivotY + this.headNod * 0.45);
            ctx.rotate(this.headTilt);
            ctx.scale(postureScale, postureScale);
            ctx.translate(-pivotX, -pivotY);

            ctx.drawImage(this.image, 0, 0, w, h);

            // Oral cavity behind parted lips
            this._drawOralCavity(ctx);

            const basePts = this.rig.points;
            const defPts = this.deformedPoints;
            const tris = this.rig.triangles;
            const roles = this.rig.roles;
            const skipSlit = this.jawOpen > 0.025;

            for (let t = 0; t < tris.length; t += 1) {
                if (skipSlit && this.mouthSlitTriangles.has(t)) continue;
                const [i0, i1, i2] = tris[t];
                if (
                    roles[i0].role === "fixed"
                    && roles[i1].role === "fixed"
                    && roles[i2].role === "fixed"
                ) {
                    continue;
                }
                this._drawTexturedTriangle(
                    ctx,
                    basePts[i0][0], basePts[i0][1],
                    basePts[i1][0], basePts[i1][1],
                    basePts[i2][0], basePts[i2][1],
                    defPts[i0][0], defPts[i0][1],
                    defPts[i1][0], defPts[i1][1],
                    defPts[i2][0], defPts[i2][1]
                );
            }
            ctx.restore();
        }

        _loop(now) {
            this._renderFrame(now);
            this.rafId = requestAnimationFrame(this._loop);
        }

        _startLoop() {
            if (this.rafId === null) {
                this.rafId = requestAnimationFrame(this._loop);
            }
        }
    }

    window.CharacterAnimator = CharacterAnimator;
})();
