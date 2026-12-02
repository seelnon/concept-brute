/**
 * Lazy-Mouse & Deadzone Follow-Stroke Angle Tracker
 *
 * Applied strictly to tip/brush angle when "Follow Stroke Angle" is active.
 * Combines:
 * 1. Startup micro-jitter deadzone so initial press tremors or single-tap dabs
 *    do not lock onto random angles.
 * 2. Trailing lazy-mouse tether (looks back over recent stroke travel) so
 *    sudden stops, pointer jitter, and reversal pivots hold steady inside the
 *    deadzone instead of spinning the tip.
 * 3. Sharp-turn snapping when reversing or turning sharply past the deadzone,
 *    preventing circular starburst/fan patterns during fast back-and-forth scrubbing.
 */
export class FollowStrokeAngleTracker {
  constructor(initialAngle = 0) {
    this.reset(initialAngle);
  }

  reset(initialAngle = 0) {
    this.initialized = false;
    this.hasStart = false;
    this.hasSlidAnchor = false;
    this.startX = 0;
    this.startY = 0;
    this.anchorX = 0;
    this.anchorY = 0;
    this.lastX = 0;
    this.lastY = 0;
    this.angle = initialAngle;
    this.dirX = Math.cos(initialAngle);
    this.dirY = Math.sin(initialAngle);
    this.didSnap = false;
  }

  resetAt(x, y, initialAngle = this.angle) {
    this.reset(initialAngle);
    if (Number.isFinite(x) && Number.isFinite(y)) {
      this.hasStart = true;
      this.startX = x;
      this.startY = y;
      this.anchorX = x;
      this.anchorY = y;
      this.lastX = x;
      this.lastY = y;
    }
  }

  update(x, y, radius = 20, isDab = false) {
    this.didSnap = false;
    if (!Number.isFinite(x) || !Number.isFinite(y) || isDab) {
      return { angle: this.angle, dirX: this.dirX, dirY: this.dirY, didSnap: false };
    }
    if (!this.hasStart) {
      this.resetAt(x, y, this.angle);
      return { angle: this.angle, dirX: this.dirX, dirY: this.dirY, didSnap: false };
    }

    const rSafe = Math.max(2.0, radius || 20);
    const initDeadzone = Math.max(1.8, Math.min(4.5, rSafe * 0.14));
    const lazyCord = Math.max(5.5, Math.min(26.0, rSafe * 0.58));
    // Snap directly once exiting the deadzone with a sharp reversal/corner (> ~101 deg)
    const snapCos = -0.20;

    if (!this.initialized) {
      const dx0 = x - this.startX;
      const dy0 = y - this.startY;
      const d0 = Math.hypot(dx0, dy0);
      this.lastX = x;
      this.lastY = y;
      if (d0 < initDeadzone) {
        return { angle: this.angle, dirX: this.dirX, dirY: this.dirY, didSnap: false };
      }
      this.dirX = dx0 / d0;
      this.dirY = dy0 / d0;
      this.angle = Math.atan2(this.dirY, this.dirX);
      this.initialized = true;
      this.didSnap = true;
      if (d0 >= lazyCord) {
        this.hasSlidAnchor = true;
        this.anchorX = x - this.dirX * lazyCord;
        this.anchorY = y - this.dirY * lazyCord;
      } else {
        this.hasSlidAnchor = false;
        this.anchorX = this.startX;
        this.anchorY = this.startY;
      }
      return { angle: this.angle, dirX: this.dirX, dirY: this.dirY, didSnap: true };
    }

    const moveDist = Math.hypot(x - this.lastX, y - this.lastY);
    this.lastX = x;
    this.lastY = y;
    if (moveDist < 0.05) {
      return { angle: this.angle, dirX: this.dirX, dirY: this.dirY, didSnap: false };
    }

    const pullDx = x - this.anchorX;
    const pullDy = y - this.anchorY;
    const pullDist = Math.hypot(pullDx, pullDy);

    if (pullDist <= lazyCord) {
      if (!this.hasSlidAnchor && pullDist >= initDeadzone) {
        const pDirX = pullDx / pullDist;
        const pDirY = pullDy / pullDist;
        const dot = this.dirX * pDirX + this.dirY * pDirY;
        if (dot > 0.55) {
          const stepFrac = Math.max(0.04, Math.min(1.0, moveDist / Math.max(3.0, lazyCord)));
          const blend = 1.0 - Math.pow(0.28, stepFrac);
          const nx = this.dirX + (pDirX - this.dirX) * blend;
          const ny = this.dirY + (pDirY - this.dirY) * blend;
          const nLen = Math.hypot(nx, ny);
          if (nLen > 0.001) {
            this.dirX = nx / nLen;
            this.dirY = ny / nLen;
            this.angle = Math.atan2(this.dirY, this.dirX);
          }
        }
      }
      return { angle: this.angle, dirX: this.dirX, dirY: this.dirY, didSnap: false };
    }

    this.hasSlidAnchor = true;
    const targetDirX = pullDx / pullDist;
    const targetDirY = pullDy / pullDist;
    this.anchorX = x - targetDirX * lazyCord;
    this.anchorY = y - targetDirY * lazyCord;

    const dot = this.dirX * targetDirX + this.dirY * targetDirY;
    if (dot < snapCos) {
      this.dirX = targetDirX;
      this.dirY = targetDirY;
      this.angle = Math.atan2(this.dirY, this.dirX);
      this.didSnap = true;
      return { angle: this.angle, dirX: this.dirX, dirY: this.dirY, didSnap: true };
    }

    const stepFrac = Math.max(0.02, Math.min(1.0, moveDist / Math.max(4.0, lazyCord * 0.65)));
    const blend = 1.0 - Math.pow(0.18, stepFrac);
    const nx = this.dirX + (targetDirX - this.dirX) * blend;
    const ny = this.dirY + (targetDirY - this.dirY) * blend;
    const nLen = Math.hypot(nx, ny);
    if (nLen > 0.001) {
      this.dirX = nx / nLen;
      this.dirY = ny / nLen;
      this.angle = Math.atan2(this.dirY, this.dirX);
    }

    return { angle: this.angle, dirX: this.dirX, dirY: this.dirY, didSnap: false };
  }
}
