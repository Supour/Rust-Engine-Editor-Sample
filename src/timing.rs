//! Time between frames (delta time), statistics and FPS limiter.

use std::time::{Duration, Instant};

/// Cap for the delta time: after a stall (dragging the window, minimizing,
/// a breakpoint...) animations must not take a huge jump.
const MAX_DELTA: f32 = 0.1;
/// How often the displayed FPS are recalculated.
const STATS_INTERVAL: Duration = Duration::from_millis(500);
/// Available limits, in the order they are cycled through. `None` = no limit.
const FPS_CAPS: [Option<u32>; 5] = [None, Some(30), Some(60), Some(120), Some(144)];

#[derive(Clone, Copy)]
pub struct FrameStats {
    pub fps: f32,
    pub frame_ms: f32,
    /// The slowest frame of the interval: reveals the stutters that the average hides.
    pub worst_ms: f32,
}

pub struct FrameTimer {
    last_frame: Instant,
    stats_start: Instant,
    stats_frames: u32,
    stats_worst: f32,
}

impl FrameTimer {
    pub fn new(now: Instant) -> Self {
        Self {
            last_frame: now,
            stats_start: now,
            stats_frames: 0,
            stats_worst: 0.0,
        }
    }

    /// Call once per frame. Returns the delta time in seconds and,
    /// every `STATS_INTERVAL`, the averaged statistics.
    pub fn tick(&mut self, now: Instant) -> (f32, Option<FrameStats>) {
        let raw_dt = (now - self.last_frame).as_secs_f32();
        let dt = raw_dt.min(MAX_DELTA);
        self.stats_worst = self.stats_worst.max(raw_dt);
        self.last_frame = now;
        self.stats_frames += 1;

        let elapsed = now - self.stats_start;
        let stats = (elapsed >= STATS_INTERVAL).then(|| {
            let seconds = elapsed.as_secs_f32();
            let frames = self.stats_frames as f32;
            let worst_ms = self.stats_worst * 1000.0;
            self.stats_worst = 0.0;
            self.stats_start = now;
            self.stats_frames = 0;
            FrameStats {
                fps: frames / seconds,
                frame_ms: seconds * 1000.0 / frames,
                worst_ms,
            }
        });

        (dt, stats)
    }
}

pub struct FrameLimiter {
    cap_index: usize,
    next_frame: Instant,
}

impl FrameLimiter {
    pub fn new(now: Instant) -> Self {
        Self {
            cap_index: 0,
            next_frame: now,
        }
    }

    pub fn cap(&self) -> Option<u32> {
        FPS_CAPS[self.cap_index]
    }

    /// Moves to the next limit in the list.
    pub fn cycle(&mut self, now: Instant) {
        self.cap_index = (self.cap_index + 1) % FPS_CAPS.len();
        self.next_frame = now;
    }

    /// `None`: time to draw now. `Some(t)`: must wait until `t`.
    pub fn wait_until(&mut self, now: Instant) -> Option<Instant> {
        let fps = self.cap()?;
        if now < self.next_frame {
            return Some(self.next_frame);
        }

        let interval = Duration::from_secs_f64(1.0 / f64::from(fps));
        // Adding to the *expected* instant (not to `now`) keeps small
        // delays from accumulating and leaving us below the limit.
        self.next_frame += interval;
        // But if we are more than one frame behind, we don't try to catch up.
        if self.next_frame <= now {
            self.next_frame = now + interval;
        }
        None
    }
}