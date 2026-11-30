//! A room effect on the mix going to the listener. Parallel damped combs let the
//! reflections decay, and all-pass diffusers spread them out. Each channel has
//! slightly different delays so a centered sound doesn't make a mono tail.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Size {
    #[default]
    Room,
    Hall,
    BigHall,
}

impl Size {
    pub const ALL: [Self; 3] = [Self::Room, Self::Hall, Self::BigHall];

    fn feedback(self) -> f32 {
        match self {
            Self::Room => 0.62,
            Self::Hall => 0.79,
            Self::BigHall => 0.89,
        }
    }
}

#[derive(Default)]
pub(super) struct Params {
    /// An amount and its room are read together on the output thread.
    setting: AtomicU32,
    reset: AtomicU32,
}

impl Params {
    pub fn set(&self, amount: u8, room: Size) {
        self.setting.store(u32::from(amount.min(100)) | (room as u32) << 8, Ordering::Relaxed);
    }

    /// The next frames are from another spot. A crossfade or gapless handoff
    /// leaves the room intact so the old song can ring into the new one.
    pub fn reset(&self) {
        self.reset.fetch_add(1, Ordering::Relaxed);
    }
}

const COMBS: [u32; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const DIFFUSERS: [u32; 3] = [556, 441, 341];
const DAMP: f32 = 0.25;
const DIFFUSE: f32 = 0.5;
/// At 100% the music still has a direct sound as well as a tail.
const MAX_MIX: f32 = 0.55;

/// Discard inaudible values before they can become subnormal in a feedback loop.
fn quiet(x: f32) -> f32 {
    if x.abs() >= 1e-20 && x.is_finite() { x } else { 0.0 }
}

struct Delay {
    samples: Vec<f32>,
    at: usize,
}

impl Delay {
    fn new(len: usize) -> Self {
        Self { samples: vec![0.0; len], at: 0 }
    }

    fn read(&self) -> f32 {
        self.samples[self.at]
    }

    fn write(&mut self, value: f32) {
        self.samples[self.at] = quiet(value);
        self.at += 1;
        if self.at == self.samples.len() {
            self.at = 0;
        }
    }

    fn clear(&mut self) {
        self.samples.fill(0.0);
        self.at = 0;
    }
}

struct Channel {
    combs: [Delay; COMBS.len()],
    low: [f32; COMBS.len()],
    diffusers: [Delay; DIFFUSERS.len()],
}

impl Channel {
    fn new(rate: u32, channel: usize) -> Self {
        let delay = |n| Delay::new(((n + 23 * (channel % 8) as u32) as f64 * rate as f64 / 44_100.0).round().max(1.0) as usize);
        Self { combs: COMBS.map(delay), low: [0.0; COMBS.len()], diffusers: DIFFUSERS.map(delay) }
    }

    fn clear(&mut self) {
        self.low.fill(0.0);
        for delay in self.combs.iter_mut().chain(&mut self.diffusers) {
            delay.clear();
        }
    }

    fn process(&mut self, input: f32, feedback: f32) -> f32 {
        let input = quiet(input) * 0.02;
        let mut wet = 0.0;
        for (comb, low) in self.combs.iter_mut().zip(&mut self.low) {
            let out = comb.read();
            *low = quiet(out * (1.0 - DAMP) + *low * DAMP);
            comb.write(input + *low * feedback);
            wet += out;
        }
        for delay in &mut self.diffusers {
            let out = delay.read();
            delay.write(wet + out * DIFFUSE);
            wet = out - wet * DIFFUSE;
        }
        // A loud, sustained input can pile up in the longest room. Bound the wet
        // signal so mixing it with a full-scale dry signal cannot add clipping.
        wet.clamp(-1.0, 1.0)
    }
}

pub(super) struct Reverb {
    params: Arc<Params>,
    rate: u32,
    /// Allocated on first use and reused when the effect is turned back on.
    channels: Vec<Channel>,
    room: Size,
    seen_reset: u32,
    mix: f32,
    step: f32,
}

impl Reverb {
    pub fn new(params: Arc<Params>, rate: u32) -> Self {
        let step = MAX_MIX / (rate as f32 * 0.008).max(1.0);
        Self { params, rate, channels: Vec::new(), room: Size::default(), seen_reset: 0, mix: 0.0, step }
    }

    pub fn process(&mut self, frame: &mut [f32]) {
        let setting = self.params.setting.load(Ordering::Relaxed);
        let amount = setting & 0xff;
        if amount == 0 && self.mix == 0.0 {
            return;
        }
        let room = Size::ALL[(setting >> 8) as usize];
        let reset = self.params.reset.load(Ordering::Relaxed);
        if self.mix == 0.0 {
            self.room = room;
            self.seen_reset = reset;
            if self.channels.is_empty() {
                self.channels = (0..frame.len()).map(|c| Channel::new(self.rate, c)).collect();
            } else {
                for channel in &mut self.channels {
                    channel.clear();
                }
            }
        }
        // Let the old room fade out without feeding the new spot into it. At
        // zero mix the buffers can be cleared without a jump in the output.
        let clearing = self.seen_reset != reset || self.room != room;
        let target = if clearing { 0.0 } else { amount as f32 * (MAX_MIX / 100.0) };
        let diff = target - self.mix;
        self.mix = if diff.abs() <= self.step { target } else { self.mix + diff.signum() * self.step };
        if self.mix == 0.0 {
            return;
        }
        let feedback = self.room.feedback();
        for (dry, channel) in frame.iter_mut().zip(&mut self.channels) {
            let wet = channel.process(if clearing { 0.0 } else { *dry }, feedback);
            *dry = *dry * (1.0 - self.mix) + wet * self.mix;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reverb(amount: u8, room: Size) -> (Reverb, Arc<Params>) {
        let params = Arc::new(Params::default());
        params.set(amount, room);
        (Reverb::new(params.clone(), 48_000), params)
    }

    #[test]
    fn off_passes_every_bit_through_without_allocating() {
        let (mut r, p) = reverb(0, Size::BigHall);
        let original = [-0.0, 0.25, -2.0, f32::from_bits(1), f32::from_bits(0x7fc0_0001)];
        let unchanged = |r: &mut Reverb| {
            for dry in original {
                let mut frame = [dry];
                r.process(&mut frame);
                assert_eq!(frame[0].to_bits(), dry.to_bits());
            }
        };
        p.reset();
        unchanged(&mut r);
        assert_eq!(r.channels.capacity(), 0);

        p.set(100, Size::BigHall);
        for _ in 0..500 {
            r.process(&mut [0.5]);
        }
        p.set(0, Size::BigHall);
        for _ in 0..500 {
            r.process(&mut [0.0]);
        }
        let storage = r.channels[0].combs[0].samples.as_ptr();
        unchanged(&mut r);
        p.set(100, Size::Room);
        r.process(&mut [0.5]);
        assert_eq!(r.channels[0].combs[0].samples.as_ptr(), storage);
    }

    #[test]
    fn the_effect_keeps_full_scale_input_bounded() {
        for room in Size::ALL {
            let (mut r, _) = reverb(100, room);
            for i in 0..96_000 {
                let mut frame = [(i as f32 * 0.07).sin(), if i < 48_000 { 1.0 } else { -1.0 }];
                r.process(&mut frame);
                assert!(frame.iter().all(|s| s.abs() <= 1.0));
            }
        }
    }

    #[test]
    fn tails_decay_and_bigger_rooms_ring_longer() {
        let mut previous = 0.0;
        for room in Size::ALL {
            let (mut r, _) = reverb(100, room);
            for _ in 0..500 {
                r.process(&mut [0.0, 0.0]);
            }
            r.process(&mut [1.0, 1.0]);
            let mut energy = [0.0; 8];
            let mut stereo = false;
            for i in 0..192_000 {
                let mut frame = [0.0, 0.0];
                r.process(&mut frame);
                stereo |= frame[0] != frame[1];
                energy[i / 24_000] += frame[0] * frame[0];
            }
            assert!(stereo && energy[0] > 1e-5);
            assert!(energy[1] > previous, "{energy:?}");
            assert!(energy[7] < energy[0] * 1e-8, "{energy:?}");
            previous = energy[1];
        }
    }

    #[test]
    fn resetting_clears_the_old_tail() {
        let (mut r, p) = reverb(100, Size::BigHall);
        for _ in 0..12_000 {
            r.process(&mut [0.5]);
        }
        let mut frame = [0.0];
        r.process(&mut frame);
        assert!(frame[0].abs() > 0.01);
        p.reset();
        let mut fresh = Reverb::new(p, 48_000);
        for _ in 0..500 {
            r.process(&mut [0.0]);
        }
        for _ in 0..3_000 {
            let mut after_reset = [0.0];
            let mut empty = [0.0];
            r.process(&mut after_reset);
            fresh.process(&mut empty);
            assert_eq!(after_reset, empty);
        }
    }

    #[test]
    fn turning_it_off_or_changing_rooms_glides_through_dry() {
        let (mut r, p) = reverb(100, Size::BigHall);
        let sample = |r: &mut Reverb| {
            let mut frame = [0.5];
            r.process(&mut frame);
            frame[0]
        };
        for _ in 0..96_000 {
            sample(&mut r);
        }
        let mut last = sample(&mut r);
        p.set(100, Size::Room);
        let mut dry = false;
        for _ in 0..4_800 {
            let next = sample(&mut r);
            assert!((next - last).abs() < 0.02);
            dry |= next == 0.5;
            last = next;
        }
        assert!(dry);
        p.set(0, Size::Room);
        for _ in 0..500 {
            let next = sample(&mut r);
            assert!((next - last).abs() < 0.02);
            last = next;
        }
        assert_eq!(last, 0.5);
    }
}
