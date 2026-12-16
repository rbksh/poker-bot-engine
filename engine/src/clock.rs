//! Wall clock for the anytime solver deadline.
//!
//! `std::time::Instant` panics on `wasm32-unknown-unknown`, so in the browser the host page
//! supplies the time (`performance.now()`) through one imported function.

#[cfg(not(target_arch = "wasm32"))]
pub struct Stopwatch(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl Stopwatch {
    pub fn start() -> Self {
        Stopwatch(std::time::Instant::now())
    }

    pub fn secs(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    /// Milliseconds from any fixed origin, monotonic.
    fn now_ms() -> f64;
}

#[cfg(target_arch = "wasm32")]
pub struct Stopwatch(f64);

#[cfg(target_arch = "wasm32")]
impl Stopwatch {
    pub fn start() -> Self {
        // SAFETY: the host provides `now_ms`; it takes no pointers and has no side effects.
        Stopwatch(unsafe { now_ms() })
    }

    pub fn secs(&self) -> f64 {
        (unsafe { now_ms() } - self.0) / 1e3
    }
}
