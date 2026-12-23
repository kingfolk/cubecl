//! The barrier between the units of a cube.

use std::sync::{
    Condvar, Mutex,
    atomic::{AtomicU32, Ordering},
};

/// How often a unit polls the barrier before it sleeps. Units that run at the same time meet within
/// this budget, without a system call.
const SPINS_BEFORE_SLEEP: u32 = 1_000;

/// Where the units of a cube meet. The kernel reads `arrive` at offset 0 and calls it.
///
/// Every unit has a thread, and a cube usually has as many units as the machine has cores. Thus a
/// unit is often not scheduled, whenever another thread wants a core. Units that only spin keep it
/// from running until their time slices end, so they sleep.
#[repr(C)]
pub struct CubeBarrier {
    arrive: extern "C" fn(&CubeBarrier, u32),
    /// Units that reached the current barrier.
    arrived: AtomicU32,
    /// Barriers completed, wrapping.
    generation: AtomicU32,
    /// Units that sleep, or are about to.
    sleepers: AtomicU32,
    lock: Mutex<()>,
    released: Condvar,
}

impl Default for CubeBarrier {
    fn default() -> Self {
        Self {
            arrive,
            arrived: AtomicU32::new(0),
            generation: AtomicU32::new(0),
            sleepers: AtomicU32::new(0),
            lock: Mutex::new(()),
            released: Condvar::new(),
        }
    }
}

/// Returns once `units` units have called it, with the writes of all of them visible.
extern "C" fn arrive(barrier: &CubeBarrier, units: u32) {
    let generation = barrier.generation.load(Ordering::Relaxed);
    if barrier.arrived.fetch_add(1, Ordering::AcqRel) + 1 == units {
        // No unit arrives at the next barrier before the generation changes.
        barrier.arrived.store(0, Ordering::Relaxed);
        // SeqCst pairs with `sleep`: either this unit sees the sleeper, or the sleeper sees the
        // new generation.
        barrier.generation.fetch_add(1, Ordering::SeqCst);
        if barrier.sleepers.load(Ordering::SeqCst) != 0 {
            // A sleeper that read the old generation holds the lock until it waits.
            drop(barrier.lock.lock().unwrap());
            barrier.released.notify_all();
        }
        return;
    }
    for _ in 0..SPINS_BEFORE_SLEEP {
        if barrier.generation.load(Ordering::Acquire) != generation {
            return;
        }
        core::hint::spin_loop();
    }
    sleep(barrier, generation);
}

#[cold]
fn sleep(barrier: &CubeBarrier, generation: u32) {
    let mut guard = barrier.lock.lock().unwrap();
    barrier.sleepers.fetch_add(1, Ordering::SeqCst);
    while barrier.generation.load(Ordering::SeqCst) == generation {
        guard = barrier.released.wait(guard).unwrap();
    }
    barrier.sleepers.fetch_sub(1, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each unit publishes a round with a relaxed store: only the barrier makes it visible.
    #[test]
    fn units_meet_at_every_barrier() {
        const ROUNDS: u32 = 2_000;
        let units = 2 * std::thread::available_parallelism().unwrap().get();
        let barrier = CubeBarrier::default();
        let rounds: Vec<AtomicU32> = (0..units).map(|_| AtomicU32::new(0)).collect();
        std::thread::scope(|scope| {
            for unit in 0..units {
                let (barrier, rounds) = (&barrier, &rounds);
                scope.spawn(move || {
                    for round in 1..=ROUNDS {
                        rounds[unit].store(round, Ordering::Relaxed);
                        (barrier.arrive)(barrier, units as u32);
                        for other in rounds {
                            assert_eq!(other.load(Ordering::Relaxed), round);
                        }
                        (barrier.arrive)(barrier, units as u32);
                    }
                });
            }
        });
        assert_eq!(barrier.arrived.load(Ordering::Relaxed), 0);
        assert_eq!(barrier.sleepers.load(Ordering::Relaxed), 0);
    }
}
