//! Everything built on top of a single search: several attempts, divide and
//! conquer, and choosing a starting layout.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::device::MEDIAN_GATE;

const EMPTY: u32 = u32::MAX;

/// Routing in halves usually makes the circuit deeper. We accept that only if
/// it saves at least this fraction of the cost.
const MARGIN: f64 = 0.05;
use crate::search::{Outcome, Pass, Rng, SWAP_LAYERS, Tails};
use crate::{Circuit, Device, Error};

/// One thing the router decided to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Swap(u32, u32),
    Unit(u32),
    /// A unit run as a BRIDGE through physical qubit `.1` (see
    /// [`crate::TwoQubitUnit::bridge`]).
    Bridge(u32, u32),
}

/// Settings for the search. The defaults go for the lowest SWAP cost and ignore
/// depth. The paper's runs also set `depth_weight: 0.1`.
#[derive(Debug, Clone)]
pub struct Config {
    /// How many branches the beam keeps after each round.
    pub width: usize,
    /// How many moves each branch tries per round.
    pub children: usize,
    /// A branch is dropped once it scores this fraction worse than the best
    /// one, even if the beam has room for it.
    pub tolerance: f64,
    /// The first few units of the lookahead window count at full weight, as if
    /// they were ready to run.
    pub head: usize,
    /// How far the window reaches beyond the head, as a fraction of the
    /// circuit's units (never fewer than 20 or more than 200). The i-th of
    /// these units is weighted `lookahead_weight * lookahead_decay^i`, so units
    /// further ahead matter less.
    pub lookahead_share: f64,
    pub lookahead_weight: f64,
    pub lookahead_decay: f64,
    /// If a branch makes this many SWAPs in a row without running anything, we
    /// stop searching and walk the nearest pending pair together.
    pub stall_limit: usize,
    /// How many SWAPs one layer of two-qubit depth is worth. 0 ignores depth.
    pub depth_weight: f64,
    /// How many shortest paths to compare when a stalled branch is walked
    /// together.
    pub max_paths: usize,
    /// How many times to route. The first attempt under each pricing (see
    /// [`attempts`]) is deterministic. The rest add a little random noise to
    /// the scores of the moves, so that they try different choices.
    pub trials: usize,
    /// The most the noise can add to a move's score, in SWAPs.
    pub noise: f64,
    pub seed: u64,
    /// How many back-and-forth rounds each starting layout gets in layout
    /// refinement.
    pub layout_iterations: usize,
    /// How many refined layouts get a routing with the full beam before one is
    /// picked.
    pub layout_finalists: usize,
    /// How many levels of cutting in half to try (see [`halved`]). 0 always
    /// routes the circuit in one piece.
    pub splits: usize,
    /// A branch may never repeat the SWAP it just made, since that would only
    /// undo it. With this on, it may repeat it once a unit has run in between,
    /// because then going back is a real move.
    pub swap_back: bool,
    /// Price SWAPs the way a later optimisation pass will leave them. Any block
    /// of gates on two qubits compiles to at most three CX, so a SWAP right
    /// next to a unit on the same two qubits adds one CX or none, not three.
    /// Turn this on when such a pass runs after routing.
    pub merge: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            width: 24,
            children: 3,
            tolerance: 0.3,
            head: 4,
            lookahead_share: 0.1,
            lookahead_weight: 0.5,
            lookahead_decay: 0.9,
            stall_limit: 12,
            depth_weight: 0.0,
            max_paths: 4,
            trials: 4,
            noise: 0.3,
            seed: 0,
            layout_iterations: 3,
            layout_finalists: 4,
            swap_back: false,
            merge: false,
            splits: 2,
        }
    }
}

/// A finished routing.
#[derive(Debug, Clone)]
pub struct Routing {
    pub steps: Vec<Step>,
    /// Where each logical qubit sits once the routing is done.
    pub final_layout: Vec<u32>,
    pub swaps: usize,
    /// Two-qubit depth with a SWAP counted as three layers.
    pub depth: f64,
    /// The number being minimised: the cost of the SWAPs, plus how much worse
    /// than typical the edges used by the gates are, plus `depth_weight` times
    /// the depth. With the default settings on a device without error data,
    /// this is the number of SWAPs and BRIDGEs.
    pub objective: f64,
}

impl Routing {
    fn new(outcome: Outcome, depth_weight: f64) -> Self {
        Self {
            swaps: outcome
                .steps
                .iter()
                .filter(|s| matches!(s, Step::Swap(..)))
                .count(),
            objective: outcome.objective(depth_weight),
            final_layout: outcome.layout,
            depth: outcome.depth,
            steps: outcome.steps,
        }
    }
}

/// Routes `circuit`, starting with logical qubit `i` on physical qubit
/// `layout[i]`.
///
/// Normally the answer is the best of the [`attempts`]. The circuit is also
/// routed in two halves ([`halved`]), and that version wins if it is clearly
/// cheaper, or cheaper and no deeper. The caution about depth is there because
/// the halves are searched separately, so the second cannot tuck its gates into
/// the idle time the first left behind.
pub fn route(
    device: &Device,
    circuit: &Circuit,
    layout: &[u32],
    config: &Config,
) -> Result<Routing, Error> {
    let whole = attempts(device, circuit, layout, config)?.swap_remove(0);
    let pays = |halves: &Routing| {
        halves.objective < (1.0 - MARGIN) * whole.objective
            || (halves.objective < whole.objective && halves.depth <= whole.depth)
    };
    Ok(match halved(device, circuit, layout, config)? {
        Some(halves) if pays(&halves) => halves,
        _ => whole,
    })
}

/// Runs all `config.trials` attempts and returns them best first.
///
/// On a device with error data, every second attempt searches as if all edges
/// were equally good, and is then priced on the real device like the others.
/// Steering around bad edges sometimes costs more than it saves, and this way
/// the plain fewest-SWAPs answer is always in the running.
pub fn attempts(
    device: &Device,
    circuit: &Circuit,
    layout: &[u32],
    config: &Config,
) -> Result<Vec<Routing>, Error> {
    let trials: Vec<usize> = (0..config.trials.max(1)).collect();
    attempts_in(device, circuit, layout, config, &trials)
}

/// Runs only the attempts with the given numbers. What an attempt does depends
/// on its number and the seed and nothing else, so the attempts can be computed
/// in separate batches and combined.
pub fn attempts_in(
    device: &Device,
    circuit: &Circuit,
    layout: &[u32],
    config: &Config,
    trials: &[usize],
) -> Result<Vec<Routing>, Error> {
    check(device, circuit, layout)?;
    let uniform = device.uniform();
    let searches: Vec<Pass> = std::iter::once(device)
        .chain(uniform.as_ref())
        .map(|guide| Pass::new(guide, circuit, config, true))
        .collect();
    let dw = config.depth_weight;
    let mut routings: Vec<Routing> = trials
        .par_iter()
        .map(|&t| {
            let mut rng = Rng::new(config.seed.wrapping_add(t as u64));
            let noise = (t >= searches.len() && config.noise > 0.0).then_some(&mut rng);
            let mut outcome =
                searches[t % searches.len()].run(layout, config.width, config.children, noise);
            outcome.cost = measure(device, circuit, layout, &outcome.steps, config.merge).0;
            Routing::new(outcome, dw)
        })
        .collect();
    // Stable, so that ties keep the order of the attempts.
    routings.sort_by(|a, b| a.objective.total_cmp(&b.objective));
    Ok(routings)
}

/// Saves a caller who routes on both a noisy device and its error-free copy
/// from doing the same work twice.
///
/// The noisy device already spends every second attempt searching with
/// error-free prices, so some attempts on the copy would repeat those step for
/// step. This returns the attempt numbers on the copy that are new.
pub fn fresh_on_uniform(config: &Config) -> Vec<usize> {
    let trials = config.trials.max(1);
    (0..trials)
        .filter(|&t| !(t == 0 && trials > 1 || t % 2 == 1 && t >= 3))
        .collect()
}

/// Divide and conquer. Cuts the circuit in two and routes each half with
/// [`route`], the second half starting from wherever the first left the qubits.
/// Each half may be cut again, up to `config.splits` levels deep.
///
/// One search over a long circuit commits early to moves that have to suit all
/// of it. A fresh search for each half is often cheaper.
///
/// Returns `None` when cutting is turned off or there is only one unit.
pub fn halved(
    device: &Device,
    circuit: &Circuit,
    layout: &[u32],
    config: &Config,
) -> Result<Option<Routing>, Error> {
    check(device, circuit, layout)?;
    let (n, half) = (circuit.units.len(), circuit.units.len() / 2);
    if config.splits == 0 || half == 0 {
        return Ok(None);
    }
    let inner = Config {
        splits: config.splits - 1,
        ..config.clone()
    };
    let first = route(device, &circuit.part(0..half), layout, &inner)?;
    let second = route(device, &circuit.part(half..n), &first.final_layout, &inner)?;
    let shift = |step| match step {
        Step::Unit(u) => Step::Unit(u + half as u32),
        Step::Bridge(u, m) => Step::Bridge(u + half as u32, m),
        swap => swap,
    };
    let steps: Vec<Step> = (first.steps.into_iter())
        .chain(second.steps.into_iter().map(shift))
        .collect();
    let (cost, depth) = measure(device, circuit, layout, &steps, config.merge);
    Ok(Some(Routing {
        swaps: first.swaps + second.swaps,
        final_layout: second.final_layout,
        depth,
        objective: cost + config.depth_weight * depth,
        steps,
    }))
}

/// A layout, and the routing the full beam found from it.
pub type Refined = (Vec<u32>, Routing);

/// Chooses a starting layout by trying layouts out with the router itself.
///
/// The idea is the one SABRE uses. Route the circuit forwards from some layout
/// and see where the qubits end up. Route the reversed circuit from there, and
/// you arrive at a layout that suits the start of the circuit better than the
/// one you began with. A few rounds of this improve a layout. These passes use
/// a single greedy branch, so they are quick.
///
/// Each entry of `searches` is one independent search with its own starting
/// layouts. To those we add a greedy placement of our own (see `place`). If
/// `anchor` pins some logical qubits to physical ones (`None` leaves a qubit
/// free), we add a second placement built around the pins. Every second start
/// has ties between SWAPs broken at random, as the noisy routing attempts do.
///
/// The quick passes are only a rough guide. So the `layout_finalists` most
/// promising layouts are then routed with the full beam, and so are the
/// placements exactly as they were built, in case the quick passes misjudged
/// them.
///
/// For each search this returns the best layout with its routing. With an
/// anchor it also returns a second answer chosen from the two placements only,
/// so the caller can weigh the anchored result separately. Work the searches
/// have in common is done once.
pub fn refine_layout(
    device: &Device,
    circuit: &Circuit,
    searches: &[Vec<Vec<u32>>],
    anchor: &[Option<u32>],
    config: &Config,
) -> Result<Vec<(Refined, Option<Refined>)>, Error> {
    if circuit.num_qubits > device.num_qubits() {
        return Err(Error(format!(
            "{} qubits do not fit on {}",
            circuit.num_qubits,
            device.num_qubits()
        )));
    }
    for start in searches.iter().flatten() {
        check(device, circuit, start)?;
    }
    if !anchor.is_empty() {
        let partial: Vec<u32> = anchor.iter().map(|p| p.unwrap_or(EMPTY)).collect();
        check_partial(device, circuit, &partial)?;
    }
    let mut placed = vec![place(device, circuit, &[])];
    if anchor.iter().any(Option::is_some) {
        placed.push(place(device, circuit, anchor));
    }
    // No BRIDGEs in the quick passes. Refinement works by seeing where the
    // SWAPs carry the qubits, and a BRIDGE does not move anything.
    let (forward, backward) = (
        Pass::new(device, circuit, config, true).without_bridges(),
        Pass::new(device, circuit, config, false).without_bridges(),
    );
    let dw = config.depth_weight;
    // On a regular lattice many SWAPs score exactly the same, and always taking
    // the first of them drags a layout off in one direction. So every second
    // start, counted by its position in its search, breaks those ties at
    // random.
    let refine = |&(i, start): &(usize, &Vec<u32>)| {
        let mut rng = Rng::new(config.seed.wrapping_add(i as u64));
        let noisy = i % 2 == 1 && config.noise > 0.0;
        let mut quick =
            |pass: &Pass, start: &[u32]| pass.run(start, 1, 1, noisy.then_some(&mut rng));
        let mut ahead = quick(&forward, start);
        let mut best = (ahead.objective(dw), start.clone());
        for _ in 0..config.layout_iterations {
            let next = quick(&backward, &ahead.layout).layout;
            ahead = quick(&forward, &next);
            if ahead.objective(dw) < best.0 - 1e-12 {
                best = (ahead.objective(dw), next);
            }
        }
        best
    };
    let numbered: Vec<Vec<(usize, &Vec<u32>)>> = (searches.iter())
        .map(|starts| starts.iter().chain(&placed).enumerate().collect())
        .collect();
    let refined = each_once(numbered.iter().flatten().copied(), refine);
    let finalists = |refined: &[(f64, Vec<u32>)], placed: &[Vec<u32>]| {
        let mut finalists: Vec<Vec<u32>> = Vec::new();
        for (_, layout) in sorted_by_cost(refined.to_vec()) {
            if finalists.len() == config.layout_finalists.max(1) {
                break;
            }
            if !finalists.contains(&layout) {
                finalists.push(layout);
            }
        }
        for layout in placed {
            if !finalists.contains(layout) {
                finalists.push(layout.clone());
            }
        }
        finalists
    };
    let settled: Vec<_> = (numbered.iter())
        .map(|starts| {
            let refined: Vec<(f64, Vec<u32>)> =
                starts.iter().map(|start| refined[start].clone()).collect();
            let n = starts.len() - placed.len();
            let pinned = (placed.len() > 1).then(|| finalists(&refined[n..], &placed));
            (finalists(&refined[..=n], &placed[..1]), pinned)
        })
        .collect();
    let full = Pass::new(device, circuit, config, true);
    let layouts =
        (settled.iter()).flat_map(|(found, pinned)| found.iter().chain(pinned.iter().flatten()));
    let routed = each_once(layouts, |layout| {
        Routing::new(full.run(layout, config.width, config.children, None), dw)
    });
    // The first of the cheapest, so that ties keep the order of the finalists.
    let best = |finalists: &Vec<Vec<u32>>| -> Refined {
        let layout = finalists
            .iter()
            .reduce(|a, b| {
                if routed[b].objective < routed[a].objective {
                    b
                } else {
                    a
                }
            })
            .expect("a placement is a finalist");
        (layout.clone(), routed[layout].clone())
    };
    let found = (settled.iter()).map(|(found, pinned)| (best(found), pinned.as_ref().map(best)));
    Ok(found.collect())
}

/// Runs `work` once for every distinct item, in parallel, and returns the
/// results by item.
fn each_once<K, V>(items: impl Iterator<Item = K>, work: impl Fn(&K) -> V + Sync) -> HashMap<K, V>
where
    K: Copy + Eq + std::hash::Hash + Send + Sync,
    V: Send,
{
    let mut seen = HashSet::new();
    let distinct: Vec<K> = items.filter(|&item| seen.insert(item)).collect();
    let made: Vec<V> = distinct.par_iter().map(&work).collect();
    distinct.into_iter().zip(made).collect()
}

/// Builds a layout one qubit at a time, keeping any qubits `anchor` pins.
///
/// The next qubit to place is the one with the most gates to qubits already
/// placed (on a tie, the one that appears earliest in the circuit). It goes on
/// the free physical qubit closest to those partners, counting each partner by
/// the number of gates they share. A qubit with no placed partners starts a new
/// group beside what is already there, or in the middle of the device if
/// nothing is placed yet.
///
/// This is for circuits whose interactions form a chain, a ring or some other
/// sparse graph. It lays them out almost perfectly, which refining random
/// layouts practically never manages on a large device.
fn place(device: &Device, circuit: &Circuit, anchor: &[Option<u32>]) -> Vec<u32> {
    let (n, m) = (device.num_qubits() as u32, circuit.num_qubits);
    let mut partners: Vec<Vec<(u32, u32)>> = vec![Vec::new(); m];
    let mut first = vec![usize::MAX; m];
    for (i, unit) in circuit.units.iter().enumerate() {
        let [a, b] = unit.qubits;
        for (x, y) in [(a, b), (b, a)] {
            first[x as usize] = first[x as usize].min(i);
            match partners[x as usize].iter_mut().find(|(z, _)| *z == y) {
                Some((_, count)) => *count += unit.gates,
                None => partners[x as usize].push((y, unit.gates)),
            }
        }
    }
    let centre = (0..n)
        .min_by_key(|&p| (0..n).map(|q| device.hops(p, q)).sum::<u32>())
        .expect("a device has qubits");
    let mut layout = vec![EMPTY; m];
    let mut free = vec![true; n as usize];
    for (logical, &p) in anchor.iter().enumerate() {
        if let Some(p) = p {
            layout[logical] = p;
            free[p as usize] = false;
        }
    }
    for _ in anchor.iter().flatten().count()..m {
        let pull = |x: usize| -> u32 {
            partners[x]
                .iter()
                .filter(|&&(y, _)| layout[y as usize] != EMPTY)
                .map(|&(_, count)| count)
                .sum()
        };
        let next = (0..m)
            .filter(|&x| layout[x] == EMPTY)
            .max_by_key(|&x| (pull(x), std::cmp::Reverse(first[x]), std::cmp::Reverse(x)))
            .expect("a qubit is left");
        let placed: Vec<u32> = layout.iter().copied().filter(|&p| p != EMPTY).collect();
        let cost = |p: u32| -> (u32, u32) {
            let pulled: u32 = partners[next]
                .iter()
                .filter(|&&(y, _)| layout[y as usize] != EMPTY)
                .map(|&(y, count)| count * device.hops(p, layout[y as usize]))
                .sum();
            let near = placed.iter().map(|&q| device.hops(p, q)).min();
            (pulled, near.unwrap_or_else(|| device.hops(p, centre)))
        };
        let p = (0..n)
            .filter(|&p| free[p as usize])
            .min_by_key(|&p| (cost(p), p))
            .expect("the circuit fits");
        free[p as usize] = false;
        layout[next] = p;
    }
    layout
}

/// Replays `steps` on `device` and returns their cost and depth, counted the
/// same way the search counts them. We need this because a routing found under
/// one set of prices is judged under another, and because two routed halves
/// have to be costed as one circuit.
fn measure(
    device: &Device,
    circuit: &Circuit,
    layout: &[u32],
    steps: &[Step],
    merge: bool,
) -> (f64, f64) {
    let mut tails = Tails::new(device, merge);
    let mut done = vec![false; circuit.units.len()];
    let mut l2p = layout.to_vec();
    let mut p2l = vec![None; device.num_qubits()];
    for (logical, &p) in layout.iter().enumerate() {
        p2l[p as usize] = Some(logical);
    }
    let mut busy = vec![0.0; device.num_qubits()];
    let mut occupy = |p: u32, q: u32, layers: f64| {
        let end = f64::max(busy[p as usize], busy[q as usize]) + layers;
        busy[p as usize] = end;
        busy[q as usize] = end;
    };
    let mut cost = 0.0;
    for &step in steps {
        match step {
            Step::Swap(p, q) => {
                p2l.swap(p as usize, q as usize);
                for x in [p, q] {
                    if let Some(logical) = p2l[x as usize] {
                        l2p[logical] = x;
                    }
                }
                let followed = |u: u32| circuit.succs[u as usize].iter().any(|&s| done[s as usize]);
                let saved = tails.swap(device, p, q, followed).map_or(0.0, |u| {
                    Tails::saved(f64::from(circuit.units[u as usize].gates))
                });
                cost += device.swap_cost(p, q) - saved * device.gate_cost(p, q);
                occupy(p, q, SWAP_LAYERS - saved);
            }
            Step::Unit(u) => {
                let unit = &circuit.units()[u as usize];
                let [a, b] = unit.qubits.map(|l| l2p[l as usize]);
                let merged = tails.unit(device, u, a, b);
                let saved = if merged {
                    Tails::saved(f64::from(unit.gates))
                } else {
                    0.0
                };
                done[u as usize] = true;
                cost += (device.gate_cost(a, b) - MEDIAN_GATE) * f64::from(unit.gates)
                    - saved * device.gate_cost(a, b);
                occupy(a, b, (f64::from(unit.gates) - saved).max(0.0));
            }
            Step::Bridge(u, m) => {
                let [a, b] = circuit.units()[u as usize].qubits.map(|l| l2p[l as usize]);
                tails.clear(device, [a, m, b]);
                done[u as usize] = true;
                cost += device.bridge_cost(a, m, b);
                occupy(a, m, 2.0);
                occupy(m, b, 2.0);
            }
        }
    }
    (cost, busy.into_iter().fold(0.0, f64::max))
}

/// Stable sort by cost, so ties keep the order of the starts.
fn sorted_by_cost(mut items: Vec<(f64, Vec<u32>)>) -> Vec<(f64, Vec<u32>)> {
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    items
}

fn check(device: &Device, circuit: &Circuit, layout: &[u32]) -> Result<(), Error> {
    if layout.contains(&EMPTY) {
        return Err(Error("layout must place every logical qubit".into()));
    }
    check_partial(device, circuit, layout)
}

/// Like [`check`], but qubits may be left unplaced (`EMPTY`).
fn check_partial(device: &Device, circuit: &Circuit, layout: &[u32]) -> Result<(), Error> {
    if layout.len() != circuit.num_qubits {
        return Err(Error(format!(
            "layout has {} qubits, the circuit {}",
            layout.len(),
            circuit.num_qubits
        )));
    }
    let mut used = vec![false; device.num_qubits()];
    for &p in layout.iter().filter(|&&p| p != EMPTY) {
        if p as usize >= used.len() || std::mem::replace(&mut used[p as usize], true) {
            return Err(Error(
                "layout must map logical qubits to distinct physical qubits".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TwoQubitUnit;

    fn line(n: u32) -> Device {
        let edges: Vec<_> = (0..n - 1).map(|p| (p, p + 1, 0.0)).collect();
        Device::new(n as usize, &edges).unwrap()
    }

    fn grid(side: u32) -> Device {
        let mut edges = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let p = r * side + c;
                if c + 1 < side {
                    edges.push((p, p + 1, 0.0));
                }
                if r + 1 < side {
                    edges.push((p, p + side, 0.0));
                }
            }
        }
        Device::new((side * side) as usize, &edges).unwrap()
    }

    /// One single-gate unit per pair. With `wire_order`, each unit depends on
    /// the previous unit on either of its qubits. Without it nothing depends on
    /// anything, as if all the gates commuted.
    fn circuit(n: usize, pairs: &[[u32; 2]], wire_order: bool) -> Circuit {
        let mut last = vec![None; n];
        let mut op_preds = Vec::new();
        for &[a, b] in pairs {
            let deps = if wire_order {
                [last[a as usize], last[b as usize]]
                    .into_iter()
                    .flatten()
                    .collect()
            } else {
                vec![]
            };
            op_preds.push(deps);
            last[a as usize] = Some(op_preds.len() as u32 - 1);
            last[b as usize] = Some(op_preds.len() as u32 - 1);
        }
        let units = pairs
            .iter()
            .map(|&qubits| TwoQubitUnit {
                qubits,
                gates: 1,
                bridge: false,
            })
            .collect();
        let op_unit = (0..pairs.len() as u32).map(Some).collect();
        Circuit::new(n, units, op_preds, op_unit).unwrap()
    }

    /// A grid with random edge errors spread over a factor of about thirty,
    /// like a real device.
    fn noisy_grid(side: u32, seed: u64) -> Device {
        let mut rng = Rng::new(seed);
        let edges: Vec<_> = grid(side)
            .edges()
            .map(|(p, q)| (p, q, 10f64.powf(-3.0 + 1.5 * rng.uniform())))
            .collect();
        Device::new((side * side) as usize, &edges).unwrap()
    }

    fn shuffled(n: u32, seed: u64) -> Vec<u32> {
        let mut rng = Rng::new(seed);
        let mut layout: Vec<u32> = (0..n).collect();
        for i in (1..n as usize).rev() {
            layout.swap(i, rng.below(i as u32 + 1) as usize);
        }
        layout
    }

    fn random_pairs(n: u32, count: usize, seed: u64) -> Vec<[u32; 2]> {
        let mut rng = Rng::new(seed);
        (0..count)
            .map(|_| {
                let a = rng.below(n);
                let b = (a + 1 + rng.below(n - 1)) % n;
                [a, b]
            })
            .collect()
    }

    /// Checks a routing by replaying it: every unit runs exactly once, on
    /// adjacent qubits, after the units it depends on. Returns the final
    /// layout.
    fn replay(device: &Device, circuit: &Circuit, layout: &[u32], routing: &Routing) -> Vec<u32> {
        let mut l2p = layout.to_vec();
        let mut done = vec![false; circuit.units().len()];
        for step in &routing.steps {
            match *step {
                Step::Swap(p, q) => {
                    assert_eq!(device.hops(p, q), 1, "SWAP off the coupling graph");
                    for x in l2p.iter_mut() {
                        if *x == p {
                            *x = q
                        } else if *x == q {
                            *x = p
                        }
                    }
                }
                Step::Unit(u) | Step::Bridge(u, _) => {
                    let unit = circuit.units()[u as usize];
                    let [a, b] = unit.qubits.map(|l| l2p[l as usize]);
                    match *step {
                        Step::Bridge(_, m) => assert!(
                            unit.bridge && device.hops(a, m) == 1 && device.hops(m, b) == 1,
                            "bridge off the coupling graph"
                        ),
                        _ => assert_eq!(device.hops(a, b), 1, "unit on distant qubits"),
                    }
                    assert!(
                        circuit.preds[u as usize].iter().all(|&p| done[p as usize]),
                        "dependency broken"
                    );
                    assert!(
                        !std::mem::replace(&mut done[u as usize], true),
                        "unit ran twice"
                    );
                }
            }
        }
        assert!(done.iter().all(|&d| d), "unit never ran");
        assert_eq!(l2p, routing.final_layout);
        l2p
    }

    #[test]
    fn a_uniform_device_adds_only_fresh_attempts() {
        // `fresh_on_uniform` says which attempts on the error-free copy are
        // new. Check it both ways: every attempt it leaves out matches one the
        // noisy device makes, step for step, and every attempt it keeps does
        // not.
        let (noisy, layout) = (noisy_grid(4, 3), shuffled(16, 2));
        let uniform = noisy.uniform().unwrap();
        let c = circuit(16, &random_pairs(16, 60, 4), true);
        let config = Config::default();
        let steps = |device: &Device, t: usize| {
            attempts_in(device, &c, &layout, &config, &[t]).unwrap()[0]
                .steps
                .clone()
        };
        let made: Vec<_> = (0..config.trials).map(|t| steps(&noisy, t)).collect();
        let fresh = fresh_on_uniform(&config);
        for t in 0..config.trials {
            assert_eq!(made.contains(&steps(&uniform, t)), !fresh.contains(&t));
        }
    }

    #[test]
    fn halves_route_the_whole_circuit_and_never_cost_swaps() {
        // Cutting must still give a complete, valid routing, and `route` should
        // keep the cut only when it is cheaper than one search over the whole
        // circuit.
        let (device, layout) = (grid(5), shuffled(25, 1));
        let config = Config::default();
        let uncut = Config {
            splits: 0,
            ..config.clone()
        };
        for seed in 0..2 {
            let c = circuit(25, &random_pairs(25, 120, seed), true);
            let halves = halved(&device, &c, &layout, &config).unwrap();
            replay(&device, &c, &layout, &halves.expect("it is cut"));
            let whole = route(&device, &c, &layout, &uncut).unwrap();
            let routed = route(&device, &c, &layout, &config).unwrap();
            replay(&device, &c, &layout, &routed);
            assert!(routed.objective <= whole.objective);
        }
    }

    #[test]
    fn a_swap_is_undone_once_a_gate_has_run() {
        // On a line, running (0, 2) takes one SWAP, and the units after it want
        // the qubits back where they were. Swapping the same edge back, once a
        // gate has run, makes two SWAPs in all. Without that option the search
        // has to go round another way, which makes three.
        let mut c = circuit(3, &[[0, 2], [0, 1], [1, 2], [0, 1], [1, 2]], true);
        c.units.iter_mut().for_each(|unit| unit.gates = 2);
        let swaps = |swap_back| {
            let config = Config {
                swap_back,
                trials: 1,
                splits: 0,
                ..Config::default()
            };
            route(&line(3), &c, &[0, 1, 2], &config).unwrap().swaps
        };
        assert_eq!((swaps(false), swaps(true)), (3, 2));
    }

    #[test]
    fn commuting_gates_save_a_swap() {
        // Qubit 0 sits at the end of a line and meets qubits 3, 1 and 2 in that
        // order. In the written order that takes three SWAPs, which is the
        // optimum (checked by exhaustive search). If the gates commute, two are
        // enough.
        let (device, layout) = (line(4), [0, 1, 2, 3]);
        let pairs = [[0, 3], [0, 1], [0, 2]];
        let config = Config {
            trials: 1,
            ..Config::default()
        };
        let ordered = route(&device, &circuit(4, &pairs, true), &layout, &config).unwrap();
        let free = route(&device, &circuit(4, &pairs, false), &layout, &config).unwrap();
        assert_eq!((ordered.swaps, free.swaps), (3, 2));
    }

    #[test]
    fn a_swap_merges_with_the_gate_before_it() {
        // On a line 0-1-2, qubits 0 and 1 interact, and then 0 has to meet 2.
        // Either SWAP gets it there. The SWAP on 0 and 1 forms one block with
        // their gate, two CX where there would be four, so it costs a third of
        // a SWAP.
        let (c, layout) = (circuit(3, &[[0, 1], [0, 2]], true), [0, 1, 2]);
        let config = |merge| Config {
            trials: 1,
            merge,
            ..Config::default()
        };
        let apart = route(&line(3), &c, &layout, &config(false)).unwrap();
        let merged = route(&line(3), &c, &layout, &config(true)).unwrap();
        assert_eq!(merged.steps[1], Step::Swap(0, 1));
        assert!(
            (apart.objective - 1.0).abs() < 1e-9 && (merged.objective - 1.0 / 3.0).abs() < 1e-9
        );
    }

    #[test]
    fn a_swap_merges_with_a_gate_that_can_run_last() {
        // On a line 0-1-2-3 the three gates on neighbours commute and all run
        // at once. Then 0 has to meet 2. Whichever SWAP does that, it comes
        // after a gate on its own two qubits and then another gate on one of
        // them. It still merges with the first gate, which is moved to run
        // after the second.
        let pairs = [[0, 1], [1, 2], [2, 3], [0, 2]];
        let (c, layout) = (circuit(4, &pairs, false), [0, 1, 2, 3]);
        let config = Config {
            trials: 1,
            merge: true,
            ..Config::default()
        };
        let merged = route(&line(4), &c, &layout, &config).unwrap();
        assert!((merged.objective - 1.0 / 3.0).abs() < 1e-9);
        let swap = merged
            .steps
            .iter()
            .position(|s| matches!(s, Step::Swap(..)));
        let partner = match merged.steps[swap.unwrap()] {
            Step::Swap(p, q) => pairs.iter().position(|&pair| pair == [p, q]),
            _ => unreachable!(),
        };
        assert_eq!(
            merged.steps[swap.unwrap() - 1],
            Step::Unit(partner.unwrap() as u32)
        );
    }

    #[test]
    fn a_bridge_keeps_a_good_layout() {
        // On a line 0-1-2, a gate between the two ends sits among gates on both
        // edges. A SWAP for it spoils the layout for the gates that follow (two
        // SWAPs in all). A BRIDGE through qubit 1 costs as much as one SWAP and
        // leaves the layout alone.
        let pairs = [[0, 1], [1, 2], [0, 2], [0, 1], [1, 2]];
        let config = Config {
            trials: 1,
            ..Config::default()
        };
        let mut c = circuit(3, &pairs, true);
        let swapped = route(&line(3), &c, &[0, 1, 2], &config).unwrap();
        c.units.iter_mut().for_each(|unit| unit.bridge = true);
        let bridged = route(&line(3), &c, &[0, 1, 2], &config).unwrap();
        assert_eq!((swapped.objective, bridged.objective), (2.0, 1.0));
        assert_eq!(bridged.steps[2], Step::Bridge(2, 1));
    }

    #[test]
    fn swaps_avoid_a_noisy_edge() {
        // A square with one bad edge, 0-1. Bringing qubits 1 and 3 together
        // should go by way of qubit 2, and the gate should not land on the bad
        // edge.
        let device =
            Device::new(4, &[(0, 1, 0.1), (1, 2, 1e-3), (2, 3, 1e-3), (3, 0, 1e-3)]).unwrap();
        let routing = route(
            &device,
            &circuit(4, &[[1, 3]], true),
            &[0, 1, 2, 3],
            &Config::default(),
        )
        .unwrap();
        assert_eq!(routing.swaps, 1);
        assert!(
            !routing
                .steps
                .iter()
                .any(|s| matches!(s, Step::Swap(p, q) if *p == 0 || *q == 0))
        );
    }

    #[test]
    fn gates_meet_on_good_edges() {
        // A square 0-1-2-3-0 with the two qubits on 1 and 3. A SWAP on the
        // excellent edge 1-2 is the cheapest SWAP, but it leaves the gate on
        // the bad edge 2-3. A SWAP on either median edge at qubit 0 costs a
        // little more and puts the gate on a median edge, for an objective of
        // exactly 1. Even a single greedy branch has to get this right, so the
        // score itself must price the gate's edge.
        let edges = [(1, 2, 0.0025), (2, 3, 0.05), (3, 0, 0.005), (0, 1, 0.005)];
        let device = Device::new(4, &edges).unwrap();
        let greedy = Config {
            width: 1,
            children: 1,
            trials: 1,
            ..Config::default()
        };
        let routing = route(
            &device,
            &circuit(4, &[[1, 3]], true),
            &[0, 1, 2, 3],
            &greedy,
        )
        .unwrap();
        assert!(
            (routing.objective - 1.0).abs() < 1e-9,
            "objective {}",
            routing.objective
        );
    }

    #[test]
    fn noise_aware_routing_is_never_worse_than_uniform() {
        // Two rounds of a ring of gates (as in circular ansatz circuits), laid
        // out row by row so that the ring wraps from one row to the next.
        // Steering around bad edges can cost more than it saves. But the
        // error-free search's answer is always among the attempts, so
        // noise-aware routing should never come out worse than it.
        let ring: Vec<[u32; 2]> = std::iter::once([15, 0])
            .chain((0..15).map(|i| [i, i + 1]))
            .collect();
        let c = circuit(16, &ring.repeat(2), true);
        let (config, layout): (_, Vec<u32>) = (Config::default(), (0..16).collect());
        for seed in 0..16 {
            let device = noisy_grid(4, seed);
            let aware = route(&device, &c, &layout, &config).unwrap();
            let uniform = route(&grid(4), &c, &layout, &config).unwrap();
            let price = |r: &Routing| measure(&device, &c, &layout, &r.steps, false).0;
            assert!((price(&aware) - aware.objective).abs() < 1e-9);
            assert!(
                aware.objective <= price(&uniform) + 1e-9,
                "seed {seed}: {} > {}",
                aware.objective,
                price(&uniform)
            );
        }
    }

    #[test]
    fn a_placement_keeps_its_anchor() {
        let c = circuit(16, &random_pairs(16, 40, 3), true);
        let anchor: Vec<Option<u32>> = (0..16).map(|l| (l % 3 == 0).then_some(15 - l)).collect();
        let layout = place(&grid(4), &c, &anchor);
        check(&grid(4), &c, &layout).unwrap();
        for (logical, fixed) in anchor.iter().enumerate() {
            assert!(fixed.is_none_or(|p| layout[logical] == p));
        }
    }

    #[test]
    fn random_circuits_route_validly() {
        // The basic promise: whatever the settings, the result is a valid
        // routing. Tried on a full device and on one with qubits to spare, with
        // the gates in written order and free to commute, and with each option
        // that changes which steps the search may take.
        let settings = [
            (true, false, false, false),
            (false, false, false, false),
            (true, true, false, false),
            (false, false, true, false),
            (true, true, true, true),
        ];
        for (device, qubits) in [(grid(4), 16), (grid(5), 12)] {
            for seed in 0..3 {
                let pairs = random_pairs(qubits, 60, seed);
                let mut layout = shuffled(device.num_qubits() as u32, seed);
                layout.truncate(qubits as usize);
                for (wire_order, bridge, merge, swap_back) in settings {
                    let mut c = circuit(qubits as usize, &pairs, wire_order);
                    c.units.iter_mut().for_each(|unit| unit.bridge = bridge);
                    let config = Config {
                        seed,
                        merge,
                        swap_back,
                        ..Config::default()
                    };
                    let routing = route(&device, &c, &layout, &config).unwrap();
                    replay(&device, &c, &layout, &routing);
                    let swaps = routing
                        .steps
                        .iter()
                        .filter(|s| matches!(s, Step::Swap(..)))
                        .count();
                    assert_eq!(swaps, routing.swaps);
                }
            }
        }
    }

    #[test]
    fn depth_weight_trades_swaps_for_depth() {
        let (device, layout): (_, Vec<u32>) = (grid(4), (0..16).collect());
        let total = |depth_weight| {
            let config = Config {
                depth_weight,
                ..Config::default()
            };
            (0..6).fold((0, 0.0), |(swaps, depth), seed| {
                let c = circuit(16, &random_pairs(16, 80, seed), false);
                let r = route(&device, &c, &layout, &config).unwrap();
                (swaps + r.swaps, depth + r.depth)
            })
        };
        let ((swaps_off, depth_off), (swaps_on, depth_on)) = (total(0.0), total(0.2));
        assert!(
            swaps_off <= swaps_on && depth_on < depth_off,
            "{swaps_off} {depth_off} {swaps_on} {depth_on}"
        );
    }

    #[test]
    fn refinement_is_the_same_from_the_same_seed() {
        // Half the starts break ties at random. Each has a seed of its own, so
        // the result must not depend on the order the threads happen to run in.
        let device = grid(4);
        let c = circuit(16, &random_pairs(16, 60, 3), true);
        let starts: Vec<Vec<u32>> = (0..8).map(|seed| shuffled(16, seed)).collect();
        let found = |seed| {
            let config = Config {
                seed,
                ..Config::default()
            };
            refine_layout(&device, &c, std::slice::from_ref(&starts), &[], &config)
                .unwrap()
                .remove(0)
                .0
        };
        let (first, again) = (found(1), found(1));
        assert_eq!((first.0, first.1.steps), (again.0, again.1.steps));
    }

    #[test]
    fn searches_settle_as_they_would_alone() {
        // Several searches in one call must give the same answers as each one
        // alone, even though they share work. The two searches here have
        // different numbers of starts, so the shared placements land on an odd
        // position in one (ties broken at random) and an even position in the
        // other (ties broken in order).
        let device = grid(4);
        let c = circuit(16, &random_pairs(16, 60, 3), true);
        let searches: Vec<Vec<Vec<u32>>> = (0..2)
            .map(|search| {
                (0..5 + search)
                    .map(|seed| shuffled(16, 10 * search + seed))
                    .collect()
            })
            .collect();
        let anchor: Vec<Option<u32>> = (0..16).map(|q| (q < 2).then_some(q)).collect();
        let config = Config::default();
        let settle = |searches: &[Vec<Vec<u32>>]| -> Vec<Vec<(Vec<u32>, Vec<Step>)>> {
            let found = refine_layout(&device, &c, searches, &anchor, &config).unwrap();
            let steps = |(layout, routing): Refined| (layout, routing.steps);
            (found.into_iter())
                .map(|(found, pinned)| {
                    [Some(found), pinned]
                        .into_iter()
                        .flatten()
                        .map(steps)
                        .collect()
                })
                .collect()
        };
        let alone: Vec<_> = (searches.iter())
            .flat_map(|search| settle(std::slice::from_ref(search)))
            .collect();
        assert_eq!(settle(&searches), alone);
    }

    #[test]
    fn refinement_finds_a_better_start() {
        // Logical qubits 0 and 5 interact again and again but start at opposite
        // ends of a line. A refined layout should put them side by side, and
        // come with a valid routing from it.
        let device = line(6);
        let pairs: Vec<[u32; 2]> = (0..6).flat_map(|_| [[0, 5], [1, 2], [3, 4]]).collect();
        let c = circuit(6, &pairs, true);
        let given: Vec<u32> = (0..6).collect();
        let config = Config::default();
        let (refined, found) = refine_layout(&device, &c, &[vec![given.clone()]], &[], &config)
            .unwrap()
            .remove(0)
            .0;
        replay(&device, &c, &refined, &found);
        let mut sorted = refined.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, given, "not a permutation");
        let before = route(&device, &c, &given, &config).unwrap();
        let after = route(&device, &c, &refined, &config).unwrap();
        assert!(
            after.swaps < before.swaps,
            "{} !< {}",
            after.swaps,
            before.swaps
        );
    }
}
