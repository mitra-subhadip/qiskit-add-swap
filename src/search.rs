//! The beam search itself: one pass over the circuit, forwards or (for layout
//! refinement) backwards.
//!
//! A branch is a partial routing. Every round, each branch runs whatever it
//! can, then picks its few most promising moves and becomes one child per move.
//! The best children across all branches go on to the next round.
//!
//! Two scores are involved, and the difference matters:
//!
//! * A branch ranks its own moves with a *local* score, which looks at the
//!   units that branch is waiting for.
//! * Children of different branches are compared with a *global* score over one
//!   window of the circuit, the same window for all of them. Units a branch has
//!   already run count as zero there.
//!
//! If each branch were scored on its own remaining work, a branch that had just
//! run a unit would move on to harder ones and suddenly look worse than a
//! branch that had not. The shared window takes away that penalty for making
//! progress.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::device::{MEDIAN_GATE, RoutingCost};
use crate::router::{Config, Step};
use crate::{Circuit, Device};

/// A SWAP is three two-qubit gates, so it keeps its qubits busy for three
/// layers.
pub(crate) const SWAP_LAYERS: f64 = 3.0;
const EMPTY: u32 = u32::MAX;
/// Limits on how many units the window looks ahead, beyond its head. They come
/// from experiments on QFT, QUBIKOS and MQT Bench circuits of 440 to 5000
/// units. With fewer than 20 the search is too short-sighted. With more than
/// 200, large QFTs came out both worse and slower.
const LOOKAHEAD: std::ops::RangeInclusive<usize> = 20..=200;

/// SplitMix64, a tiny random number generator. Good enough for score noise and
/// for tests.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }

    /// Uniform in `[0, 1)`.
    pub(crate) fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    #[cfg(test)]
    pub(crate) fn below(&mut self, n: u32) -> u32 {
        (self.next_u64() % u64::from(n)) as u32
    }
}

/// The result of a pass.
pub(crate) struct Outcome {
    pub steps: Vec<Step>,
    pub layout: Vec<u32>,
    /// The cost of the SWAPs, plus how much worse than typical the gates' edges
    /// were.
    pub cost: f64,
    pub depth: f64,
}

impl Outcome {
    pub(crate) fn objective(&self, depth_weight: f64) -> f64 {
        self.cost + depth_weight * self.depth
    }
}

/// A circuit set up for one pass, with everything the search needs worked out
/// in advance.
///
/// The units are sorted into roughly the order the pass will reach them (by
/// earliest possible layer). From here on a unit is known by its *position* in
/// that order, not by its number in the circuit. A backward pass uses the
/// reversed order and reversed dependencies, and is otherwise the same.
pub(crate) struct Pass<'a> {
    device: &'a Device,
    config: &'a Config,
    unit: Vec<u32>,
    qubits: Vec<[u32; 2]>,
    gates: Vec<f64>,
    /// Layers still to come from each position onwards (see `Circuit::tails`).
    tail: Vec<f64>,
    /// How many dependencies each position is waiting on at the start.
    need: Vec<u32>,
    /// The positions that are waiting on each position.
    release: Vec<Vec<u32>>,
    /// The weight of the first, second, third unit and so on in the shared
    /// window.
    window: Vec<f64>,
    /// One distance table per unit size that occurs in the circuit, and which
    /// table each position uses. The size matters because the more gates a unit
    /// has, the more a good final edge is worth.
    meet: Vec<RoutingCost>,
    meet_of: Vec<usize>,
    /// What [`Pass::starts`] works from. For each of a unit's two qubits: the
    /// previous unit on that qubit and the partner it met there, but only if
    /// that was the partner's very last unit.
    before: Vec<[Option<(u32, u32)>; 2]>,
    /// The device's edges in a fixed order, and for each qubit its neighbours
    /// with the index of the connecting edge in `edges`.
    edges: Vec<(u32, u32)>,
    incident: Vec<Vec<(u32, u32)>>,
    /// Whether the unit at each position can run as a BRIDGE.
    bridge: Vec<bool>,
}

/// Bookkeeping for `Config::merge`. It remembers the last thing that happened
/// on each edge, so we can tell when a SWAP and a unit will end up in the same
/// two-qubit block.
///
/// Any block of gates on two qubits compiles to at most three CX, so a SWAP
/// directly before or after a unit on the same pair is nearly free. "Directly
/// before" means what it says. "After" is more generous: other units may have
/// run on either qubit in between, as long as neither qubit has moved and
/// nothing that depends on the unit has run. In that case the unit can be
/// delayed until just before the SWAP without breaking any dependency, so we
/// count the two as merged and write the unit out there.
#[derive(Clone)]
pub(crate) struct Tails {
    last: Vec<u32>,
    merge: bool,
}

// An entry of `Tails::last` is one of these two, or a unit's number plus one.
const NOTHING: u32 = 0;
const SWAPPED: u32 = u32::MAX;

impl Tails {
    pub(crate) fn new(device: &Device, merge: bool) -> Self {
        Tails {
            last: vec![NOTHING; if merge { device.num_links() } else { 0 }],
            merge,
        }
    }

    /// How many CX merging a SWAP into a unit saves. Apart, they take the
    /// unit's CX (three at most) and three for the SWAP. Together they take two
    /// CX if the unit was a single gate and three otherwise. That is a saving
    /// of two for units of one or two gates and three for larger ones.
    pub(crate) fn saved(gates: f64) -> f64 {
        if gates >= 3.0 { 3.0 } else { 2.0 }
    }

    /// The unit a SWAP on `p` and `q` would merge with, if any. `followed(u)`
    /// must say whether anything that depends on unit `u` has already run.
    pub(crate) fn before_swap(
        &self,
        device: &Device,
        p: u32,
        q: u32,
        followed: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        if !self.merge {
            return None;
        }
        let unit = self.last[device.link(p, q)];
        (unit != NOTHING && unit != SWAPPED && !followed(unit - 1)).then(|| unit - 1)
    }

    /// Records a SWAP on `p` and `q`. Returns the unit it merged with, if any.
    pub(crate) fn swap(
        &mut self,
        device: &Device,
        p: u32,
        q: u32,
        followed: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        let before = self.before_swap(device, p, q, followed);
        self.clear(device, [p, q]);
        if self.merge && before.is_none() {
            self.last[device.link(p, q)] = SWAPPED;
        }
        before
    }

    /// Records unit `unit` running on `p` and `q`. Returns true if it merged
    /// with a SWAP made just before it.
    pub(crate) fn unit(&mut self, device: &Device, unit: u32, p: u32, q: u32) -> bool {
        if !self.merge {
            return false;
        }
        let link = device.link(p, q);
        let swapped = self.last[link] == SWAPPED;
        // An earlier SWAP touching either qubit now has a unit after it, so it
        // can no longer merge with anything.
        for x in [p, q] {
            for &y in device.neighbours(x) {
                let other = device.link(x, y);
                if self.last[other] == SWAPPED {
                    self.last[other] = NOTHING;
                }
            }
        }
        if !swapped {
            self.last[link] = unit + 1;
        }
        swapped
    }

    /// Forgets everything on the edges around `qubits`. Called when what sat
    /// there has moved away.
    pub(crate) fn clear<const N: usize>(&mut self, device: &Device, qubits: [u32; N]) {
        if self.merge {
            for x in qubits {
                for &y in device.neighbours(x) {
                    self.last[device.link(x, y)] = NOTHING;
                }
            }
        }
    }
}

/// A copy-on-write vector, stored in chunks that clones share until one of them
/// writes to a chunk.
///
/// Every child branch starts as a clone of its parent and then changes the
/// state of a handful of units. With plain vectors, copying the state of every
/// unit for every child would take longer than the search itself.
#[derive(Clone, PartialEq)]
struct Shared<T>(Vec<Rc<[T; CHUNK]>>);

const CHUNK: usize = 256;

impl<T: Copy + Default> Shared<T> {
    fn new(values: &[T]) -> Self {
        let chunk = |part: &[T]| {
            let mut chunk = [T::default(); CHUNK];
            chunk[..part.len()].copy_from_slice(part);
            Rc::new(chunk)
        };
        Self(values.chunks(CHUNK).map(chunk).collect())
    }
}

impl<T> std::ops::Index<usize> for Shared<T> {
    type Output = T;

    fn index(&self, i: usize) -> &T {
        &self.0[i / CHUNK][i % CHUNK]
    }
}

impl<T: Clone> std::ops::IndexMut<usize> for Shared<T> {
    fn index_mut(&mut self, i: usize) -> &mut T {
        &mut Rc::make_mut(&mut self.0[i / CHUNK])[i % CHUNK]
    }
}

/// A move a branch can make: a SWAP on two physical qubits, or running the unit
/// at a position as a BRIDGE through a physical qubit.
#[derive(Clone, Copy)]
enum Move {
    Swap(u32, u32),
    Bridge(u32, u32),
}

/// The stretch of the circuit all branches are compared on in one round, with a
/// weight for each position.
struct Window {
    range: std::ops::Range<usize>,
    weight: Vec<f64>,
}

impl Window {
    fn contains(&self, pos: u32) -> bool {
        self.range.contains(&(pos as usize))
    }

    fn weight(&self, pos: usize) -> f64 {
        self.weight[pos - self.range.start]
    }
}

/// One pending unit from one branch's point of view: where its two qubits will
/// set out from (see [`Pass::starts`]), how much it counts in the local score,
/// and what bringing them together costs right now.
struct Term {
    pos: u32,
    starts: [[u32; 2]; 2],
    weight: f64,
    now: f64,
}

/// Working buffers for [`Pass::candidates`], reused from branch to branch to
/// avoid allocating.
#[derive(Default)]
struct Scratch {
    /// The pending units the branch sees (see [`Pass::view`]).
    terms: Vec<Term>,
    /// The candidate moves with their scores. Only the best few are sorted to
    /// the front.
    ranked: Vec<(f64, Move)>,
    /// Marks the physical qubits that ready units sit on.
    near: Vec<bool>,
    /// One entry per edge. `None` means a SWAP there is not worth trying.
    /// Otherwise it is how much that SWAP would change the total distance of
    /// the pending units.
    change: Vec<Option<f64>>,
}

/// A branch's history of steps, as a linked list with one node per round.
/// Children share their parent's history instead of copying it.
struct Segment {
    parent: Option<Rc<Segment>>,
    steps: Vec<Step>,
}

#[derive(Clone)]
struct Branch {
    l2p: Vec<u32>,
    p2l: Vec<u32>,
    done: Shared<bool>,
    /// A hash of where the qubits are and which units are done, updated in
    /// place as the branch changes. Two branches that reached the same state by
    /// different routes have the same key, which makes duplicates cheap to
    /// spot.
    key: u64,
    need: Shared<u32>,
    /// The positions whose dependencies are all done, in order.
    front: Vec<u32>,
    /// First position not yet run.
    cursor: usize,
    executed: usize,
    cost: f64,
    /// Layer at which each physical qubit is next free.
    busy: Vec<f64>,
    depth: f64,
    /// SWAPs since a unit last ran.
    idle: usize,
    /// The edge swapped last. Swapping it again straight away would only undo
    /// the move, so the branch may not (but see `Config::swap_back`).
    last_swap: Option<(u32, u32)>,
    /// Whether a unit has run since the last SWAP.
    ran_since_swap: bool,
    tails: Tails,
    history: Option<Rc<Segment>>,
    steps: Vec<Step>,
    score: f64,
}

impl Branch {
    fn freeze(&mut self) {
        if !self.steps.is_empty() {
            let steps = std::mem::take(&mut self.steps);
            self.history = Some(Rc::new(Segment {
                parent: self.history.take(),
                steps,
            }));
        }
    }

    fn into_steps(mut self) -> Vec<Step> {
        self.freeze();
        let mut chunks = Vec::new();
        let mut node = self.history.as_deref();
        while let Some(segment) = node {
            chunks.push(&segment.steps);
            node = segment.parent.as_deref();
        }
        let steps: Vec<Step> = chunks.into_iter().rev().flatten().copied().collect();
        // With `merge`, a unit that merged with a later SWAP was written out a
        // second time, just before that SWAP. Keep only the last copy of each
        // unit.
        let mut seen = HashSet::new();
        let mut keep: Vec<bool> = (steps.iter().rev())
            .map(|step| !matches!(step, Step::Unit(unit) if !seen.insert(*unit)))
            .collect();
        keep.reverse();
        (steps.into_iter().zip(keep))
            .filter_map(|(step, keep)| keep.then_some(step))
            .collect()
    }
}

/// The mixing step of SplitMix64. It scrambles `x` into a well-spread 64-bit
/// value.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The part of a branch's key that says logical qubit `logical` is on physical
/// qubit `physical`. Parts are combined with XOR, so XORing one in a second
/// time takes it out again.
fn placed(logical: u32, physical: u32) -> u64 {
    mix(u64::from(logical) << 32 | u64::from(physical))
}

/// The part of a branch's key that says the unit at `pos` is done.
fn finished(pos: u32) -> u64 {
    mix(1 << 63 | u64::from(pos))
}

/// A branch's key worked out from scratch. Used for the first branch, and in
/// debug builds to check the keys that are updated in place.
fn key_of(b: &Branch, size: usize) -> u64 {
    let layout = b.l2p.iter().enumerate().map(|(l, &p)| placed(l as u32, p));
    let done = (0..size as u32)
        .filter(|&pos| b.done[pos as usize])
        .map(finished);
    layout.chain(done).fold(0, |key, part| key ^ part)
}

/// The layers it takes to bring together two qubits `hops` apart, if both move
/// towards each other at once.
fn meet_layers(hops: u32) -> f64 {
    SWAP_LAYERS * f64::from(hops / 2)
}

impl<'a> Pass<'a> {
    pub(crate) fn new(
        device: &'a Device,
        circuit: &Circuit,
        config: &'a Config,
        forward: bool,
    ) -> Self {
        let count = circuit.units.len();
        let layers = circuit.layers(forward);
        let tails = circuit.tails(forward);
        let mut order: Vec<u32> = (0..count as u32).collect();
        if forward {
            order.sort_by_key(|&u| (layers[u as usize], u));
        } else {
            order.sort_by_key(|&u| (layers[u as usize], std::cmp::Reverse(u)));
        }
        let mut position = vec![0; count];
        for (pos, &u) in order.iter().enumerate() {
            position[u as usize] = pos as u32;
        }
        let (deps, rdeps) = if forward {
            (&circuit.preds, &circuit.succs)
        } else {
            (&circuit.succs, &circuit.preds)
        };
        let lookahead = (config.lookahead_share * count as f64)
            .round()
            .clamp(*LOOKAHEAD.start() as f64, *LOOKAHEAD.end() as f64)
            as usize;
        let window = (0..config.head + lookahead)
            .map(|rank| match rank.checked_sub(config.head) {
                None => 1.0,
                Some(k) => config.lookahead_weight * config.lookahead_decay.powi(k as i32),
            })
            .collect();
        // Fill in `before`. When a unit is the last one for one of its qubits
        // but not for the other, the other qubit is the one that carries on,
        // and its next trip starts from beside the partner it has just left.
        let mut ahead = vec![0u32; circuit.num_qubits];
        for unit in &circuit.units {
            for x in unit.qubits {
                ahead[x as usize] += 1;
            }
        }
        let mut last: Vec<Option<(u32, u32)>> = vec![None; circuit.num_qubits];
        let before = order
            .iter()
            .enumerate()
            .map(|(pos, &u)| {
                let [x, y] = circuit.units[u as usize].qubits;
                let prev = [last[x as usize], last[y as usize]];
                ahead[x as usize] -= 1;
                ahead[y as usize] -= 1;
                let (ax, ay) = (ahead[x as usize], ahead[y as usize]);
                last[x as usize] = (ay == 0 && ax > 0).then_some((pos as u32, y));
                last[y as usize] = (ax == 0 && ay > 0).then_some((pos as u32, x));
                prev
            })
            .collect();
        let mut edges: Vec<(u32, u32)> = device.edges().collect();
        edges.sort_unstable();
        let mut incident = vec![Vec::new(); device.num_qubits()];
        for (edge, &(p, q)) in edges.iter().enumerate() {
            incident[p as usize].push((q, edge as u32));
            incident[q as usize].push((p, edge as u32));
        }
        let mut counts: Vec<u32> = circuit.units.iter().map(|u| u.gates).collect();
        counts.sort_unstable();
        counts.dedup();
        Self {
            device,
            config,
            meet: counts.iter().map(|&g| device.meet_costs(g)).collect(),
            meet_of: order
                .iter()
                .map(|&u| {
                    counts
                        .binary_search(&circuit.units[u as usize].gates)
                        .expect("counted")
                })
                .collect(),
            qubits: order
                .iter()
                .map(|&u| circuit.units[u as usize].qubits)
                .collect(),
            gates: order
                .iter()
                .map(|&u| f64::from(circuit.units[u as usize].gates))
                .collect(),
            tail: order.iter().map(|&u| tails[u as usize]).collect(),
            need: order
                .iter()
                .map(|&u| deps[u as usize].len() as u32)
                .collect(),
            release: order
                .iter()
                .map(|&u| {
                    rdeps[u as usize]
                        .iter()
                        .map(|&r| position[r as usize])
                        .collect()
                })
                .collect(),
            bridge: order
                .iter()
                .map(|&u| circuit.units[u as usize].bridge)
                .collect(),
            unit: order,
            window,
            before,
            edges,
            incident,
        }
    }

    /// Turns BRIDGEs off for this pass.
    pub(crate) fn without_bridges(mut self) -> Self {
        self.bridge.fill(false);
        self
    }

    /// Runs the search from `layout`, where `layout[i]` is the physical qubit
    /// of logical qubit `i`. The beam keeps `width` branches, and each tries
    /// `children` moves per round. With `noise`, every move's local score gets
    /// a random bump of up to `config.noise`.
    pub(crate) fn run(
        &self,
        layout: &[u32],
        width: usize,
        children: usize,
        mut noise: Option<&mut Rng>,
    ) -> Outcome {
        let size = self.unit.len();
        let mut p2l = vec![EMPTY; self.device.num_qubits()];
        for (logical, &physical) in layout.iter().enumerate() {
            p2l[physical as usize] = logical as u32;
        }
        let mut root = Branch {
            l2p: layout.to_vec(),
            p2l,
            done: Shared::new(&vec![false; size]),
            need: Shared::new(&self.need),
            front: (0..size as u32)
                .filter(|&pos| self.need[pos as usize] == 0)
                .collect(),
            cursor: 0,
            executed: 0,
            cost: 0.0,
            busy: vec![0.0; self.device.num_qubits()],
            depth: 0.0,
            idle: 0,
            last_swap: None,
            ran_since_swap: false,
            tails: Tails::new(self.device, self.config.merge),
            history: None,
            steps: Vec::new(),
            score: 0.0,
            key: 0,
        };
        root.key = key_of(&root, size);
        self.cascade(&mut root);

        let mut beam = vec![root];
        let mut scratch = Scratch::default();
        while let Some(c0) = beam
            .iter()
            .filter(|b| b.executed < size)
            .map(|b| b.cursor)
            .min()
        {
            let window = self.window_at(c0);
            // With one branch and one move per branch there is nothing to
            // compare, so the global score is skipped.
            let scored = beam.len() * children > 1;
            let mut pool = Vec::with_capacity(beam.len() * children);
            for mut branch in beam {
                branch.freeze();
                let stuck = branch.executed == size || branch.idle >= self.config.stall_limit;
                let noise = noise.as_deref_mut();
                if !stuck && self.candidates(&branch, &window, children, noise, &mut scratch) {
                    let moves = &scratch.ranked[..scratch.ranked.len().min(children)];
                    let (&(_, last), rest) = moves.split_last().expect("a branch tries a move");
                    let known = scored.then_some(&scratch.terms[..]);
                    for &(_, step) in rest {
                        pool.push(self.child(branch.clone(), step, &window, known));
                    }
                    pool.push(self.child(branch, last, &window, known));
                    continue;
                }
                if branch.executed < size {
                    self.force(&mut branch);
                }
                if scored {
                    self.view(&branch, &window, &mut scratch.terms);
                    branch.score =
                        branch.cost + self.heuristic(&branch, &window, &scratch.terms, None);
                }
                pool.push(branch);
            }
            beam = self.select(pool, width);
        }
        let best = beam
            .into_iter()
            .min_by(|a, b| {
                let key = |x: &Branch| x.cost + self.config.depth_weight * x.depth;
                key(a).total_cmp(&key(b))
            })
            .expect("the beam is never empty");
        Outcome {
            layout: best.l2p.clone(),
            cost: best.cost,
            depth: best.depth,
            steps: best.into_steps(),
        }
    }

    /// Picks the survivors of a round: the best `width` branches, leaving out
    /// copies of a state already kept and anything too far behind the leader.
    fn select(&self, pool: Vec<Branch>, width: usize) -> Vec<Branch> {
        let mut order: Vec<usize> = (0..pool.len()).collect();
        order.sort_by(|&i, &j| pool[i].score.total_cmp(&pool[j].score));
        let best = pool[order[0]].score;
        let limit = best + self.config.tolerance * best.abs() + 1e-9;
        let mut seen: HashMap<u64, usize> = HashMap::new();
        let mut kept = Vec::with_capacity(width);
        for i in order {
            let branch = &pool[i];
            debug_assert_eq!(branch.key, key_of(branch, self.unit.len()));
            if kept.len() == width || branch.score > limit {
                break;
            }
            let same = |&j: &usize| pool[j].p2l == branch.p2l && pool[j].done == branch.done;
            if !seen.get(&branch.key).is_some_and(same) {
                seen.entry(branch.key).or_insert(i);
                kept.push(i);
            }
        }
        let mut pool: Vec<Option<Branch>> = pool.into_iter().map(Some).collect();
        kept.into_iter()
            .map(|i| pool[i].take())
            .collect::<Option<_>>()
            .expect("kept once")
    }

    /// The shared window starting at position `c0`.
    fn window_at(&self, c0: usize) -> Window {
        let range = c0..self.unit.len().min(c0 + self.window.len());
        let weight = self.window[..range.len()].to_vec();
        Window { range, weight }
    }

    /// Where the two qubits of the unit at `pos` should be assumed to set out
    /// from. For each qubit this is its current place and, sometimes, a second
    /// option (`EMPTY` when there is none).
    ///
    /// The second option is for a qubit that visits many partners one after
    /// another, like the target qubit in Bernstein-Vazirani. By the time it
    /// reaches its fifth partner it will be standing next to the fourth, not
    /// where it is today. If we measured all its future trips from its current
    /// place, their sum would pull it towards the middle of all its partners,
    /// which helps none of them. So while the previous unit on a qubit is still
    /// pending (and is of the kind recorded in `before`), the trip may also
    /// start from that previous partner's place.
    fn starts(&self, b: &Branch, pos: u32) -> [[u32; 2]; 2] {
        let i = pos as usize;
        let [x, y] = self.qubits[i];
        let from = |k: usize, logical: u32| {
            let previous = self.before[i][k]
                .filter(|&(prev, _)| !b.done[prev as usize])
                .map_or(EMPTY, |(_, partner)| b.l2p[partner as usize]);
            [b.l2p[logical as usize], previous]
        };
        [from(0, x), from(1, y)]
    }

    /// The cheapest way for a unit's qubits to meet, over every combination of
    /// the starting places in `starts`. `at` remaps physical qubits first, so
    /// the caller can ask what the answer would be after a SWAP.
    fn chained(&self, pos: u32, starts: &[[u32; 2]; 2], at: impl Fn(u32) -> u32) -> f64 {
        let costs = &self.meet[self.meet_of[pos as usize]];
        let meet = |p: u32, q: u32| match (at(p), at(q)) {
            (p, q) if p != q => costs.get(p, q),
            _ => f64::INFINITY,
        };
        let [[p, walked_p], [q, walked_q]] = *starts;
        let mut best = meet(p, q);
        if walked_q != EMPTY {
            best = best.min(meet(p, walked_q));
        }
        if walked_p != EMPTY {
            best = best.min(meet(walked_p, q));
            if walked_q != EMPTY {
                best = best.min(meet(walked_p, walked_q));
            }
        }
        best
    }

    /// The position of the unit a SWAP on `p` and `q` would merge with.
    fn merges(&self, b: &Branch, p: u32, q: u32) -> Option<u32> {
        b.tails
            .before_swap(self.device, p, q, |pos| self.followed(&b.done, pos))
    }

    /// True if something that depends on the unit at `pos` has already run.
    fn followed(&self, done: &Shared<bool>, pos: u32) -> bool {
        self.release[pos as usize]
            .iter()
            .any(|&next| done[next as usize])
    }

    fn physical(&self, b: &Branch, pos: u32) -> (u32, u32) {
        let [x, y] = self.qubits[pos as usize];
        (b.l2p[x as usize], b.l2p[y as usize])
    }

    /// Runs every ready unit whose qubits are adjacent, and keeps going for as
    /// long as that makes more units ready. Returns true if anything ran.
    fn cascade(&self, b: &mut Branch) -> bool {
        let mut any = false;
        loop {
            let mut ready: Vec<u32> = b
                .front
                .iter()
                .copied()
                .filter(|&pos| {
                    let (p, q) = self.physical(b, pos);
                    self.device.hops(p, q) == 1
                })
                .collect();
            if ready.is_empty() {
                break;
            }
            // A unit on the pair that was just swapped goes first. It can only
            // merge with that SWAP while nothing else has touched the pair.
            ready.sort_by_key(|&pos| {
                let (p, q) = self.physical(b, pos);
                Some((p.min(q), p.max(q))) != b.last_swap
            });
            any = true;
            for pos in ready {
                self.run_unit(b, pos);
            }
        }
        while b.cursor < self.unit.len() && b.done[b.cursor] {
            b.cursor += 1;
        }
        any
    }

    fn run_unit(&self, b: &mut Branch, pos: u32) {
        let (p, q) = self.physical(b, pos);
        let i = pos as usize;
        b.steps.push(Step::Unit(self.unit[i]));
        let merged = b.tails.unit(self.device, pos, p, q);
        let saved = if merged {
            Tails::saved(self.gates[i])
        } else {
            0.0
        };
        b.cost += (self.device.gate_cost(p, q) - MEDIAN_GATE) * self.gates[i]
            - saved * self.device.gate_cost(p, q);
        self.occupy(b, p, q, (self.gates[i] - saved).max(0.0));
        self.complete(b, pos);
    }

    /// Runs the unit at `pos` as a BRIDGE through `m`: four CX by way of the
    /// middle qubit, with every qubit staying where it is.
    fn bridge(&self, b: &mut Branch, pos: u32, m: u32) {
        let (p, q) = self.physical(b, pos);
        b.steps.push(Step::Bridge(self.unit[pos as usize], m));
        b.tails.clear(self.device, [p, m, q]);
        b.cost += self.device.bridge_cost(p, m, q);
        self.occupy(b, p, m, 2.0);
        self.occupy(b, m, q, 2.0);
        b.idle = 0;
        self.complete(b, pos);
    }

    /// Marks the unit at `pos` as done and makes ready any unit that was only
    /// waiting for it.
    fn complete(&self, b: &mut Branch, pos: u32) {
        let i = pos as usize;
        b.ran_since_swap = true;
        b.front.retain(|&x| x != pos);
        b.done[i] = true;
        b.executed += 1;
        b.key ^= finished(pos);
        for &next in &self.release[i] {
            b.need[next as usize] -= 1;
            if b.need[next as usize] == 0 {
                let at = b.front.partition_point(|&x| x < next);
                b.front.insert(at, next);
            }
        }
    }

    fn swap(&self, b: &mut Branch, p: u32, q: u32) {
        let (x, y) = (b.p2l[p as usize], b.p2l[q as usize]);
        b.p2l.swap(p as usize, q as usize);
        for (logical, from, to) in [(x, p, q), (y, q, p)] {
            if logical != EMPTY {
                b.key ^= placed(logical, from) ^ placed(logical, to);
            }
        }
        if x != EMPTY {
            b.l2p[x as usize] = q;
        }
        if y != EMPTY {
            b.l2p[y as usize] = p;
        }
        let done = &b.done;
        let merged = b
            .tails
            .swap(self.device, p, q, |pos| self.followed(done, pos));
        let saved = merged.map_or(0.0, |pos| Tails::saved(self.gates[pos as usize]));
        b.cost += self.device.swap_cost(p, q) - saved * self.device.gate_cost(p, q);
        b.idle += 1;
        self.occupy(b, p, q, SWAP_LAYERS - saved);
        // A unit this SWAP merges with is written out again here, next to the
        // SWAP. `into_steps` drops the earlier copy.
        b.steps
            .extend(merged.map(|pos| Step::Unit(self.unit[pos as usize])));
        b.steps.push(Step::Swap(p, q));
        b.last_swap = Some((p.min(q), p.max(q)));
        b.ran_since_swap = false;
    }

    fn occupy(&self, b: &mut Branch, p: u32, q: u32, layers: f64) {
        let end = b.busy[p as usize].max(b.busy[q as usize]) + layers;
        b.busy[p as usize] = end;
        b.busy[q as usize] = end;
        b.depth = b.depth.max(end);
    }

    /// Makes `step` on `b` and returns the branch that results. If `known` is
    /// given (the parent's terms from before the move), the child also gets its
    /// global score.
    fn child(&self, mut b: Branch, step: Move, window: &Window, known: Option<&[Term]>) -> Branch {
        let swapped = match step {
            Move::Swap(p, q) => {
                self.swap(&mut b, p, q);
                Some((p, q))
            }
            Move::Bridge(pos, m) => {
                self.bridge(&mut b, pos, m);
                None
            }
        };
        if self.cascade(&mut b) {
            b.idle = 0;
        }
        if let Some(known) = known {
            b.score = b.cost + self.heuristic(&b, window, known, swapped);
        }
        b
    }

    /// The pending positions the depth estimate looks at: everything in the
    /// shared window, plus the branch's ready units beyond it.
    fn in_view(&self, b: &Branch, window: &Window) -> Vec<u32> {
        let mut view: Vec<u32> = window
            .range
            .clone()
            .filter(|&pos| !b.done[pos])
            .map(|pos| pos as u32)
            .collect();
        view.extend(b.front.iter().filter(|&&pos| !window.contains(pos)));
        view
    }

    /// A guess at the final depth. For each pending unit in view, take the time
    /// its qubits become free, add the SWAP layers to bring them together, and
    /// add the layers that must follow it. The estimate is the largest of
    /// these, and never less than the depth so far.
    fn depth_estimate(&self, b: &Branch, view: &[u32]) -> f64 {
        view.iter().fold(b.depth, |acc, &pos| {
            let (p, q) = self.physical(b, pos);
            let ready = b.busy[p as usize].max(b.busy[q as usize]);
            acc.max(ready + meet_layers(self.device.hops(p, q)) + self.tail[pos as usize])
        })
    }

    /// The estimated cost still ahead of branch `b`, used to compare branches.
    /// It looks at the shared window only, and units `b` has finished add
    /// nothing.
    ///
    /// `terms` need not be `b`'s own. They can be its parent's, from before the
    /// SWAP `swapped` (`None` if no SWAP was made). One move changes the
    /// distance of very few units, so we reuse the parent's numbers and
    /// recompute only the units the move touched.
    fn heuristic(
        &self,
        b: &Branch,
        window: &Window,
        terms: &[Term],
        swapped: Option<(u32, u32)>,
    ) -> f64 {
        let meet: f64 = terms
            .iter()
            .take_while(|term| window.contains(term.pos))
            .filter(|term| !b.done[term.pos as usize])
            .map(|term| {
                let cost = if self.stands(b, term, swapped) {
                    term.now
                } else {
                    self.chained(term.pos, &self.starts(b, term.pos), |p| p)
                };
                window.weight(term.pos as usize) * cost
            })
            .sum();
        let dw = self.config.depth_weight;
        if dw > 0.0 {
            meet + dw * self.depth_estimate(b, &self.in_view(b, window))
        } else {
            meet
        }
    }

    /// True if a term worked out for the parent is still right for `b`: the
    /// SWAP did not touch any of the unit's starting places, and no unit it was
    /// going to walk on from has run in the meantime.
    fn stands(&self, b: &Branch, term: &Term, swapped: Option<(u32, u32)>) -> bool {
        let [[p, walked_p], [q, walked_q]] = term.starts;
        let still = |x: u32| swapped.is_none_or(|(a, b)| x != a && x != b);
        let pending = |k: usize| {
            self.before[term.pos as usize][k].is_some_and(|(prev, _)| !b.done[prev as usize])
        };
        still(p)
            && still(q)
            && (walked_p == EMPTY || still(walked_p) && pending(0))
            && (walked_q == EMPTY || still(walked_q) && pending(1))
    }

    /// Lists the moves branch `b` could make and scores each one, leaving the
    /// best `count` at the front of `scratch.ranked`. Returns false if there is
    /// nothing to try.
    ///
    /// A SWAP is considered on any edge that touches a qubit of a ready unit,
    /// and on any edge where it would merge with a unit. Its score is its price
    /// plus the change it makes to the distances of the pending units.
    ///
    /// A BRIDGE is considered for a ready unit whose qubits are two hops apart.
    /// It costs about as much as a SWAP followed by the gate, but nothing
    /// moves. So its score is its price, less the distance the finished unit no
    /// longer has to cover, plus a correction for later units that were
    /// counting on one of its qubits having walked over to the other (see
    /// [`Pass::starts`]). When a SWAP and a BRIDGE tie, the SWAP wins.
    fn candidates(
        &self,
        b: &Branch,
        window: &Window,
        count: usize,
        mut noise: Option<&mut Rng>,
        scratch: &mut Scratch,
    ) -> bool {
        let Scratch {
            terms,
            ranked,
            near,
            change,
        } = scratch;
        self.tried(b, near, change);
        if change.iter().all(Option::is_none) {
            return false;
        }
        self.view(b, window, terms);
        self.rescore(terms, change);
        let dw = self.config.depth_weight;
        let depth = (dw > 0.0).then(|| {
            let view = self.in_view(b, window);
            let now = self.depth_estimate(b, &view);
            (view, now)
        });

        ranked.clear();
        let scored =
            (self.edges.iter().zip(change.iter())).filter_map(|(&edge, &meet)| Some((edge, meet?)));
        ranked.extend(scored.map(|((p, q), meet)| {
            let delay = depth.as_ref().map_or(0.0, |(view, now)| {
                self.depth_after_swap(b, view, p, q) - now
            });
            let jitter = noise
                .as_deref_mut()
                .map_or(0.0, |rng| rng.uniform() * self.config.noise);
            let saved = self
                .merges(b, p, q)
                .map_or(0.0, |pos| Tails::saved(self.gates[pos as usize]));
            let price = self.device.swap_cost(p, q) - saved * self.device.gate_cost(p, q);
            (price + meet + dw * delay + jitter, Move::Swap(p, q))
        }));
        let ready = |term: &&Term| b.need[term.pos as usize] == 0;
        for &Term {
            pos, weight, now, ..
        } in terms.iter().filter(ready)
        {
            let (p, q) = self.physical(b, pos);
            if !self.bridge[pos as usize] || self.device.hops(p, q) != 2 {
                continue;
            }
            let Some((cost, m)) = self
                .device
                .neighbours(p)
                .iter()
                .filter(|&&m| self.device.hops(m, q) == 1)
                .map(|&m| (self.device.bridge_cost(p, m, q), m))
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            else {
                continue;
            };
            // Some later units assumed one of these qubits would end up next to
            // the other. After a BRIDGE it has not moved, so measure those
            // units again from where the qubit actually is.
            let stays: f64 = terms
                .iter()
                .filter(|term| term.weight > 0.0)
                .filter_map(|term| {
                    let mut starts = term.starts;
                    let mut walked = false;
                    for (k, previous) in self.before[term.pos as usize].iter().enumerate() {
                        if previous.is_some_and(|(prev, _)| prev == pos) {
                            starts[k][1] = EMPTY;
                            walked = true;
                        }
                    }
                    let stayed = || self.chained(term.pos, &starts, |x| x);
                    walked.then(|| term.weight * (stayed() - term.now))
                })
                .sum();
            let delay = (b.busy[p as usize]
                .max(b.busy[m as usize])
                .max(b.busy[q as usize])
                + 4.0
                - b.depth)
                .max(0.0);
            let jitter = noise
                .as_deref_mut()
                .map_or(0.0, |rng| rng.uniform() * self.config.noise);
            ranked.push((
                cost - weight * now + stays + dw * delay + jitter,
                Move::Bridge(pos, m),
            ));
        }
        // A partial selection sort: only the first `count` need to be in order.
        // Rotating (and not swapping) keeps ties in their original order, as a
        // stable sort would.
        for k in 0..count.min(ranked.len()) {
            let rest = k..ranked.len();
            let best = rest.min_by(|&i, &j| ranked[i].0.total_cmp(&ranked[j].0));
            ranked[k..=best.expect("a move is left")].rotate_right(1);
        }
        true
    }

    /// Decides which edges are worth a SWAP for this branch and marks them in
    /// `tried` (one entry per edge). An edge qualifies if it touches a qubit of
    /// a ready unit, or if a SWAP there would merge with a unit. The edge of
    /// the previous SWAP is left out. `near` is scratch space.
    fn tried(&self, b: &Branch, near: &mut Vec<bool>, tried: &mut Vec<Option<f64>>) {
        near.clear();
        near.resize(self.device.num_qubits(), false);
        for &pos in &b.front {
            let (p, q) = self.physical(b, pos);
            near[p as usize] = true;
            near[q as usize] = true;
        }
        tried.clear();
        tried.extend(self.edges.iter().map(|&(p, q)| {
            let helps = near[p as usize] || near[q as usize] || self.merges(b, p, q).is_some();
            let back = Some((p, q)) == b.last_swap && !(self.config.swap_back && b.ran_since_swap);
            (helps && !back).then_some(0.0)
        }));
    }

    /// Fills `terms` with the pending units that matter to this branch: first
    /// those inside the window, then any ready units beyond it. A ready unit
    /// always gets full weight. The others get the window's weight for their
    /// position.
    fn view(&self, b: &Branch, window: &Window, terms: &mut Vec<Term>) {
        let in_window = (window.range.clone())
            .filter(|&pos| !b.done[pos])
            .map(|pos| {
                let ready = b.need[pos] == 0;
                (pos as u32, if ready { 1.0 } else { window.weight(pos) })
            });
        let beyond = (b.front.iter())
            .filter(|&&pos| !window.contains(pos))
            .map(|&pos| (pos, 1.0));
        terms.clear();
        terms.extend(in_window.chain(beyond).map(|(pos, weight)| {
            let starts = self.starts(b, pos);
            let now = self.chained(pos, &starts, |p| p);
            Term {
                pos,
                starts,
                weight,
                now,
            }
        }));
    }

    /// Works out, for every candidate SWAP at once, how much it would change
    /// the total distance of the pending units, and adds that to `change`.
    ///
    /// Going SWAP by SWAP would mean measuring every unit again for every SWAP.
    /// But a SWAP only matters to units with a qubit on one of its two ends. So
    /// we go the other way round: each unit looks at the few edges around its
    /// own qubits and adds its share to those.
    fn rescore(&self, terms: &[Term], change: &mut [Option<f64>]) {
        for term in terms.iter().filter(|term| term.weight > 0.0) {
            let costs = &self.meet[self.meet_of[term.pos as usize]];
            let mut add = |edge: u32, after: f64| {
                if let Some(sum) = &mut change[edge as usize] {
                    *sum += term.weight * (after - term.now);
                }
            };
            // The common case, done directly: neither qubit has a second
            // starting place.
            if let [[p, EMPTY], [q, EMPTY]] = term.starts {
                for &(y, edge) in &self.incident[p as usize] {
                    let after = if y == q {
                        costs.get(q, p)
                    } else {
                        costs.get(y, q)
                    };
                    add(edge, after);
                }
                for &(y, edge) in (self.incident[q as usize].iter()).filter(|&&(y, _)| y != p) {
                    add(edge, costs.get(p, y));
                }
                continue;
            }
            let places = term.starts.as_flattened();
            for (i, &x) in places.iter().enumerate() {
                if x == EMPTY || places[..i].contains(&x) {
                    continue;
                }
                // An edge between two of the unit's places counts once.
                let fresh = |&&(y, _): &&(u32, u32)| !places[..i].contains(&y);
                for &(y, edge) in self.incident[x as usize].iter().filter(fresh) {
                    let moved = |z: u32| {
                        if z == x {
                            y
                        } else if z == y {
                            x
                        } else {
                            z
                        }
                    };
                    add(edge, self.chained(term.pos, &term.starts, moved));
                }
            }
        }
    }

    /// What [`Pass::depth_estimate`] would say after a SWAP on `p` and `q`,
    /// without making the SWAP.
    fn depth_after_swap(&self, b: &Branch, view: &[u32], p: u32, q: u32) -> f64 {
        let moved = |x: u32| {
            if x == p {
                q
            } else if x == q {
                p
            } else {
                x
            }
        };
        let swap_end = b.busy[p as usize].max(b.busy[q as usize]) + SWAP_LAYERS;
        let free = |x: u32| {
            if x == p || x == q {
                swap_end
            } else {
                b.busy[x as usize]
            }
        };
        view.iter().fold(b.depth.max(swap_end), |acc, &pos| {
            let (a, c) = self.physical(b, pos);
            let (a, c) = (moved(a), moved(c));
            acc.max(
                free(a).max(free(c))
                    + meet_layers(self.device.hops(a, c))
                    + self.tail[pos as usize],
            )
        })
    }

    /// The way out for a branch that has stalled: take the ready unit whose
    /// qubits are closest and walk them together. A few shortest paths are
    /// tried, with every meeting point along each, and the cheapest is used.
    fn force(&self, b: &mut Branch) {
        let pos = *b
            .front
            .iter()
            .min_by_key(|&&pos| {
                let (p, q) = self.physical(b, pos);
                (self.device.hops(p, q), pos)
            })
            .expect("an unfinished branch has a ready unit");
        let (p, q) = self.physical(b, pos);
        let mut moves: Vec<(f64, Vec<(u32, u32)>)> = Vec::new();
        for path in self.device.shortest_paths(p, q, self.config.max_paths) {
            let d = path.len() - 1;
            for split in 0..d {
                let forward = (0..split).map(|i| (path[i], path[i + 1]));
                let backward = (split + 2..=d).rev().map(|i| (path[i], path[i - 1]));
                let sequence: Vec<_> = forward.chain(backward).collect();
                let cost = sequence
                    .iter()
                    .map(|&(u, v)| self.device.swap_cost(u, v))
                    .sum();
                moves.push((cost, sequence));
            }
        }
        let (_, sequence) = moves
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
            .expect("distinct qubits have a path");
        for (u, v) in sequence {
            self.swap(b, u, v);
        }
        if self.cascade(b) {
            b.idle = 0;
        }
    }
}
