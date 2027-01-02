//! The device: which qubits are connected, and what it costs to use each
//! connection.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use crate::Error;

/// Gate errors are kept away from exactly 0 and exactly 1, because the cost of
/// an edge is a logarithm of its error. With the floor, a device that reports
/// no errors at all still gets a cost of 1 on every edge, so the router simply
/// counts SWAPs. At the other end, a dead edge becomes very expensive instead
/// of infinitely so.
const ERROR_FLOOR: f64 = 1e-9;

fn clamp(error: f64) -> f64 {
    error.clamp(ERROR_FLOOR, 1.0 - ERROR_FLOOR)
}

/// The coupling graph, with everything the search looks up worked out in
/// advance.
///
/// All costs are measured in SWAPs on a typical edge: a SWAP on the edge with
/// the median error costs exactly 1. A two-qubit gate costs a third of a SWAP
/// on the same edge, since a SWAP is three such gates. On a device without
/// error data every edge costs 1, and the costs are plain SWAP counts.
pub struct Device {
    n: usize,
    neighbours: Vec<Vec<u32>>,
    /// `links[p]` is the number of the first edge counted under qubit `p` (see
    /// `link`).
    links: Vec<usize>,
    hops: Vec<u32>,
    swap: Vec<f64>,
    /// The cheapest chain of SWAPs between every two qubits.
    path: Vec<f64>,
}

/// What a two-qubit gate costs on a typical edge.
///
/// Every routing has to run every gate, so the gates themselves are not what we
/// are choosing between. We only charge a gate for how much worse (or better)
/// its edge is than a typical one. If we charged the full price, a
/// half-finished search branch that had run fewer gates would look cheaper than
/// one that had made more progress.
pub(crate) const MEDIAN_GATE: f64 = 1.0 / 3.0;

/// The table built by [`Device::meet_costs`]: one cost for every pair of
/// physical qubits.
pub(crate) struct RoutingCost {
    n: usize,
    cost: Vec<f64>,
}

impl RoutingCost {
    pub(crate) fn get(&self, p: u32, q: u32) -> f64 {
        self.cost[p as usize * self.n + q as usize]
    }
}

impl Device {
    /// edges are (p, q, error)`, where `error` is the two-qubit gate error
    /// on that connection. Direction does not matter, and if an edge is listed
    /// more than once the lowest error wins. The graph has to be connected.
    pub fn new(n: usize, edges: &[(u32, u32, f64)]) -> Result<Self, Error> {
        let mut best: HashMap<(u32, u32), f64> = HashMap::new();
        for &(p, q, error) in edges {
            if p == q || p as usize >= n || q as usize >= n {
                return Err(Error(format!("invalid edge ({p}, {q}) on {n} qubits")));
            }
            if !(0.0..=1.0).contains(&error) {
                return Err(Error(format!(
                    "edge ({p}, {q}) has error {error}, outside [0, 1]"
                )));
            }
            let entry = best.entry((p.min(q), p.max(q))).or_insert(error);
            *entry = entry.min(error);
        }
        let mut errors: Vec<f64> = best.values().map(|&e| clamp(e)).collect();
        errors.sort_by(f64::total_cmp);
        let median = match errors.len() {
            0 => ERROR_FLOOR,
            k if k % 2 == 1 => errors[k / 2],
            k => (errors[k / 2 - 1] + errors[k / 2]) / 2.0,
        };
        let unit = -(-median).ln_1p();

        let mut neighbours = vec![Vec::new(); n];
        let mut swap = vec![f64::INFINITY; n * n];
        for (&(p, q), &error) in &best {
            let cost = -(-clamp(error)).ln_1p() / unit;
            swap[p as usize * n + q as usize] = cost;
            swap[q as usize * n + p as usize] = cost;
            neighbours[p as usize].push(q);
            neighbours[q as usize].push(p);
        }
        neighbours.iter_mut().for_each(|list| list.sort_unstable());

        let mut hops = vec![u32::MAX; n * n];
        let mut path = Vec::with_capacity(n * n);
        for source in 0..n {
            let row = source * n..(source + 1) * n;
            bfs(&neighbours, source, &mut hops[row.clone()]);
            if hops[row].contains(&u32::MAX) {
                return Err(Error("the coupling graph must be connected".into()));
            }
            let mut start = vec![f64::INFINITY; n];
            start[source] = 0.0;
            path.extend(dijkstra(&neighbours, &swap, start));
        }
        let mut links = vec![0; n + 1];
        for (p, list) in neighbours.iter().enumerate() {
            links[p + 1] = links[p] + list.len();
        }
        Ok(Self {
            n,
            links,
            neighbours,
            hops,
            swap,
            path,
        })
    }

    /// A copy of this device that ignores the error data, so every edge costs
    /// 1. Returns `None` if the device is like that already.
    pub fn uniform(&self) -> Option<Device> {
        if self.is_uniform() {
            return None;
        }
        let edges: Vec<_> = self.edges().map(|(p, q)| (p, q, 0.0)).collect();
        Some(Device::new(self.n, &edges).expect("a connected graph stays connected"))
    }

    /// The cost of running a CX or CZ between `a` and `c` as a BRIDGE through
    /// `m`.
    ///
    /// A BRIDGE is four gates, two on each edge. One typical gate is taken off
    /// because the gate being replaced was never charged at full price either
    /// (see `MEDIAN_GATE`). On a device without error data this comes to
    /// exactly 1, the same as a SWAP followed by the gate.
    pub fn bridge_cost(&self, a: u32, m: u32, c: u32) -> f64 {
        2.0 * (self.gate_cost(a, m) + self.gate_cost(m, c)) - MEDIAN_GATE
    }

    /// True when every edge costs exactly 1.
    pub fn is_uniform(&self) -> bool {
        self.swap.iter().all(|&c| c == 1.0 || c.is_infinite())
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    /// Every edge once, as `(p, q)` with `p < q`.
    pub fn edges(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..self.n as u32).flat_map(move |p| {
            self.neighbours(p)
                .iter()
                .filter(move |&&q| p < q)
                .map(move |&q| (p, q))
        })
    }

    pub fn neighbours(&self, p: u32) -> &[u32] {
        &self.neighbours[p as usize]
    }

    /// A small index for the edge between `p` and `q`, for arrays with one
    /// entry per edge. Panics if the two are not connected.
    pub(crate) fn link(&self, p: u32, q: u32) -> usize {
        let (low, high) = (p.min(q), p.max(q));
        let rank = self.neighbours(low).iter().position(|&x| x == high);
        self.links[low as usize] + rank.expect("an edge")
    }

    pub(crate) fn num_links(&self) -> usize {
        self.links[self.n]
    }

    pub fn hops(&self, p: u32, q: u32) -> u32 {
        self.hops[self.at(p, q)]
    }

    pub fn swap_cost(&self, p: u32, q: u32) -> f64 {
        self.swap[self.at(p, q)]
    }

    pub fn gate_cost(&self, p: u32, q: u32) -> f64 {
        self.swap_cost(p, q) / 3.0
    }

    /// How far apart two qubits really are, for a unit of `gates` two-qubit
    /// gates.
    ///
    /// Counting hops is not good enough on a noisy device. What we want is the
    /// cheapest way to move both qubits onto the two ends of some edge and run
    /// the gates there, counting the SWAPs on the way and how good that last
    /// edge is. This returns that cost for every pair of physical qubits. It is
    /// exact when nothing else is moving. Without error data it is the number
    /// of hops minus one.
    ///
    /// Qubits that are already neighbours are priced where they stand, even if
    /// a better edge is nearby, because the search runs a unit the moment its
    /// qubits touch.
    pub(crate) fn meet_costs(&self, gates: u32) -> RoutingCost {
        let n = self.n;
        let excess =
            |a: usize, b: usize| f64::from(gates) * (self.swap[a * n + b] / 3.0 - MEDIAN_GATE);
        let mut cost = vec![0.0; n * n];
        for p in 0..n {
            // Fix where the first qubit starts, `p`. For every qubit `b`, find
            // the cheapest way to bring the first qubit next to `b` and run the
            // gates on that edge. One Dijkstra from those values then gives the
            // cost for the second qubit to reach the best such `b`.
            let start = (0..n)
                .map(|b| {
                    let via = |&a: &u32| self.path[p * n + a as usize] + excess(a as usize, b);
                    self.neighbours[b]
                        .iter()
                        .map(via)
                        .fold(f64::INFINITY, f64::min)
                })
                .collect();
            let reach = dijkstra(&self.neighbours, &self.swap, start);
            for q in 0..n {
                cost[p * n + q] = match self.hops[p * n + q] {
                    0 => 0.0,
                    1 => excess(p, q),
                    _ => reach[q],
                };
            }
        }
        RoutingCost { n, cost }
    }

    /// Up to `limit` of the paths from `p` to `q` with the fewest hops. They
    /// come in a fixed order (lower qubit numbers first), so the result is
    /// reproducible.
    pub fn shortest_paths(&self, p: u32, q: u32, limit: usize) -> Vec<Vec<u32>> {
        fn extend(d: &Device, path: &mut Vec<u32>, q: u32, limit: usize, out: &mut Vec<Vec<u32>>) {
            let here = *path.last().expect("paths start at the source");
            if here == q {
                out.push(path.clone());
                return;
            }
            let closer = d.hops(here, q) - 1;
            for &next in d.neighbours(here) {
                if out.len() == limit {
                    return;
                }
                if d.hops(next, q) == closer {
                    path.push(next);
                    extend(d, path, q, limit, out);
                    path.pop();
                }
            }
        }
        let mut out = Vec::new();
        extend(self, &mut vec![p], q, limit, &mut out);
        out
    }

    fn at(&self, p: u32, q: u32) -> usize {
        p as usize * self.n + q as usize
    }
}

fn bfs(neighbours: &[Vec<u32>], source: usize, hops: &mut [u32]) {
    hops[source] = 0;
    let mut queue = VecDeque::from([source as u32]);
    while let Some(p) = queue.pop_front() {
        for &q in &neighbours[p as usize] {
            if hops[q as usize] == u32::MAX {
                hops[q as usize] = hops[p as usize] + 1;
                queue.push_back(q);
            }
        }
    }
}

/// Dijkstra over SWAP costs. `start[p]` is the cost qubit `p` begins with, or
/// infinity if `p` is not a starting point.
fn dijkstra(neighbours: &[Vec<u32>], swap: &[f64], start: Vec<f64>) -> Vec<f64> {
    /// `f64` has no total order, so the heap needs this wrapper.
    #[derive(PartialEq)]
    struct Cost(f64);
    impl Eq for Cost {}
    impl PartialOrd for Cost {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Cost {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&other.0)
        }
    }

    let n = neighbours.len();
    let mut heap: BinaryHeap<_> = (0..n as u32)
        .filter(|&p| start[p as usize].is_finite())
        .map(|p| Reverse((Cost(start[p as usize]), p)))
        .collect();
    let mut dist = start;
    while let Some(Reverse((Cost(d), p))) = heap.pop() {
        if d > dist[p as usize] {
            continue;
        }
        for &q in &neighbours[p as usize] {
            let next = d + swap[p as usize * n + q as usize];
            if next < dist[q as usize] {
                dist[q as usize] = next;
                heap.push(Reverse((Cost(next), q)));
            }
        }
    }
    dist
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(n: u32, error: f64) -> Device {
        let edges: Vec<_> = (0..n - 1).map(|p| (p, p + 1, error)).collect();
        Device::new(n as usize, &edges).unwrap()
    }

    #[test]
    fn uniform_meet_cost_counts_swaps() {
        let d = line(5, 0.0);
        assert_eq!(d.hops(0, 4), 4);
        assert_eq!(d.swap_cost(1, 2), 1.0);
        let meet = d.meet_costs(1);
        assert_eq!(meet.get(0, 4), 3.0);
        assert_eq!(meet.get(2, 3), 0.0);
    }

    #[test]
    fn rejects_disconnected_graphs() {
        assert!(Device::new(3, &[(0, 1, 0.0)]).is_err());
    }
}
