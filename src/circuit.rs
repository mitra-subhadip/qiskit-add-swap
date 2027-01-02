//! The circuit as the router sees it: blocks of two-qubit gates, and the order
//! they have to run in.

use std::ops::Range;

use crate::Error;

/// What the router actually moves around: a run of two-qubit gates on the same
/// pair of qubits. Once the pair is adjacent the whole run executes in one go,
/// along with any single-qubit gates caught between them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoQubitUnit {
    pub qubits: [u32; 2],
    /// How many two-qubit gates the unit has, which is also how many layers it
    /// takes.
    pub gates: u32,
    /// True if the unit is a single CX or CZ. Such a gate can also run between
    /// qubits two hops apart, as four CX through the qubit in the middle (a
    /// BRIDGE), without moving anything.
    pub bridge: bool,
}

/// A circuit prepared for routing.
///
/// It keeps two views. The full one lists every original operation and what it
/// depends on, and is needed at the end to write the routed circuit out. The
/// reduced one has only the units and the dependencies between them, which is
/// all the search has to think about.
pub struct Circuit {
    pub(crate) num_qubits: usize,
    pub(crate) units: Vec<TwoQubitUnit>,
    pub(crate) op_preds: Vec<Vec<u32>>,
    pub(crate) op_unit: Vec<Option<u32>>,
    /// For each unit, the units that must run before it. A dependency that
    /// passes through single-qubit operations still counts.
    pub(crate) preds: Vec<Vec<u32>>,
    pub(crate) succs: Vec<Vec<u32>>,
}

impl Circuit {
    /// `op_preds[i]` lists the earlier operations that operation `i` must come
    /// after. `op_unit[i]` is the unit operation `i` belongs to, or `None` for
    /// an operation outside any unit (a single-qubit gate or a measurement,
    /// say).
    ///
    /// The caller decides what "must come after" means. Leaving out
    /// dependencies between gates that commute is what gives the router its
    /// freedom to reorder.
    pub fn new(
        num_qubits: usize,
        units: Vec<TwoQubitUnit>,
        op_preds: Vec<Vec<u32>>,
        op_unit: Vec<Option<u32>>,
    ) -> Result<Self, Error> {
        if op_unit.len() != op_preds.len() {
            return Err(Error("op_preds and op_unit differ in length".into()));
        }
        for unit in &units {
            let [a, b] = unit.qubits;
            if a == b || a as usize >= num_qubits || b as usize >= num_qubits {
                return Err(Error(format!("invalid unit qubits ({a}, {b})")));
            }
        }
        // Work out which units each unit depends on. Operations outside units
        // are skipped over: each one remembers the units it sits behind (its
        // "frontier") and hands that list on to whatever depends on it.
        let mut preds = vec![Vec::new(); units.len()];
        let mut frontier = vec![Vec::new(); op_preds.len()];
        for (op, deps) in op_preds.iter().enumerate() {
            let mine = op_unit[op];
            if mine.is_some_and(|u| u as usize >= units.len()) {
                return Err(Error(format!("operation {op} names a missing unit")));
            }
            let mut near = Vec::new();
            for &dep in deps {
                if dep as usize >= op {
                    return Err(Error(format!("operation {op} depends on a later one")));
                }
                match op_unit[dep as usize] {
                    Some(unit) if Some(unit) != mine => near.push(unit),
                    Some(_) => {}
                    None => near.extend_from_slice(&frontier[dep as usize]),
                }
            }
            near.sort_unstable();
            near.dedup();
            match mine {
                Some(unit) => preds[unit as usize].append(&mut near),
                None => frontier[op] = near,
            }
        }
        let mut succs = vec![Vec::new(); units.len()];
        for (unit, list) in preds.iter_mut().enumerate() {
            list.sort_unstable();
            list.dedup();
            if list.last().is_some_and(|&p| p as usize >= unit) {
                return Err(Error("units must be numbered in circuit order".into()));
            }
            for &p in list.iter() {
                succs[p as usize].push(unit as u32);
            }
        }
        Ok(Self {
            num_qubits,
            units,
            op_preds,
            op_unit,
            preds,
            succs,
        })
    }

    pub fn units(&self) -> &[TwoQubitUnit] {
        &self.units
    }

    /// A slice of the circuit that can be routed by itself. Dependencies on
    /// units before the slice are dropped, on the assumption that those have
    /// already run. The slice has no operation list, so it cannot be passed to
    /// `schedule`.
    pub(crate) fn part(&self, range: Range<usize>) -> Circuit {
        let inside = |list: &Vec<u32>| -> Vec<u32> {
            list.iter()
                .filter(|&&u| range.contains(&(u as usize)))
                .map(|&u| u - range.start as u32)
                .collect()
        };
        Circuit {
            num_qubits: self.num_qubits,
            units: self.units[range.clone()].to_vec(),
            op_preds: Vec::new(),
            op_unit: Vec::new(),
            preds: self.preds[range.clone()].iter().map(inside).collect(),
            succs: self.succs[range.clone()].iter().map(inside).collect(),
        }
    }

    /// The earliest layer each unit could run in, going by dependencies alone.
    /// Pass `forward = false` for the circuit run backwards.
    pub(crate) fn layers(&self, forward: bool) -> Vec<u32> {
        self.chain(!forward, |_| 1.0)
            .into_iter()
            .map(|x| x as u32)
            .collect()
    }

    /// How many two-qubit layers are still to come once a unit starts, counting
    /// the unit itself. This is the longest chain of units that depend on it,
    /// so the circuit cannot finish any sooner. Pass `forward = false` for the
    /// circuit run backwards.
    pub(crate) fn tails(&self, forward: bool) -> Vec<f64> {
        self.chain(forward, |u| f64::from(self.units[u].gates))
    }

    /// The heaviest dependency chain through each unit, looking either towards
    /// the end of the circuit (`along_succs`) or towards the start.
    fn chain(&self, along_succs: bool, weight: impl Fn(usize) -> f64) -> Vec<f64> {
        let links = if along_succs {
            &self.succs
        } else {
            &self.preds
        };
        let count = self.units.len();
        let mut value = vec![0.0; count];
        let mut visit = |u: usize| {
            let longest = links[u]
                .iter()
                .map(|&x| value[x as usize])
                .fold(0.0, f64::max);
            value[u] = weight(u) + longest;
        };
        if along_succs {
            (0..count).rev().for_each(&mut visit)
        } else {
            (0..count).for_each(&mut visit)
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CZ(0,1) CZ(0,1), then SX(1) and CZ(1,2), and CZ(0,3).
    fn example() -> Circuit {
        let units = vec![
            TwoQubitUnit {
                qubits: [0, 1],
                gates: 2,
                bridge: false,
            },
            TwoQubitUnit {
                qubits: [1, 2],
                gates: 1,
                bridge: false,
            },
            TwoQubitUnit {
                qubits: [0, 3],
                gates: 1,
                bridge: false,
            },
        ];
        let op_preds = vec![vec![], vec![0], vec![1], vec![2], vec![1]];
        let op_unit = vec![Some(0), Some(0), None, Some(1), Some(2)];
        Circuit::new(4, units, op_preds, op_unit).unwrap()
    }

    #[test]
    fn unit_dependencies_pass_through_single_qubit_ops() {
        let c = example();
        assert_eq!(c.preds, vec![vec![], vec![0], vec![0]]);
        assert_eq!(c.succs, vec![vec![1, 2], vec![], vec![]]);
    }

    #[test]
    fn rejects_dependencies_on_later_operations() {
        let units = vec![TwoQubitUnit {
            qubits: [0, 1],
            gates: 1,
            bridge: false,
        }];
        assert!(Circuit::new(2, units, vec![vec![1], vec![]], vec![Some(0), None]).is_err());
    }
}
