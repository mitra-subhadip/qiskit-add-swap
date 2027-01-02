//! Turning the router's answer back into a complete circuit.

use crate::{Circuit, Step};

/// One instruction of the routed circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Emit {
    Swap(u32, u32),
    /// An operation of the original circuit, by index.
    Op(u32),
    /// Operation `.0` belongs to a unit that runs as a BRIDGE through physical
    /// qubit `.1`. Only the two-qubit gate needs expanding. A single-qubit
    /// operation tagged this way runs as it is.
    Bridge(u32, u32),
}

/// Writes out the routed circuit: the router's SWAPs with every original
/// operation slotted in around them.
///
/// The router only decided the order of the units. Everything else
/// (single-qubit gates, measurements and so on) goes in as late as it can: just
/// before the first unit that needs it, or at the very end if no unit does.
/// Each operation still comes after everything it depends on, so the result
/// does the same thing as the original circuit, except that the qubits finish
/// in a different arrangement.
pub fn schedule(circuit: &Circuit, steps: &[Step]) -> Vec<Emit> {
    let ops = circuit.op_preds.len();
    let mut members = vec![Vec::new(); circuit.units.len()];
    for (op, unit) in circuit.op_unit.iter().enumerate() {
        if let Some(unit) = unit {
            members[*unit as usize].push(op as u32);
        }
    }
    let mut placed = vec![false; ops];
    let mut out = Vec::with_capacity(ops + steps.len());
    for &step in steps {
        let unit = match step {
            Step::Swap(p, q) => {
                out.push(Emit::Swap(p, q));
                continue;
            }
            Step::Unit(unit) | Step::Bridge(unit, _) => unit as usize,
        };
        let emit = |op| match step {
            Step::Bridge(_, middle) => Emit::Bridge(op, middle),
            _ => Emit::Op(op),
        };
        // Collect the loose operations this unit is waiting for. We can stop at
        // any ancestor that belongs to a unit: the router has already run it,
        // and everything behind it was written out then.
        let mut needed = Vec::new();
        let mut stack: Vec<u32> = members[unit]
            .iter()
            .flat_map(|&op| &circuit.op_preds[op as usize])
            .copied()
            .collect();
        while let Some(op) = stack.pop() {
            let i = op as usize;
            if !placed[i] && circuit.op_unit[i].is_none() {
                placed[i] = true;
                needed.push(op);
                stack.extend(&circuit.op_preds[i]);
            }
        }
        needed.sort_unstable();
        for &op in &needed {
            placed[op as usize] = true;
            out.push(Emit::Op(op));
        }
        for &op in &members[unit] {
            placed[op as usize] = true;
            out.push(emit(op));
        }
    }
    out.extend(
        (0..ops as u32)
            .filter(|&op| !placed[op as usize])
            .map(Emit::Op),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TwoQubitUnit;

    #[test]
    fn operations_are_placed_just_before_the_units_that_need_them() {
        // 0: CZ(0,1)  1: H(1)  2: CZ(1,2)  3: X(0)  4: CZ(0,2)  5: measure(1)
        let units = vec![
            TwoQubitUnit {
                qubits: [0, 1],
                gates: 1,
                bridge: false,
            },
            TwoQubitUnit {
                qubits: [1, 2],
                gates: 1,
                bridge: false,
            },
            TwoQubitUnit {
                qubits: [0, 2],
                gates: 1,
                bridge: false,
            },
        ];
        let op_preds = vec![vec![], vec![0], vec![1], vec![0], vec![2, 3], vec![2]];
        let op_unit = vec![Some(0), None, Some(1), None, Some(2), None];
        let circuit = Circuit::new(3, units, op_preds, op_unit).unwrap();
        let steps = [
            Step::Unit(0),
            Step::Swap(5, 6),
            Step::Unit(1),
            Step::Unit(2),
        ];
        use Emit::{Op, Swap};
        assert_eq!(
            schedule(&circuit, &steps),
            vec![Op(0), Swap(5, 6), Op(1), Op(2), Op(3), Op(4), Op(5)]
        );
    }
}
