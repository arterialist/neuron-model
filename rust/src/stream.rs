//! Sparse execution of the restricted NeuronNetwork built by neuron.streams.graph.
//! No regional operations. Active axons deliver into unique postsynaptic ports
//! after one tick. A delay line carries *pre-update* potentials, never weights.
//! Dormant cells have S=M=0, no input and positive resting thresholds. Their
//! only varying quantity is F_avg, caught up in order on activation or read.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::sim::{HILLOCK_RING_LEN, MAX_MEMBRANE_POTENTIAL, MIN_MEMBRANE_POTENTIAL};

type Params = (f64, f64, f64, f64, u32, f64, [f64; 2], f64);
type Contact = (usize, f64, usize, f32, [f32; 2], f64);
type Port = (usize, usize);
const MASK: usize = HILLOCK_RING_LEN - 1;
const COLUMNS: usize = 12;

#[derive(Clone)]
struct Synapse {
    w: f64,
    fixed: f64,
    release: f64,
    modulators: [f64; 2],
    delay: usize,
    last_receipt: i64,
    last_potential: f64,
}

#[derive(Clone)]
struct Cell {
    params: Params,
    synapses: Vec<Synapse>,
    arrivals: Vec<usize>,
    m: [f64; 2],
    s: f64,
    f: f64,
    last_fire: i64,
    last_visit: i64,
    potentials: Vec<f64>,
    last_current: f64,
    scheduled: bool,
}

impl Cell {
    fn at(&self, tick: i64) -> f64 {
        let mut f = self.f;
        for t in self.last_visit..tick {
            let next = 0.875 * f + if t == self.last_fire { 0.125 } else { 0.0 };
            if next == f && t != self.last_fire {
                break;
            }
            f = next;
        }
        f
    }

    fn threshold(&self) -> f64 {
        self.params.0 + (self.params.7 * self.m[0] - self.params.3 * self.m[1])
    }

    fn window(&self, rate: f64) -> f64 {
        let c = self.params.4 as f64;
        let lo = 2.0 * c;
        let hi = self.synapses.len().max(2) as f64 * c;
        (hi - (hi - lo) * (rate * c).clamp(0., 1.)).clamp(lo, hi)
    }

    fn update(&mut self, tick: i64, id: usize, wheel: &mut [Vec<(usize, f64)>]) -> bool {
        // Sort only the active ports to preserve the reference accumulation order.
        self.arrivals.sort_unstable();
        let mut incoming = [0., 0.];
        for &port in &self.arrivals {
            let syn = &mut self.synapses[port];
            incoming[0] += syn.modulators[0];
            incoming[1] += syn.modulators[1];
            syn.last_receipt = tick;
            let v = syn.release * (syn.w + syn.fixed);
            syn.last_potential = v;
            if syn.delay == 0 {
                self.potentials.push(v);
            } else if v != 0. {
                wheel[(tick as usize + syn.delay) & MASK].push((id, v));
            }
        }
        let (_, eta, rho, _, cooldown, tau, gamma, _) = self.params;
        for k in 0..2 {
            self.m[k] = gamma[k] * self.m[k] + (1. - gamma[k]) * incoming[k];
        }
        self.f = self.at(tick);
        self.last_visit = tick;
        // neuron.py pops (arrival_tick, "hillock", value, port) tuples
        // in heap order. Even three summands can straddle a threshold.
        if self.potentials.len() > 2 {
            self.potentials.sort_unstable_by(f64::total_cmp);
        }
        self.last_current = self.potentials.iter().copied().fold(0., |s, v| s + v);
        self.s = (self.s + (1. / tau) * (-self.s + self.last_current))
            .clamp(MIN_MEMBRANE_POTENTIAL, MAX_MEMBRANE_POTENTIAL);
        self.potentials.clear();
        let fired = self.s >= self.threshold() && tick - self.last_fire >= cooldown as i64;
        if fired {
            self.last_fire = tick;
            self.s = 0.;
        }
        if eta != 0. && !self.arrivals.is_empty() {
            let dir = if (tick - self.last_fire) as f64 <= self.window(self.f) {
                1.
            } else {
                -1.
            };
            let nm = (1. + (self.m[1] - self.m[0])).max(0.);
            for &port in &self.arrivals {
                let syn = &mut self.synapses[port];
                if syn.release > 0. {
                    syn.w = (syn.w + eta * (nm * dir * syn.release - rho * syn.w)).clamp(0., 1.);
                }
            }
        }
        self.arrivals.clear();
        fired
    }

    fn trace(&self, tick: i64, port: usize, bytes: &mut Vec<u8>) {
        let active = self.last_visit == tick;
        let rate = self.at(tick);
        let s = self.synapses.get(port);
        let (weight, info, v) = match s {
            Some(syn) if syn.last_receipt == tick => (syn.w, syn.release, syn.last_potential),
            Some(syn) => (syn.w, 0., 0.),
            None if active => (1., self.last_current, self.last_current),
            None => (1., 0., 0.),
        };
        let values: [f64; COLUMNS] = [
            self.s,
            (self.last_fire == tick) as u8 as f64,
            self.last_fire as f64,
            rate,
            self.threshold(),
            self.window(rate),
            self.m[0],
            self.m[1],
            weight,
            info,
            v,
            if active { self.last_current } else { 0. },
        ];
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct StreamKernel {
    cells: Vec<Cell>,
    receptors: Vec<usize>,
    outgoing: Vec<Vec<Port>>,
    wheel: Vec<Vec<(usize, f64)>>,
    active: Vec<usize>,
    again: Vec<usize>,
    spikes: Vec<usize>,
    #[pyo3(get)]
    tick: i64,
}

#[inline]
fn schedule(queue: &mut Vec<usize>, id: usize, cell: &mut Cell) {
    if !cell.scheduled {
        queue.push(id);
        cell.scheduled = true;
    }
}

impl StreamKernel {
    fn step(&mut self, input: &[f32], output: &mut [u8]) {
        for (&id, &val) in self.receptors.iter().zip(input) {
            if val > 0. {
                let cell = &mut self.cells[id];
                cell.potentials.push(val as f64);
                schedule(&mut self.active, id, cell);
            }
        }
        for src in self.spikes.drain(..) {
            for &(id, port) in &self.outgoing[src] {
                let cell = &mut self.cells[id];
                cell.arrivals.push(port);
                schedule(&mut self.active, id, cell);
            }
        }
        for (id, v) in self.wheel[self.tick as usize & MASK].drain(..) {
            let cell = &mut self.cells[id];
            cell.potentials.push(v);
            schedule(&mut self.active, id, cell);
        }
        for id in self.active.drain(..) {
            let cell = &mut self.cells[id];
            cell.scheduled = false;
            if cell.update(self.tick, id, &mut self.wheel) {
                self.spikes.push(id);
                output[id >> 3] |= 1 << (id & 7);
            }
            if cell.s != 0. || cell.m != [0., 0.] {
                schedule(&mut self.again, id, cell);
            }
        }
        std::mem::swap(&mut self.active, &mut self.again);
        self.tick += 1;
    }
}

#[pymethods]
impl StreamKernel {
    #[new]
    fn new(
        params: Vec<Params>,
        inputs: Vec<Vec<Contact>>,
        receptors: Vec<usize>,
    ) -> PyResult<Self> {
        let n = params.len();
        if n == 0 || inputs.len() != n || receptors.is_empty() {
            return Err(PyValueError::new_err("need cells, inputs and receptors"));
        }
        let mut external = vec![false; n];
        for &id in &receptors {
            if id >= n || external[id] {
                return Err(PyValueError::new_err("invalid or repeated receptor"));
            }
            external[id] = true;
        }
        let mut cells = Vec::with_capacity(n);
        let mut outgoing = vec![vec![]; n];
        for (id, (p, edges)) in params.into_iter().zip(inputs).enumerate() {
            let (r, eta, rho, drop, cooldown, tau, g, rise) = p;
            if edges.is_empty() != external[id]
                || edges.len() >= 4096
                || ![r, eta, rho, drop, tau, rise]
                    .iter()
                    .all(|x| x.is_finite() && x.abs() <= 1e15)
                || r <= 0.
                || eta < 0.
                || rho < 0.
                || !(1..=1_000_000).contains(&cooldown)
                || tau < 1.
                || !g.iter().all(|x| (0.0..=1.0).contains(x))
            {
                return Err(PyValueError::new_err("invalid cell or input geometry"));
            }
            let mut synapses = Vec::with_capacity(edges.len());
            for (port, (src, w, delay, x, m, fixed)) in edges.into_iter().enumerate() {
                if src >= n
                    || !(-100.0..=100.0).contains(&w)
                    || (eta != 0. && !(0.0..=1.0).contains(&w))
                    || delay > MASK
                    || !x.is_finite()
                    || x < 0.
                    || !m.iter().all(|v| v.is_finite())
                    || !fixed.is_finite()
                    || fixed.abs() > 1e15
                {
                    return Err(PyValueError::new_err("invalid synapse"));
                }
                outgoing[src].push((id, port));
                synapses.push(Synapse {
                    w,
                    fixed,
                    delay,
                    release: x as f64,
                    modulators: m.map(f64::from),
                    last_receipt: -2,
                    last_potential: 0.,
                });
            }
            cells.push(Cell {
                params: p,
                synapses,
                arrivals: vec![],
                m: [0., 0.],
                s: 0.,
                f: 0.,
                last_fire: -1_000_000,
                last_visit: -1,
                potentials: vec![],
                last_current: 0.,
                scheduled: false,
            });
        }
        Ok(Self {
            cells,
            receptors,
            outgoing,
            wheel: vec![vec![]; HILLOCK_RING_LEN],
            active: vec![],
            again: vec![],
            spikes: vec![],
            tick: 0,
        })
    }

    /// Clone includes axonal releases, delayed dendritic potentials and the lazy rate clock.
    fn branch(&self) -> Self {
        self.clone()
    }

    /// Experimental intervention on an isolated copy. Sever selected axons
    /// before their next delivery. Dendritic events already in flight remain.
    fn cut_branch(&self, ports: Vec<Port>) -> PyResult<Self> {
        let mut cuts = std::collections::HashSet::with_capacity(ports.len());
        for (id, port) in ports {
            if id >= self.cells.len()
                || port >= self.cells[id].synapses.len()
                || !cuts.insert((id, port))
            {
                return Err(PyValueError::new_err("invalid, external or duplicated cut"));
            }
        }
        let mut fork = self.clone();
        for terminals in &mut fork.outgoing {
            terminals.retain(|entry| !cuts.remove(entry));
        }
        if !cuts.is_empty() {
            return Err(PyValueError::new_err("projection already absent"));
        }
        Ok(fork)
    }

    /// One receptor vector on the first tick of each fixed sampling period.
    /// Zero padding supplies no inputs. Trace selection never changes the dynamics.
    fn run<'py>(
        &mut self,
        py: Python<'py>,
        values: &[u8],
        period: usize,
        ports: Vec<Port>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let x = crate::bytes_as_f32_slice(values)?;
        let width = self.receptors.len();
        if period == 0 || x.len() % width != 0 || x.iter().any(|v| !v.is_finite() || *v < 0.) {
            return Err(PyValueError::new_err("invalid receptor input"));
        }
        for &(id, port) in &ports {
            if id >= self.cells.len() || port >= self.cells[id].synapses.len().max(1) {
                return Err(PyValueError::new_err("invalid trace port"));
            }
        }
        let stride = self.cells.len().div_ceil(8);
        let err = || PyValueError::new_err("stream too large, submit in chunks");
        let ticks = (x.len() / width).checked_mul(period).ok_or_else(err)?;
        let size = ticks.checked_mul(stride).ok_or_else(err)?;
        let extra = ticks
            .checked_mul(ports.len())
            .and_then(|s| s.checked_mul(COLUMNS * 8))
            .ok_or_else(err)?;
        if size.saturating_add(extra) > 1 << 29 || self.tick as usize + ticks >= 1usize << 52 {
            return Err(err());
        }
        let mut output = vec![0u8; size];
        let mut trace = Vec::with_capacity(extra);
        py.allow_threads(|| {
            let mut rows = output.chunks_exact_mut(stride);
            for frame in x.chunks_exact(width) {
                for t in 0..period {
                    self.step(if t == 0 { frame } else { &[] }, rows.next().unwrap());
                    for &(id, port) in &ports {
                        self.cells[id].trace(self.tick - 1, port, &mut trace);
                    }
                }
            }
        });
        Ok((PyBytes::new(py, &output), PyBytes::new(py, &trace)))
    }
}
