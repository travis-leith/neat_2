//! HyperNEAT (Stanley, D'Ambrosio, and Gauci, 2009). NEAT evolves a CPPN: a network that computes the
//! weights of a larger network (the substrate) from the board coordinates of the substrate nodes.
//! Thus a regularity of the board, for example the lines of tic-tac-toe, needs only one pattern in the CPPN.

use arena::{Game, Geometry, Player};
use neat::{Activation, Genome, NetState, Phenotype, StateReset};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HyperNeatConfig {
    /// A CPPN output with an absolute value below this threshold gives no connection (weight 0).
    pub weight_threshold: f64,
    /// The largest absolute weight of the substrate.
    pub weight_scale: f64,
    /// The number of hidden planes in the one hidden layer. Each plane has one node at each move
    /// coordinate. 0 means no hidden layer.
    pub hidden_planes: usize,
    /// The activation function of the hidden substrate nodes. The output nodes have none.
    pub hidden_activation: Activation,
}

impl Default for HyperNeatConfig {
    fn default() -> Self {
        Self {
            weight_threshold: 0.2,
            weight_scale: 3.0,
            hidden_planes: 1,
            hidden_activation: Activation::Relu,
        }
    }
}

/// The CPPN inputs: the coordinates `(x1, y1)` of the source node and `(x2, y2)` of the target node.
pub const CPPN_INPUTS: u32 = 4;

/// The index of the CPPN output for each connection group. With `P` input planes and `H` hidden planes,
/// the order is: input plane `p` to hidden plane `q` (index `p * H + q`); input plane `p` to the outputs;
/// hidden plane `q` to the outputs; the biases of hidden plane `q`; the output biases.
/// A bias is queried with the target node as `(x2, y2)` and `(0, 0)` as the source.
#[derive(Clone, Copy, Debug)]
struct Groups {
    input_planes: usize,
    hidden_planes: usize,
}

impl Groups {
    const fn input_hidden(self, p: usize, q: usize) -> usize {
        p * self.hidden_planes + q
    }

    const fn input_output(self, p: usize) -> usize {
        self.input_planes * self.hidden_planes + p
    }

    const fn hidden_output(self, q: usize) -> usize {
        self.input_planes * self.hidden_planes + self.input_planes + q
    }

    const fn hidden_bias(self, q: usize) -> usize {
        self.hidden_output(self.hidden_planes) + q
    }

    const fn output_bias(self) -> usize {
        self.hidden_bias(self.hidden_planes)
    }

    const fn count(self) -> usize {
        self.output_bias() + 1
    }
}

const fn groups<G: Geometry>(config: &HyperNeatConfig) -> Groups {
    Groups {
        input_planes: G::PLANES,
        hidden_planes: config.hidden_planes,
    }
}

/// The number of CPPN outputs: one for each connection group (see `Groups`).
pub const fn cppn_outputs<G: Geometry>(config: &HyperNeatConfig) -> u32 {
    groups::<G>(config).count() as u32
}

/// The substrate weight for a CPPN output: 0 below the threshold, otherwise scaled to the weight range.
fn express(output: f64, config: &HyperNeatConfig) -> f64 {
    let w = output.clamp(-1.0, 1.0);
    if w.abs() < config.weight_threshold {
        0.0
    } else {
        w.signum() * (w.abs() - config.weight_threshold) / (1.0 - config.weight_threshold)
            * config.weight_scale
    }
}

/// A layered network with a fixed structure, which a CPPN develops.
#[derive(Clone, Debug)]
pub struct Substrate {
    inputs: usize,
    hidden: usize,
    outputs: usize,
    /// `input_hidden[h * inputs + i]`.
    input_hidden: Vec<f64>,
    hidden_bias: Vec<f64>,
    /// `hidden_output[o * hidden + h]`.
    hidden_output: Vec<f64>,
    /// `input_output[o * inputs + i]`.
    input_output: Vec<f64>,
    output_bias: Vec<f64>,
    activation: Activation,
}

/// The CPPN outputs for one query.
fn query(cppn: &Phenotype, coordinates: [f64; 4]) -> Vec<f64> {
    let state = cppn.activate(coordinates.into_iter(), cppn.cleared(NetState::default()));
    cppn.output_values(&state).collect()
}

impl Substrate {
    /// Builds the substrate of `G` from a CPPN genome. The CPPN must be feed-forward.
    /// Hidden node `q * MOVE_COUNT + c` is in hidden plane `q`, at the coordinates of move `c`.
    pub fn develop<G: Geometry>(cppn: &Genome, config: &HyperNeatConfig) -> Self {
        let net = Phenotype::compile(cppn, StateReset::PerMove);
        let (inputs, outputs) = (G::INPUT_LEN, G::MOVE_COUNT);
        let hidden = config.hidden_planes * outputs;
        let g = groups::<G>(config);
        let weight = |from: (f64, f64), to: (f64, f64), output: usize| {
            express(query(&net, [from.0, from.1, to.0, to.1])[output], config)
        };
        let hidden_cell = |h: usize| (h / outputs, G::move_coordinates(h % outputs));
        Self {
            inputs,
            hidden,
            outputs,
            input_hidden: (0..hidden)
                .flat_map(|h| (0..inputs).map(move |i| (h, i)))
                .map(|(h, i)| {
                    let (x, y, p) = G::input_coordinates(i);
                    let (q, to) = hidden_cell(h);
                    weight((x, y), to, g.input_hidden(p, q))
                })
                .collect(),
            hidden_bias: (0..hidden)
                .map(|h| {
                    let (q, to) = hidden_cell(h);
                    weight((0.0, 0.0), to, g.hidden_bias(q))
                })
                .collect(),
            hidden_output: (0..outputs)
                .flat_map(|o| (0..hidden).map(move |h| (o, h)))
                .map(|(o, h)| {
                    let (q, from) = hidden_cell(h);
                    weight(from, G::move_coordinates(o), g.hidden_output(q))
                })
                .collect(),
            input_output: (0..outputs)
                .flat_map(|o| (0..inputs).map(move |i| (o, i)))
                .map(|(o, i)| {
                    let (x, y, p) = G::input_coordinates(i);
                    weight((x, y), G::move_coordinates(o), g.input_output(p))
                })
                .collect(),
            output_bias: (0..outputs)
                .map(|o| weight((0.0, 0.0), G::move_coordinates(o), g.output_bias()))
                .collect(),
            activation: config.hidden_activation,
        }
    }

    /// The number of connections with a weight that is not 0, including biases.
    pub fn connections(&self) -> usize {
        [
            &self.input_hidden,
            &self.hidden_bias,
            &self.hidden_output,
            &self.input_output,
            &self.output_bias,
        ]
        .iter()
        .map(|w| w.iter().filter(|&&v| v != 0.0).count())
        .sum()
    }

    /// The index of the highest output. If outputs are equal, the lowest index.
    // Performance exception: the inputs and the hidden values go into reused buffers, so that game play
    // does not allocate (NFR-P2). The buffers are the player state.
    fn best_output(
        &self,
        encoding: impl Iterator<Item = f64>,
        NetState { mut prev, mut curr }: NetState,
    ) -> (usize, NetState) {
        prev.clear();
        prev.extend(encoding);
        curr.clear();
        curr.extend((0..self.hidden).map(|h| {
            let row = &self.input_hidden[h * self.inputs..(h + 1) * self.inputs];
            let sum: f64 = row.iter().zip(&prev).map(|(w, x)| w * x).sum();
            self.activation.apply(sum + self.hidden_bias[h])
        }));
        let output = |o: usize| {
            let from_inputs: f64 = self.input_output[o * self.inputs..(o + 1) * self.inputs]
                .iter()
                .zip(&prev)
                .map(|(w, x)| w * x)
                .sum();
            let from_hidden: f64 = self.hidden_output[o * self.hidden..(o + 1) * self.hidden]
                .iter()
                .zip(&curr)
                .map(|(w, h)| w * h)
                .sum();
            from_inputs + from_hidden + self.output_bias[o]
        };
        let (best, _) = (0..self.outputs).fold((0, f64::NEG_INFINITY), |(bi, bv), o| {
            let v = output(o);
            if v > bv { (o, v) } else { (bi, bv) }
        });
        (best, NetState { prev, curr })
    }
}

/// A HyperNEAT bot. It selects the move with the highest output, from all outputs (no masking).
impl<G: Game> Player<G> for Substrate {
    type State = NetState;

    fn reset(&self, state: NetState, _seed: u64) -> NetState {
        state
    }

    fn select_move(&self, position: G::Position, state: NetState) -> (G::Move, NetState) {
        let (best, state) = self.best_output(G::encode(position), state);
        (G::move_from_index(best), state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neat::NeatConfig;
    use neat::genome::{ConnectionGene, NodeKind};

    /// A two-cell game: input plane 0 at x = -1 and x = 1, plane 1 likewise; two moves.
    struct Line;

    impl Game for Line {
        type Position = [u8; 2];
        type Move = u8;
        const NAME: &'static str = "line";
        const INPUT_LEN: usize = 4;
        const MOVE_COUNT: usize = 2;
        const MAX_SIDE_MOVES: u32 = 1;
        fn initial() -> [u8; 2] {
            [0, 0]
        }
        fn side_to_move(_: [u8; 2]) -> arena::Side {
            arena::Side::First
        }
        fn legal_moves(_: [u8; 2]) -> impl Iterator<Item = u8> {
            0..2
        }
        fn apply(p: [u8; 2], _: u8) -> [u8; 2] {
            p
        }
        fn outcome(_: [u8; 2]) -> Option<arena::Outcome> {
            None
        }
        fn render(_: [u8; 2]) -> String {
            String::new()
        }
        fn parse_move(_: &str) -> Option<u8> {
            None
        }
        fn move_hint() -> &'static str {
            ""
        }
        fn encode(p: [u8; 2]) -> impl Iterator<Item = f64> {
            [f64::from(p[0]), f64::from(p[1]), 0.0, 0.0].into_iter()
        }
        fn move_from_index(i: usize) -> u8 {
            i as u8
        }
    }

    impl Geometry for Line {
        const PLANES: usize = 2;
        fn input_coordinates(i: usize) -> (f64, f64, usize) {
            (if i % 2 == 0 { -1.0 } else { 1.0 }, 0.0, i / 2)
        }
        fn move_coordinates(i: usize) -> (f64, f64) {
            (if i == 0 { -1.0 } else { 1.0 }, 0.0)
        }
    }

    /// A CPPN without hidden nodes in which only the bias reaches output `group`, with `weight`.
    fn constant_cppn(config: &HyperNeatConfig, group: usize, weight: f64) -> Genome {
        let neat = NeatConfig {
            output_activation: Activation::Identity,
            ..NeatConfig::default()
        };
        let g = Genome::initial(CPPN_INPUTS, cppn_outputs::<Line>(config), &neat, 0);
        let bias = g
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::Bias)
            .expect("bias")
            .id;
        let target = bias + 1 + group as u32;
        Genome {
            connections: g
                .connections
                .iter()
                .map(|c| ConnectionGene {
                    weight: if c.source == bias && c.target == target {
                        weight
                    } else {
                        0.0
                    },
                    ..*c
                })
                .collect(),
            ..g
        }
    }

    #[test]
    fn weights_below_the_threshold_are_not_expressed_and_others_are_scaled() {
        let config = HyperNeatConfig::default();
        assert_eq!(express(0.1, &config), 0.0);
        assert_eq!(express(-0.15, &config), 0.0);
        assert!((express(1.0, &config) - 3.0).abs() < 1e-12);
        assert!((express(-0.6, &config) + 1.5).abs() < 1e-12);
        assert!((express(5.0, &config) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn a_constant_cppn_gives_the_same_weight_to_all_connections_of_its_group() {
        let config = HyperNeatConfig::default();
        assert_eq!(cppn_outputs::<Line>(&config), 7);
        // Group 2 is plane 0 to output.
        let s = Substrate::develop::<Line>(&constant_cppn(&config, 2, 1.0), &config);
        assert_eq!(s.input_output, vec![3.0, 3.0, 0.0, 0.0, 3.0, 3.0, 0.0, 0.0]);
        assert!(
            s.input_hidden
                .iter()
                .chain(&s.hidden_output)
                .chain(&s.hidden_bias)
                .chain(&s.output_bias)
                .all(|&w| w == 0.0)
        );
        assert_eq!(s.connections(), 4);
    }

    #[test]
    fn substrate_selects_the_highest_output_and_the_lowest_index_on_a_tie() {
        let config = HyperNeatConfig {
            hidden_planes: 0,
            ..HyperNeatConfig::default()
        };
        assert_eq!(cppn_outputs::<Line>(&config), 3);
        // Output bias group (2) for both outputs: equal outputs, so move 0.
        let s = Substrate::develop::<Line>(&constant_cppn(&config, 2, 0.5), &config);
        let (mv, _) = Player::<Line>::select_move(&s, [1, 0], NetState::default());
        assert_eq!(mv, 0);
        assert_eq!(s.output_bias.len(), 2);
    }

    #[test]
    fn cppn_output_groups_follow_the_documented_order() {
        let one = groups::<Line>(&HyperNeatConfig::default());
        assert_eq!(
            (
                one.input_hidden(1, 0),
                one.input_output(0),
                one.hidden_output(0),
                one.hidden_bias(0),
                one.output_bias()
            ),
            (1, 2, 4, 5, 6)
        );
        let four = groups::<Line>(&HyperNeatConfig {
            hidden_planes: 4,
            ..HyperNeatConfig::default()
        });
        assert_eq!(four.count(), 2 * 4 + 2 + 4 + 4 + 1);
        assert_eq!(
            (
                four.input_hidden(1, 3),
                four.input_output(1),
                four.hidden_output(3)
            ),
            (7, 9, 13)
        );
    }

    #[test]
    fn each_hidden_plane_uses_its_own_cppn_output() {
        let config = HyperNeatConfig {
            hidden_planes: 2,
            ..HyperNeatConfig::default()
        };
        let g = groups::<Line>(&config);
        // Only the biases of hidden plane 1 are not 0.
        let s = Substrate::develop::<Line>(&constant_cppn(&config, g.hidden_bias(1), 1.0), &config);
        assert_eq!(s.hidden_bias, vec![0.0, 0.0, 3.0, 3.0]);
    }
}
