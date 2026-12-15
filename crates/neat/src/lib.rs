#![feature(explicit_tail_calls)]
#![expect(incomplete_features)]

//! NEAT: NeuroEvolution of Augmenting Topologies (Stanley and Miikkulainen, 2002).

pub mod config;
pub mod genome;
pub mod phenotype;
pub mod population;
pub mod reference;

pub use config::{Activation, NeatConfig, StateReset};
pub use genome::Genome;
pub use phenotype::{NetState, Phenotype};
pub use population::{GenerationReport, Population};

#[cfg(test)]
mod tests;
