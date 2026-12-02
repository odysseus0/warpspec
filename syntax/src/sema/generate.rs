//! SANY's `Generator`: builds the semantic graph of one file's modules from their syntax trees

use crate::sema::Report;
use crate::sema::graph::{Graph, NodeId};
use crate::sema::load::SourceFile;

/// SANY's `ExternalModuleTable`: the modules generated so far, by name, with the contexts
/// that EXTENDS and INSTANCE import from them
#[derive(Debug)]
pub struct ModuleTable {}

impl ModuleTable {
    /// A table holding no modules; creates the built-in operators in `graph`
    pub fn new(graph: &mut Graph) -> Self {
        let _ = graph;
        Self {}
    }
}

/// Generates the `ModuleNode` of `file`'s outermost module (and its inner modules), adds it to
/// `table`, and reports errors to `report`; `None` when generation had to stop
pub fn generate(
    graph: &mut Graph,
    table: &mut ModuleTable,
    file: &SourceFile,
    report: &mut Report,
) -> Option<NodeId> {
    let _ = (graph, table);
    report.error(
        crate::Phase::Semantic,
        &file.name,
        None,
        "semantic analysis is not implemented yet".to_owned(),
    );
    None
}
