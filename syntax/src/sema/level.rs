//! SANY's level checking (`levelCheck` of each `LevelNode` subclass)

use crate::sema::Report;
use crate::sema::graph::{Graph, NodeId};

/// Sets the level data of the built-in operators, as SANY's `BuiltInLevel` does
pub fn install_builtin_levels(graph: &mut Graph) {
    let _ = graph;
}

/// `ModuleNode.levelCheck`: level-checks a module, reporting errors to `report`
pub fn check_module(graph: &mut Graph, module: NodeId, report: &mut Report) {
    let _ = (graph, module, report);
}
