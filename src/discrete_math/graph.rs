//! Graph theory and algorithms

use std::collections::{HashMap, HashSet, VecDeque};

/// Represents a graph using adjacency list
#[derive(Debug, Clone)]
pub struct Graph {
    adjacency_list: HashMap<usize, Vec<usize>>,
    directed: bool,
}

impl Graph {
    /// Creates a new empty graph
    pub fn new(directed: bool) -> Self {
        Self {
            adjacency_list: HashMap::new(),
            directed,
        }
    }

    /// Adds a vertex to the graph
    pub fn add_vertex(&mut self, vertex: usize) {
        self.adjacency_list.entry(vertex).or_insert_with(Vec::new);
    }

    /// Adds an edge between two vertices
    pub fn add_edge(&mut self, from: usize, to: usize) {
        self.adjacency_list.entry(from).or_insert_with(Vec::new).push(to);
        if !self.directed {
            self.adjacency_list.entry(to).or_insert_with(Vec::new).push(from);
        }
    }

    /// Performs breadth-first search from a starting vertex
    pub fn bfs(&self, start: usize) -> Vec<usize> {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        let mut result = Vec::new();

        queue.push_back(start);
        visited.insert(start);

        while let Some(vertex) = queue.pop_front() {
            result.push(vertex);

            if let Some(neighbors) = self.adjacency_list.get(&vertex) {
                for &neighbor in neighbors {
                    if !visited.contains(&neighbor) {
                        visited.insert(neighbor);
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        result
    }

    // TODO: Implement more algorithms:
    // - Depth-first search (DFS)
    // - Dijkstra's shortest path
    // - Bellman-Ford algorithm
    // - PageRank
    // - Community detection
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_creation() {
        let mut g = Graph::new(false);
        g.add_vertex(0);
        g.add_vertex(1);
        g.add_edge(0, 1);

        let bfs_result = g.bfs(0);
        assert_eq!(bfs_result.len(), 2);
    }
}
