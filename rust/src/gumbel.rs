//! Gumbel 탐색의 트리와 계산. `ai/gumbel.py` 를 그대로 옮긴 것이다 — 식의 뜻은 거기에 적혀 있다.
//!
//! 더하고 곱하는 순서까지 Python 과 같아야 같은 수를 둔다. 순서를 바꾸지 않는다 (ADR-0008).

use crate::rules::{Move, Rules, Side, Tower, board_hash, opponent};

const LOW_LOGIT: f64 = -1e9;
const RESCALE_EPSILON: f64 = 1e-8;
const PAIRWISE_BLOCK: usize = 128;
const PAIRWISE_LANES: usize = 8;

#[derive(Clone, Copy)]
pub struct GumbelSettings {
    pub simulations: usize,
    pub considered: usize,
    pub c_visit: f64,
    pub c_scale: f64,
    pub gumbel_scale: f64,
}

/// 대국에서 실제로 지나온 국면. 반복은 이것과 트리의 조상을 함께 센다. 판은 손패 칸까지 담는다.
pub struct Played {
    cells: usize,
    boards: Vec<Tower>,
    nodes: Vec<PlayedNode>,
}

#[derive(Clone, Copy)]
pub struct PlayedNode {
    pub side: Side,
    pub ply: u32,
    pub earlier_occurrences: u32,
    hash: u64,
}

impl Played {
    pub fn new(cells: usize) -> Played {
        Played { cells, boards: Vec::new(), nodes: Vec::new() }
    }

    pub fn push(&mut self, board: &[Tower], side: Side, ply: u32) {
        let hash = board_hash(board, side);
        let earlier_occurrences = self.occurrences(board, side, hash, self.nodes.len());
        self.boards.extend_from_slice(board);
        self.nodes.push(PlayedNode { side, ply, earlier_occurrences, hash });
    }

    /// 마지막 국면을 뺀다. 탐색 AI 가 수를 두었다 무르며 쓴다.
    pub fn pop(&mut self) {
        self.nodes.pop();
        self.boards.truncate(self.nodes.len() * self.cells);
    }

    /// 앞의 `count` 국면에서 같은 판이 나온 횟수. 가장 최근의 같은 판에서 이어 센다.
    ///
    /// 말이 줄어든 곳에서 멈추는 지름길을 쓰지 않는다. 손패를 놓는 게임에서는 틀린다 (ADR-0012).
    fn occurrences(&self, board: &[Tower], side: Side, hash: u64, count: usize) -> u32 {
        for index in (0..count).rev() {
            let node = &self.nodes[index];
            if node.hash == hash && node.side == side && self.board(index) == board {
                return node.earlier_occurrences + 1;
            }
        }
        0
    }

    pub fn board(&self, index: usize) -> &[Tower] {
        &self.boards[index * self.cells..(index + 1) * self.cells]
    }

    pub fn last(&self) -> (PlayedNode, &[Tower]) {
        let index = self.nodes.len() - 1;
        (self.nodes[index], self.board(index))
    }
}

const NONE: u32 = u32::MAX;

struct Node {
    parent: u32,
    side: Side,
    ply: u32,
    earlier_occurrences: u32,
    hash: u64,
    /// 끝난 국면이면 둘 차례인 쪽 시점의 결과.
    terminal_value: Option<f64>,
    raw_value: f64,
    /// 자식들의 자리 `[start, start + count)`.
    start: usize,
    count: usize,
}

/// 탐색 한 번의 결과 (`ai.mcts.SearchResult`).
pub struct Found {
    pub chosen: usize,
    pub improved: Vec<f64>,
    pub value: f64,
    pub improved_value: f64,
    pub surprise: f64,
}

/// 새 국면에 닿았을 때의 다음 일.
pub enum Reached {
    /// 신경망의 답이 있어야 이어 간다.
    Asks,
    /// 규칙으로 평가했다.
    Ended,
}

/// 한 국면의 트리. 자식마다의 값은 합법수 순서로 이어 붙여 둔다. 탐색마다 비우고 다시 쓴다.
pub struct Tree {
    cells: usize,
    actions: usize,
    settings: GumbelSettings,
    nodes: Vec<Node>,
    boards: Vec<Tower>,
    moves: Vec<Move>,
    logits: Vec<f64>,
    priors: Vec<f64>,
    floored_priors: Vec<f64>,
    children: Vec<u32>,
    visits: Vec<u32>,
    value_sums: Vec<f64>,
    noisy_logits: Vec<f64>,
    schedule: Vec<u32>,
    /// 지금 내려온 길: (노드, 자식의 번호). 마지막이 `leaf` 로 온 수다.
    path: Vec<(u32, u32)>,
    leaf: u32,
    // 아래는 계산에 다시 쓰는 자리다.
    found_moves: Vec<Move>,
    board: Vec<Tower>,
    completed: Vec<f64>,
    sigma: Vec<f64>,
    scores: Vec<f64>,
    weighted: Vec<f64>,
    weights: Vec<f64>,
}

impl Tree {
    pub fn new(rules: &Rules, settings: GumbelSettings) -> Tree {
        Tree {
            cells: rules.cells,
            actions: rules.action_space_size(),
            settings,
            nodes: Vec::new(),
            boards: Vec::new(),
            moves: Vec::new(),
            logits: Vec::new(),
            priors: Vec::new(),
            floored_priors: Vec::new(),
            children: Vec::new(),
            visits: Vec::new(),
            value_sums: Vec::new(),
            noisy_logits: Vec::new(),
            schedule: Vec::new(),
            path: Vec::new(),
            leaf: 0,
            found_moves: Vec::new(),
            board: Vec::new(),
            completed: Vec::new(),
            sigma: Vec::new(),
            scores: Vec::new(),
            weighted: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// 끝나지 않은 국면과 그 합법수에서 새로 시작한다. 루트가 평가를 기다린다.
    pub fn begin(&mut self, node: PlayedNode, board: &[Tower], moves: &[Move]) {
        self.nodes.clear();
        self.boards.clear();
        self.moves.clear();
        self.logits.clear();
        self.priors.clear();
        self.floored_priors.clear();
        self.children.clear();
        self.visits.clear();
        self.value_sums.clear();
        self.path.clear();
        self.boards.extend_from_slice(board);
        self.nodes.push(Node {
            parent: NONE,
            side: node.side,
            ply: node.ply,
            earlier_occurrences: node.earlier_occurrences,
            hash: node.hash,
            terminal_value: None,
            raw_value: 0.0,
            start: 0,
            count: 0,
        });
        self.leaf = 0;
        self.open_children(0, moves);
    }

    fn open_children(&mut self, node: usize, moves: &[Move]) {
        let start = self.moves.len();
        let end = start + moves.len();
        self.moves.extend_from_slice(moves);
        self.children.resize(end, NONE);
        self.visits.resize(end, 0);
        self.value_sums.resize(end, 0.0);
        self.nodes[node].start = start;
        self.nodes[node].count = moves.len();
    }

    /// 평가를 기다리는 국면.
    pub fn leaf_board(&self) -> &[Tower] {
        let start = self.leaf as usize * self.cells;
        &self.boards[start..start + self.cells]
    }

    /// 평가를 기다리는 국면의 (차례, `ply`, 앞선 출현 횟수).
    pub fn leaf_state(&self) -> (Side, u32, u32) {
        let node = &self.nodes[self.leaf as usize];
        (node.side, node.ply, node.earlier_occurrences)
    }

    pub fn leaf_moves(&self) -> &[Move] {
        let node = &self.nodes[self.leaf as usize];
        &self.moves[node.start..node.start + node.count]
    }

    pub fn root_moves(&self) -> &[Move] {
        &self.moves[..self.nodes[0].count]
    }

    pub fn root_visits(&self) -> &[u32] {
        &self.visits[..self.nodes[0].count]
    }

    /// 기다리던 국면의 답(합법수 순서의 로짓과 가치)을 넣는다 (`GumbelSearch._expand` 의 뒤쪽).
    pub fn answer(&mut self, legal: &[f32], value: f64) {
        let node = &mut self.nodes[self.leaf as usize];
        debug_assert_eq!(legal.len(), node.count);
        // 자식의 자리는 국면을 만든 순서이고, 답도 그 순서로 온다.
        debug_assert_eq!(self.logits.len(), node.start);
        node.raw_value = value;
        let mut top = f64::NEG_INFINITY;
        for &logit in legal {
            top = top.max(logit as f64);
        }
        let start = self.logits.len();
        self.weights.clear();
        for &logit in legal {
            let shifted = logit as f64 - top;
            self.logits.push(shifted);
            self.weights.push(shifted.exp());
        }
        let total = numpy_sum(&self.weights);
        for &weight in &self.weights {
            let prior = weight / total;
            self.priors.push(prior);
            self.floored_priors.push(f64::MIN_POSITIVE.max(prior));
        }
        debug_assert_eq!(self.logits.len(), start + legal.len());
    }

    pub fn needs_noise(&self) -> bool {
        self.settings.gumbel_scale != 0.0
    }

    /// 루트의 답을 받은 뒤 노이즈(합법수 순서)를 더하고 일정을 정한다.
    pub fn prepare_root(&mut self, noise: &[f64]) {
        let count = self.nodes[0].count;
        self.noisy_logits.clear();
        if !self.needs_noise() {
            self.noisy_logits.extend(self.logits[..count].iter().map(|logit| 0.0 + logit));
        } else {
            let scale = self.settings.gumbel_scale;
            self.noisy_logits.extend(
                noise
                    .iter()
                    .zip(&self.logits[..count])
                    .map(|(gumbel, logit)| scale * gumbel + logit),
            );
        }
        self.schedule =
            considered_visits(self.settings.considered.min(count), self.settings.simulations);
    }

    /// 루트에서 내려가 새 국면 하나(또는 끝난 국면)에 닿는다. 끝난 국면이면 거슬러 올리기까지 한다.
    pub fn descend(&mut self, rules: &Rules, played: &Played, simulation: usize) -> Reached {
        self.path.clear();
        let mut node = 0usize;
        self.compute_sigma(0);
        let mut index = self.best_considered(self.schedule[simulation]);
        loop {
            self.path.push((node as u32, index as u32));
            let slot = self.nodes[node].start + index;
            let child = self.children[slot];
            if child == NONE {
                let child = self.add_child(rules, played, node, slot);
                return match self.nodes[child].terminal_value {
                    Some(value) => {
                        self.backup(value);
                        Reached::Ended
                    }
                    None => Reached::Asks,
                };
            }
            node = child as usize;
            if let Some(value) = self.nodes[node].terminal_value {
                self.backup(value);
                return Reached::Ended;
            }
            index = self.select_interior(node);
        }
    }

    /// 기다리던 국면의 가치를 거슬러 올린다.
    pub fn backup_leaf(&mut self) {
        self.backup(self.nodes[self.leaf as usize].raw_value);
    }

    /// `value` 는 닿은 국면에서 둘 차례인 쪽 시점이다. 그 국면으로 온 수를 둔 쪽은 상대다.
    fn backup(&mut self, mut value: f64) {
        for &(node, index) in self.path.iter().rev() {
            value = -value;
            let slot = self.nodes[node as usize].start + index as usize;
            self.visits[slot] += 1;
            self.value_sums[slot] += value;
        }
    }

    /// `slot` 의 수를 둔 국면을 더하고 그 번호를 돌려준다.
    fn add_child(&mut self, rules: &Rules, played: &Played, node: usize, slot: usize) -> usize {
        let parent_start = node * self.cells;
        self.board.clear();
        self.board.extend_from_slice(&self.boards[parent_start..parent_start + self.cells]);
        rules.apply(&mut self.board, self.nodes[node].side, self.moves[slot]);
        let side = opponent(self.nodes[node].side);
        let ply = self.nodes[node].ply + 1;
        let hash = board_hash(&self.board, side);
        let earlier_occurrences = self.occurrences(played, node, side, hash);
        let child = self.nodes.len();
        self.children[slot] = child as u32;
        self.boards.extend_from_slice(&self.board);
        let mut moves = std::mem::take(&mut self.found_moves);
        let ending = rules.evaluate(&self.board, side, ply, earlier_occurrences, &mut moves);
        self.nodes.push(Node {
            parent: node as u32,
            side,
            ply,
            earlier_occurrences,
            hash,
            terminal_value: ending.map(|ending| ending.value_for(side)),
            raw_value: 0.0,
            start: 0,
            count: 0,
        });
        if ending.is_none() {
            self.leaf = child as u32;
            self.open_children(child, &moves);
        }
        self.found_moves = moves;
        child
    }

    /// `node` 까지의 경로에서 `self.board` 와 같은 판이 나온 횟수. 트리의 조상 다음에 대국을 본다.
    fn occurrences(&self, played: &Played, node: usize, side: Side, hash: u64) -> u32 {
        let mut ancestor = node;
        // 루트는 대국의 마지막 국면이라 대국 쪽에서 본다.
        while ancestor != 0 {
            let seen = &self.nodes[ancestor];
            let start = ancestor * self.cells;
            if seen.hash == hash
                && seen.side == side
                && self.boards[start..start + self.cells] == self.board[..]
            {
                return seen.earlier_occurrences + 1;
            }
            ancestor = seen.parent as usize;
        }
        played.occurrences(&self.board, side, hash, played.nodes.len())
    }

    /// `GumbelSearch._completed`: `self.completed` 를 채우고 mixed value 를 돌려준다.
    fn complete(&mut self, node: usize) -> f64 {
        let Node { start, count, raw_value, .. } = self.nodes[node];
        let visits = &self.visits[start..start + count];
        let sums = &self.value_sums[start..start + count];
        let floored = &self.floored_priors[start..start + count];
        let total: u32 = visits.iter().sum();
        let mut weighted = 0.0;
        if total > 0 {
            self.weights.clear();
            self.weighted.clear();
            for index in 0..count {
                if visits[index] > 0 {
                    self.weights.push(floored[index]);
                    self.weighted.push(floored[index] * (sums[index] / visits[index] as f64));
                }
            }
            weighted = numpy_sum(&self.weighted) / numpy_sum(&self.weights);
        }
        let mixed = (raw_value + total as f64 * weighted) / (1 + total) as f64;
        self.completed.clear();
        for index in 0..count {
            self.completed.push(if visits[index] > 0 {
                sums[index] / visits[index] as f64
            } else {
                mixed
            });
        }
        mixed
    }

    /// `GumbelSearch._sigma`: `self.sigma` 와 `self.completed` 를 채운다.
    fn compute_sigma(&mut self, node: usize) {
        let mixed = self.complete(node);
        let Node { start, count, .. } = self.nodes[node];
        let mut low = self.completed[0];
        let mut high = self.completed[0];
        for &value in &self.completed[1..] {
            low = if value < low { value } else { low };
            high = if value > high { value } else { high };
        }
        if count < self.actions {
            low = if mixed < low { mixed } else { low };
            high = if mixed > high { mixed } else { high };
        }
        let spread = (high - low).max(RESCALE_EPSILON);
        let most = self.visits[start..start + count].iter().copied().max().unwrap_or(0);
        let scale = (self.settings.c_visit + most as f64) * self.settings.c_scale;
        self.sigma.clear();
        self.sigma.extend(self.completed.iter().map(|&value| scale * ((value - low) / spread)));
    }

    /// `GumbelSearch._select_interior`.
    fn select_interior(&mut self, node: usize) -> usize {
        let Node { start, count, .. } = self.nodes[node];
        let total: u32 = self.visits[start..start + count].iter().sum();
        if total == 0 {
            return argmax(&self.priors[start..start + count]);
        }
        self.compute_sigma(node);
        softmax(&self.logits[start..start + count], &self.sigma, &mut self.scores);
        let denominator = (1 + total) as f64;
        for (score, &visited) in self.scores.iter_mut().zip(&self.visits[start..start + count]) {
            *score -= visited as f64 / denominator;
        }
        argmax(&self.scores)
    }

    /// `_best_considered`: 방문 수가 `considered` 인 루트의 수 가운데 점수가 가장 큰 것.
    fn best_considered(&self, considered: u32) -> usize {
        let mut best = 0;
        let mut best_score = f64::NEG_INFINITY;
        for index in 0..self.nodes[0].count {
            if self.visits[index] != considered {
                continue;
            }
            let sum = self.noisy_logits[index] + self.sigma[index];
            let score = if sum > LOW_LOGIT { sum } else { LOW_LOGIT };
            if score > best_score {
                best = index;
                best_score = score;
            }
        }
        best
    }

    /// `GumbelSearch._result`.
    pub fn result(&mut self) -> Found {
        self.compute_sigma(0);
        let count = self.nodes[0].count;
        let most = self.visits[..count].iter().copied().max().unwrap_or(0);
        let chosen = self.best_considered(most);
        let mut improved = Vec::new();
        softmax(&self.logits[..count], &self.sigma, &mut improved);
        let mut improved_value = 0.0;
        for (share, value) in improved.iter().zip(&self.completed) {
            improved_value += share * value;
        }
        let mut sum = 0.0;
        for &value_sum in &self.value_sums[..count] {
            sum += value_sum;
        }
        let total: u32 = self.visits[..count].iter().sum();
        let value = (self.nodes[0].raw_value + sum) / (1 + total) as f64;
        let surprise = divergence(&improved, &self.logits[..count]);
        Found { chosen, improved, value, improved_value, surprise }
    }

    /// 이 탐색의 탐색 횟수.
    pub fn simulations(&self) -> usize {
        self.schedule.len()
    }
}

/// `ai.gumbel.considered_visits`.
fn considered_visits(considered: usize, simulations: usize) -> Vec<u32> {
    if considered <= 1 {
        return (0..simulations as u32).collect();
    }
    let log2max = considered.next_power_of_two().trailing_zeros() as usize;
    let mut sequence: Vec<u32> = Vec::with_capacity(simulations + considered);
    let mut visits = vec![0u32; considered];
    let mut remaining = considered;
    while sequence.len() < simulations {
        let extra = (simulations / (log2max * remaining)).max(1);
        for _ in 0..extra {
            sequence.extend_from_slice(&visits[..remaining]);
            for visit in &mut visits[..remaining] {
                *visit += 1;
            }
        }
        remaining = (remaining / 2).max(2);
    }
    sequence.truncate(simulations);
    sequence
}

/// `softmax(logits + sigma)` (`ai.gumbel._softmax`).
fn softmax(logits: &[f64], sigma: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.extend(logits.iter().zip(sigma).map(|(logit, bonus)| logit + bonus));
    let mut top = out[0];
    for &value in &out[1..] {
        top = if value > top { value } else { top };
    }
    for value in out.iter_mut() {
        *value = (*value - top).exp();
    }
    let total = numpy_sum(out);
    for value in out.iter_mut() {
        *value /= total;
    }
}

/// `ai.gumbel._divergence`.
fn divergence(policy: &[f64], logits: &[f64]) -> f64 {
    let mut top = logits[0];
    for &logit in &logits[1..] {
        top = if logit > top { logit } else { top };
    }
    let mut total = 0.0;
    for &logit in logits {
        total += (logit - top).exp();
    }
    let log_total = top + total.ln();
    let mut divergence = 0.0;
    for (&share, &logit) in policy.iter().zip(logits) {
        if share > 0.0 {
            divergence += share * (share.ln() - (logit - log_total));
        }
    }
    if divergence > 0.0 { divergence } else { 0.0 }
}

/// 가장 큰 값의 번호. 같으면 앞선 번호다.
fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for index in 1..values.len() {
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}

/// `ai.gumbel.numpy_sum`: numpy 가 더하는 순서를 그대로 따른다.
pub fn numpy_sum(values: &[f64]) -> f64 {
    0.0 + pairwise(values)
}

fn pairwise(values: &[f64]) -> f64 {
    let count = values.len();
    if count < PAIRWISE_LANES {
        let mut total = -0.0;
        for &value in values {
            total += value;
        }
        return total;
    }
    if count <= PAIRWISE_BLOCK {
        let mut lanes = [0.0; PAIRWISE_LANES];
        lanes.copy_from_slice(&values[..PAIRWISE_LANES]);
        let mut chunks = values[PAIRWISE_LANES..].chunks_exact(PAIRWISE_LANES);
        for chunk in &mut chunks {
            for (lane, value) in lanes.iter_mut().zip(chunk) {
                *lane += value;
            }
        }
        let mut total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for &value in chunks.remainder() {
            total += value;
        }
        return total;
    }
    let mut half = count / 2;
    half -= half % PAIRWISE_LANES;
    pairwise(&values[..half]) + pairwise(&values[half..])
}
